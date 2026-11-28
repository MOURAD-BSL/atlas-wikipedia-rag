"""Bounded validation for videos submitted to a configured multimodal provider."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import tempfile

from . import config
from .document_processing import DocumentProcessingError

_VIDEO_TYPES = {
    ".mp4": ("video/mp4", b"ftyp"),
    ".webm": ("video/webm", b"\x1aE\xdf\xa3"),
}
_TIMESTAMP = re.compile(r"^(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d{1,3})?$")


@dataclass(frozen=True)
class VideoMetadata:
    """Validated container metadata needed for safe upload and attribution."""

    filename: str
    extension: str
    mime_type: str
    size_bytes: int


@dataclass(frozen=True)
class VideoFrame:
    """A resized JPEG key frame extracted locally with its source timestamp."""

    timestamp_seconds: float
    jpeg_bytes: bytes
    width: int
    height: int

    @property
    def timestamp_label(self) -> str:
        """Format a frame timestamp for UI and model context."""
        whole_seconds = max(0, int(self.timestamp_seconds))
        hours, remainder = divmod(whole_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"


@dataclass(frozen=True)
class VideoFrameSet:
    """Bounded local key-frame sample and source-video metadata."""

    duration_seconds: float
    fps: float
    source_frame_count: int
    frames: tuple[VideoFrame, ...]


def inspect_video(filename: str, payload: bytes) -> VideoMetadata:
    """Validate supported video containers and the shared upload size limit."""
    if not isinstance(filename, str) or not filename.strip():
        raise DocumentProcessingError("Choose a named MP4 or WebM video file.")
    if not isinstance(payload, bytes) or not payload:
        raise DocumentProcessingError("Choose a non-empty MP4 or WebM video file.")
    extension = Path(filename).suffix.casefold()
    video_type = _VIDEO_TYPES.get(extension)
    if video_type is None:
        raise DocumentProcessingError("ATLAS currently supports MP4 and WebM video files.")
    if len(payload) > config.MAX_UPLOAD_BYTES:
        limit_mb = max(1, config.MAX_UPLOAD_BYTES // (1024 * 1024))
        raise DocumentProcessingError(f"The video exceeds ATLAS's {limit_mb} MB upload limit.")

    mime_type, signature = video_type
    header = payload[:64]
    valid_signature = signature in header[4:32] if extension == ".mp4" else header.startswith(signature)
    if not valid_signature:
        raise DocumentProcessingError(f"The file contents do not match the {extension[1:].upper()} format.")
    return VideoMetadata(
        filename=Path(filename).name,
        extension=extension,
        mime_type=mime_type,
        size_bytes=len(payload),
    )


def is_video_timestamp(value: str) -> bool:
    """Return whether a scene time uses MM:SS or HH:MM:SS notation."""
    if not isinstance(value, str) or not _TIMESTAMP.fullmatch(value):
        return False
    parts = value.split(":")
    seconds = float(parts[-1])
    if seconds >= 60:
        return False
    if len(parts) == 2 and int(parts[-2]) >= 60:
        return False
    if len(parts) == 3 and int(parts[-2]) >= 60:
        return False
    return True


def video_timestamp_seconds(value: str) -> float | None:
    """Convert a validated MM:SS or HH:MM:SS label to seconds."""
    if not is_video_timestamp(value):
        return None
    parts = [float(part) for part in value.split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return minutes * 60 + seconds
    hours, minutes, seconds = parts
    return hours * 3600 + minutes * 60 + seconds


def extract_video_frames(filename: str, payload: bytes) -> VideoFrameSet:
    """Decode a short, bounded sample of local video frames without retaining the source file."""
    metadata = inspect_video(filename, payload)
    try:
        import cv2
    except ImportError as error:
        raise DocumentProcessingError(
            "Local video frame extraction needs OpenCV. Run the ATLAS launcher to install the project requirements."
        ) from error

    temporary_path: Path | None = None
    capture = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=metadata.extension, prefix="atlas-video-", delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(payload)

        capture = cv2.VideoCapture(str(temporary_path))
        if not capture.isOpened():
            raise DocumentProcessingError("ATLAS could not decode this video. Try a supported MP4 or WebM clip.")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        raw_frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or not math.isfinite(raw_frame_count) or raw_frame_count < 1:
            raise DocumentProcessingError("ATLAS could not read this video's duration and frame rate.")
        source_frame_count = int(raw_frame_count)
        duration_seconds = source_frame_count / fps
        if not math.isfinite(duration_seconds) or duration_seconds <= 0:
            raise DocumentProcessingError("ATLAS could not read this video's duration.")
        if duration_seconds > config.ATLAS_MAX_VIDEO_SECONDS:
            raise DocumentProcessingError(
                f"The video is {duration_seconds:.0f} seconds long; ATLAS's local processing limit is "
                f"{config.ATLAS_MAX_VIDEO_SECONDS} seconds. Trim the clip and try again."
            )
        capture_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        capture_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (
            capture_width <= 0 or capture_height <= 0
            or capture_width * capture_height > config.ATLAS_VIDEO_FRAME_MAX_PIXELS
        ):
            raise DocumentProcessingError(
                "This video's frame dimensions exceed ATLAS's local processing limit. Export it at a lower resolution."
            )
        try:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        sample_count = min(
            config.ATLAS_VIDEO_MAX_FRAMES,
            source_frame_count,
            max(1, math.ceil(duration_seconds)),
        )
        sample_times = [
            duration_seconds * (index + 0.5) / sample_count
            for index in range(sample_count)
        ]
        frames: list[VideoFrame] = []
        total_frame_bytes = 0
        for timestamp in sample_times:
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = capture.read()
            if not ok or frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
                continue
            height, width = int(frame.shape[0]), int(frame.shape[1])
            if height <= 0 or width <= 0:
                continue
            if width * height > config.ATLAS_VIDEO_FRAME_MAX_PIXELS:
                raise DocumentProcessingError(
                    "A decoded frame exceeds ATLAS's local processing pixel limit. Export the clip at lower resolution."
                )
            largest_dimension = max(height, width)
            if largest_dimension > config.ATLAS_VIDEO_FRAME_MAX_DIMENSION:
                scale = config.ATLAS_VIDEO_FRAME_MAX_DIMENSION / largest_dimension
                output_width = max(1, int(round(width * scale)))
                output_height = max(1, int(round(height * scale)))
                frame = cv2.resize(frame, (output_width, output_height), interpolation=cv2.INTER_AREA)
                height, width = output_height, output_width
            jpeg_bytes = b""
            for attempt in range(6):
                quality = max(50, config.ATLAS_VIDEO_FRAME_JPEG_QUALITY - attempt * 7)
                encoded_ok, encoded = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality],
                )
                if encoded_ok:
                    jpeg_bytes = encoded.tobytes() if callable(getattr(encoded, "tobytes", None)) else bytes(encoded)
                if jpeg_bytes and len(jpeg_bytes) <= config.ATLAS_VIDEO_FRAME_MAX_BYTES:
                    break
                if width <= 256 or height <= 256:
                    jpeg_bytes = b""
                    break
                width = max(1, int(width * 0.8))
                height = max(1, int(height * 0.8))
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            if not jpeg_bytes or len(jpeg_bytes) > config.ATLAS_VIDEO_FRAME_MAX_BYTES:
                continue
            if total_frame_bytes + len(jpeg_bytes) > config.ATLAS_VIDEO_FRAME_MAX_TOTAL_BYTES:
                continue
            total_frame_bytes += len(jpeg_bytes)
            frames.append(VideoFrame(timestamp, jpeg_bytes, width, height))

        if not frames:
            raise DocumentProcessingError("ATLAS could not extract readable frames from this video.")
        return VideoFrameSet(duration_seconds, fps, source_frame_count, tuple(frames))
    except DocumentProcessingError:
        raise
    except Exception as error:
        raise DocumentProcessingError(
            "ATLAS could not safely extract frames from this video. Try another supported MP4 or WebM clip."
        ) from error
    finally:
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError as error:
                raise DocumentProcessingError(
                    "ATLAS could not remove its temporary local video file after frame extraction. "
                    "Check the system temporary folder before retrying."
                ) from error
