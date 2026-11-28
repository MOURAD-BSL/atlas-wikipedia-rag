import pytest
import sys
from types import SimpleNamespace
from pathlib import Path

from src import config
from src.document_processing import DocumentProcessingError
from src.video_processing import (
    extract_video_frames,
    inspect_video,
    is_video_timestamp,
    video_timestamp_seconds,
)


def test_inspect_video_accepts_supported_mp4_and_webm_containers():
    mp4 = b"\x00\x00\x00\x18ftypisom\x00\x00"
    webm = b"\x1a\x45\xdf\xa3" + b"\x00" * 12

    mp4_metadata = inspect_video("lesson.mp4", mp4)
    webm_metadata = inspect_video("lesson.webm", webm)

    assert mp4_metadata.mime_type == "video/mp4"
    assert webm_metadata.mime_type == "video/webm"
    assert mp4_metadata.filename == "lesson.mp4"


@pytest.mark.parametrize(
    ("filename", "payload", "message"),
    [
        ("clip.avi", b"RIFF\x00\x00\x00\x00AVI ", "supports MP4 and WebM"),
        ("clip.mp4", b"not a video", "do not match"),
        ("clip.webm", b"\x00" * 20, "do not match"),
        ("", b"\x00" * 20, "Choose a named"),
    ],
)
def test_inspect_video_rejects_unsupported_or_mismatched_input(filename, payload, message):
    with pytest.raises(DocumentProcessingError, match=message):
        inspect_video(filename, payload)


def test_inspect_video_enforces_configured_upload_size(monkeypatch):
    limit = 1024 * 1024
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", limit)
    with pytest.raises(DocumentProcessingError, match="1 MB upload limit"):
        inspect_video("clip.mp4", b"\x00\x00\x00\x18ftypisom" + b"x" * limit)


@pytest.mark.parametrize("value", ["00:00", "01:05", "1:02:03", "01:02:03.500"])
def test_video_timestamp_accepts_minute_and_hour_notation(value):
    assert is_video_timestamp(value)


@pytest.mark.parametrize("value", ["60:00", "00:60", "1:60:00", "at the beginning", "00:00:00.1234"])
def test_video_timestamp_rejects_invalid_values(value):
    assert not is_video_timestamp(value)


def test_video_timestamp_seconds_converts_minute_and_hour_notation():
    assert video_timestamp_seconds("01:05") == 65
    assert video_timestamp_seconds("1:02:03.5") == 3723.5
    assert video_timestamp_seconds("invalid") is None


class _FakeFrame:
    def __init__(self, width, height):
        self.shape = (height, width, 3)
        self.width = width
        self.height = height


class _FakeCapture:
    def __init__(self, path, *, opened=True, frame_count=60, fps=30):
        self.path = path
        self.opened = opened
        self.frame_count = frame_count
        self.fps = fps
        self.positions = []
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, prop):
        values = {
            1: self.fps,
            2: self.frame_count,
            3: 1920,
            4: 1080,
        }
        return values[prop]

    def set(self, prop, value):
        if prop == 5:
            self.positions.append(value)
        return True

    def read(self):
        return True, _FakeFrame(1920, 1080)

    def release(self):
        self.released = True


def _fake_cv2(monkeypatch, *, opened=True, frame_count=60, fps=30):
    captures = []

    def capture_factory(path):
        capture = _FakeCapture(path, opened=opened, frame_count=frame_count, fps=fps)
        captures.append(capture)
        return capture

    def resize(frame, dimensions, interpolation):
        return _FakeFrame(*dimensions)

    def imencode(_extension, frame, _options):
        return True, bytearray(b"x" * max(1, frame.width * frame.height // 2))

    fake = SimpleNamespace(
        VideoCapture=capture_factory,
        CAP_PROP_FPS=1,
        CAP_PROP_FRAME_COUNT=2,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_POS_MSEC=5,
        CAP_PROP_BUFFERSIZE=6,
        IMWRITE_JPEG_QUALITY=7,
        INTER_AREA=8,
        resize=resize,
        imencode=imencode,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake)
    return captures


def test_extract_video_frames_samples_resizes_caps_and_cleans_temporary_video(tmp_path, monkeypatch):
    captures = _fake_cv2(monkeypatch)
    monkeypatch.setattr(config, "ATLAS_VIDEO_MAX_FRAMES", 4)
    monkeypatch.setattr(config, "ATLAS_VIDEO_FRAME_MAX_DIMENSION", 512)
    monkeypatch.setattr(config, "ATLAS_VIDEO_FRAME_MAX_BYTES", 60 * 1024)
    monkeypatch.setattr(config, "ATLAS_VIDEO_FRAME_MAX_TOTAL_BYTES", 200 * 1024)

    result = extract_video_frames("clip.mp4", b"\x00\x00\x00\x18ftypisom" + b"x" * 16)

    assert result.duration_seconds == 2
    assert result.fps == 30
    assert 1 <= len(result.frames) <= 4
    assert all(max(frame.width, frame.height) <= 512 for frame in result.frames)
    assert sum(len(frame.jpeg_bytes) for frame in result.frames) <= 200 * 1024
    assert captures[0].released
    assert not __import__("pathlib").Path(captures[0].path).exists()
    assert captures[0].positions


def test_extract_video_frames_rejects_long_or_undecodable_clips_and_cleans_temp(tmp_path, monkeypatch):
    captures = _fake_cv2(monkeypatch)
    monkeypatch.setattr(config, "ATLAS_MAX_VIDEO_SECONDS", 1)
    payload = b"\x00\x00\x00\x18ftypisom" + b"x" * 16

    with pytest.raises(DocumentProcessingError, match="local processing limit"):
        extract_video_frames("clip.mp4", payload)
    assert captures[0].released
    assert not __import__("pathlib").Path(captures[0].path).exists()

    _fake_cv2(monkeypatch, opened=False)
    with pytest.raises(DocumentProcessingError, match="could not decode"):
        extract_video_frames("clip.mp4", payload)


def test_extract_video_frames_reports_failed_temporary_file_cleanup(monkeypatch):
    captures = _fake_cv2(monkeypatch)
    original_unlink = Path.unlink
    temporary_paths = []

    def fail_video_cleanup(path, *args, **kwargs):
        if path.name.startswith("atlas-video-"):
            temporary_paths.append(path)
            raise PermissionError("private filesystem detail")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_video_cleanup)
    try:
        with pytest.raises(DocumentProcessingError, match="could not remove its temporary local video file"):
            extract_video_frames("clip.mp4", b"\x00\x00\x00\x18ftypisom" + b"x" * 16)
    finally:
        monkeypatch.setattr(Path, "unlink", original_unlink)
        for path in temporary_paths:
            original_unlink(path, missing_ok=True)
    assert captures[0].released
