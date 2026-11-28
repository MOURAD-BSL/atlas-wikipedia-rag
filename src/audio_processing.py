"""Bounded WAV metadata validation for audio transcription workflows."""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from pathlib import Path

from . import config
from .document_processing import DocumentProcessingError

MAX_AUDIO_BYTES = min(config.MAX_UPLOAD_BYTES, config.ATLAS_MAX_AUDIO_MB * 1024 * 1024)


@dataclass(frozen=True)
class WavMetadata:
    duration_seconds: float
    sample_rate: int
    channels: int
    sample_width_bytes: int


def inspect_wav(filename: str, payload: bytes) -> WavMetadata:
    """Validate one uncompressed PCM WAV without extracting or storing its audio."""
    if Path(filename).suffix.casefold() != ".wav":
        raise DocumentProcessingError("Audio Studio currently accepts PCM WAV files only.")
    if not isinstance(payload, bytes) or not payload:
        raise DocumentProcessingError("Choose a non-empty WAV file.")
    if len(payload) > MAX_AUDIO_BYTES:
        raise DocumentProcessingError(f"Audio files must be {MAX_AUDIO_BYTES // (1024 * 1024)} MB or smaller.")
    if len(payload) < 44 or payload[:4] != b"RIFF" or payload[8:12] != b"WAVE":
        raise DocumentProcessingError("This file is not a valid RIFF/WAVE audio file.")

    try:
        with wave.open(io.BytesIO(payload), "rb") as audio:
            channels = audio.getnchannels()
            sample_width = audio.getsampwidth()
            sample_rate = audio.getframerate()
            frame_count = audio.getnframes()
            compression = audio.getcomptype()
    except (wave.Error, EOFError, OSError) as error:
        raise DocumentProcessingError("Atlas could not read the WAV header or audio frames.") from error

    if compression != "NONE":
        raise DocumentProcessingError("Compressed WAV files are not supported; export PCM WAV and retry.")
    if channels not in {1, 2}:
        raise DocumentProcessingError("WAV files must have one or two audio channels.")
    if sample_width not in {1, 2, 3, 4}:
        raise DocumentProcessingError("WAV audio must use an 8-bit, 16-bit, 24-bit, or 32-bit sample format.")
    if not 8_000 <= sample_rate <= 48_000:
        raise DocumentProcessingError("WAV sample rates must be between 8,000 and 48,000 Hz.")
    if frame_count <= 0:
        raise DocumentProcessingError("The WAV file contains no audio frames.")
    duration = frame_count / sample_rate
    if duration > config.ATLAS_MAX_AUDIO_SECONDS:
        raise DocumentProcessingError(
            f"Audio is limited to {config.ATLAS_MAX_AUDIO_SECONDS} seconds; trim this recording and retry."
        )
    if frame_count * channels * sample_width > len(payload):
        raise DocumentProcessingError("The WAV file is truncated or its frame count is invalid.")
    return WavMetadata(
        duration_seconds=duration,
        sample_rate=sample_rate,
        channels=channels,
        sample_width_bytes=sample_width,
    )
