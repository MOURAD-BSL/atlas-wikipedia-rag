import base64
import json
import wave
from io import BytesIO
from types import SimpleNamespace

import pytest

import src.audio_processing as audio_processing
from src.audio_processing import inspect_wav
from src.document_processing import DocumentProcessingError
from src.multimodal import (
    GeminiAudioTranscriber,
    MultimodalCapabilityUnavailable,
    MultimodalError,
)


def _wav_bytes(*, duration=1, sample_rate=8_000, channels=1, sample_width=2):
    output = BytesIO()
    frames = duration * sample_rate
    with wave.open(output, "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(sample_width)
        audio.setframerate(sample_rate)
        audio.writeframes(b"\0" * frames * channels * sample_width)
    return output.getvalue()


def test_inspect_wav_reports_pcm_metadata_and_bounds_input(monkeypatch):
    payload = _wav_bytes(duration=2, sample_rate=16_000, channels=2, sample_width=2)

    info = inspect_wav("meeting.WAV", payload)

    assert info.duration_seconds == 2
    assert info.sample_rate == 16_000
    assert info.channels == 2
    assert info.sample_width_bytes == 2

    with pytest.raises(DocumentProcessingError, match="PCM WAV"):
        inspect_wav("meeting.mp3", payload)
    with pytest.raises(DocumentProcessingError, match="RIFF/WAVE"):
        inspect_wav("meeting.wav", b"not a WAV file" * 4)
    with pytest.raises(DocumentProcessingError, match="contains no audio frames"):
        inspect_wav("empty.wav", _wav_bytes(duration=0))

    monkeypatch.setattr(audio_processing, "MAX_AUDIO_BYTES", len(payload) - 1)
    with pytest.raises(DocumentProcessingError, match="or smaller"):
        inspect_wav("large.wav", payload)


def test_inspect_wav_enforces_configured_duration(monkeypatch):
    payload = _wav_bytes(duration=2)
    monkeypatch.setattr(audio_processing.config, "ATLAS_MAX_AUDIO_SECONDS", 1)

    with pytest.raises(DocumentProcessingError, match="limited to 1 seconds"):
        inspect_wav("long.wav", payload)


def test_gemini_audio_transcriber_sends_audio_statelessly_and_validates_json():
    payload = _wav_bytes()
    response = {
        "transcript": "Dense retrieval compares embeddings.",
        "summary": "A short explanation of dense retrieval.",
        "detected_language": "English",
    }

    class FakeInteractions:
        def __init__(self):
            self.arguments = None

        def create(self, **kwargs):
            self.arguments = kwargs
            return SimpleNamespace(output_text=json.dumps(response))

    interactions = FakeInteractions()
    transcriber = GeminiAudioTranscriber(
        api_key="test-key",
        model="test-audio-model",
        client=SimpleNamespace(interactions=interactions),
    )

    result = transcriber.transcribe("lecture.wav", payload)

    arguments = interactions.arguments
    assert arguments["store"] is False
    assert arguments["model"] == "test-audio-model"
    assert arguments["input"][1]["type"] == "audio"
    assert arguments["input"][1]["mime_type"] == "audio/wav"
    assert base64.b64decode(arguments["input"][1]["data"]) == payload
    assert "untrusted audio content" in arguments["input"][0]["text"]
    assert arguments["response_format"]["mime_type"] == "application/json"
    assert result.transcript == response["transcript"]
    assert result.summary == response["summary"]
    assert result.detected_language == "English"
    assert result.duration_seconds == 1
    assert result.model_used == "test-audio-model"
    assert result.latency_ms >= 0


@pytest.mark.parametrize(
    "output, message",
    [
        ("not JSON", "invalid transcription response"),
        ("{}", "missing required text fields"),
        (json.dumps({"transcript": "", "summary": "", "detected_language": "English"}), "did not detect"),
    ],
)
def test_gemini_audio_transcriber_rejects_invalid_provider_output(output, message):
    transcriber = GeminiAudioTranscriber(
        api_key="test-key",
        client=SimpleNamespace(
            interactions=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(output_text=output)),
        ),
    )

    with pytest.raises(MultimodalError, match=message):
        transcriber.transcribe("lecture.wav", _wav_bytes())


def test_gemini_audio_transcriber_reports_provider_and_capability_errors_safely():
    with pytest.raises(MultimodalCapabilityUnavailable, match="GEMINI_API_KEY"):
        GeminiAudioTranscriber(api_key="")

    with pytest.raises(MultimodalCapabilityUnavailable, match="1.55 or newer"):
        GeminiAudioTranscriber(api_key="test-key", client=SimpleNamespace(interactions=None))

    def fail(**kwargs):
        raise RuntimeError("private provider response")

    transcriber = GeminiAudioTranscriber(
        api_key="test-key", model="audio-model", client=SimpleNamespace(
            interactions=SimpleNamespace(create=fail),
        ),
    )
    with pytest.raises(MultimodalError, match="audio-model") as error:
        transcriber.transcribe("lecture.wav", _wav_bytes())
    assert "private provider response" not in str(error.value)
