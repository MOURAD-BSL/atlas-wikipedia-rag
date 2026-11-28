import json
from io import BytesIO
from types import SimpleNamespace

import pytest

from src.document_processing import DocumentProcessingError
from src.multimodal import (
    GeminiVideoAnalyzer,
    MultimodalCapabilityUnavailable,
    MultimodalError,
)
from src.video_processing import VideoFrame, VideoFrameSet


MP4_BYTES = b"\x00\x00\x00\x18ftypisom\x00\x00"


@pytest.fixture(autouse=True)
def _stub_local_video_frames(monkeypatch):
    monkeypatch.setattr(
        "src.multimodal.extract_video_frames",
        lambda _filename, _payload: VideoFrameSet(
            duration_seconds=4.0,
            fps=30.0,
            source_frame_count=120,
            frames=(VideoFrame(2.0, b"local-jpeg-frame", 640, 360),),
        ),
    )


def _video_response(**overrides):
    response = {
        "answer": "A presenter explains a graph.",
        "summary": "A short presentation with a rising line chart.",
        "transcript": "The chart shows steady growth.",
        "detected_language": "English",
        "scenes": [{
            "start_time": "00:00",
            "end_time": "00:04",
            "description": "A presenter stands beside a line chart.",
        }],
    }
    response.update(overrides)
    return json.dumps(response)


class FakeFiles:
    def __init__(self, *, delete_error=False):
        self.calls = []
        self.states = ["PROCESSING", "ACTIVE"]
        self.delete_error = delete_error

    def upload(self, *, file, config):
        assert isinstance(file, BytesIO)
        assert file.getvalue() == MP4_BYTES
        self.calls.append(("upload", config.mime_type, config.display_name))
        return SimpleNamespace(name="files/temporary-id", state=SimpleNamespace(name=self.states[0]))

    def get(self, *, name):
        self.calls.append(("get", name))
        return SimpleNamespace(name=name, state=SimpleNamespace(name=self.states[1]))

    def delete(self, *, name):
        self.calls.append(("delete", name))
        if self.delete_error:
            raise RuntimeError("provider delete detail")


class FakeModels:
    def __init__(self, text=None, error=None):
        self.text = text or _video_response()
        self.error = error
        self.arguments = None

    def generate_content(self, **kwargs):
        self.arguments = kwargs
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text)


def test_gemini_video_uploads_waits_analyzes_structured_content_and_deletes(monkeypatch):
    files = FakeFiles()
    models = FakeModels()
    monkeypatch.setattr("src.multimodal.time.sleep", lambda _seconds: None)
    analyzer = GeminiVideoAnalyzer(
        api_key="test-key",
        model="test-video-model",
        client=SimpleNamespace(files=files, models=models),
    )

    result = analyzer.analyze("lesson.mp4", MP4_BYTES, "Summarize this clip.")

    assert result.answer == "A presenter explains a graph."
    assert result.transcript == "The chart shows steady growth."
    assert result.scenes[0].start_time == "00:00"
    assert result.model_used == "test-video-model"
    assert result.temporary_file_deleted is True
    assert [call[0] for call in files.calls] == ["upload", "get", "delete"]
    assert files.calls[-1] == ("delete", "files/temporary-id")
    assert models.arguments["contents"][0].name == "files/temporary-id"
    assert models.arguments["contents"][1].startswith("Analyze the uploaded video")
    assert models.arguments["contents"][2].text.startswith("ATLAS local key frame 1")
    assert models.arguments["contents"][3].inline_data.mime_type == "image/jpeg"
    assert models.arguments["contents"][3].inline_data.data == b"local-jpeg-frame"
    assert models.arguments["config"].response_mime_type == "application/json"


def test_gemini_video_returns_cleanup_failure_without_leaking_provider_details():
    files = FakeFiles(delete_error=True)
    analyzer = GeminiVideoAnalyzer(
        api_key="test-key",
        client=SimpleNamespace(files=files, models=FakeModels()),
    )

    result = analyzer.analyze("lesson.mp4", MP4_BYTES, "Summarize this clip.")

    assert result.temporary_file_deleted is False
    assert "provider delete detail" not in repr(result)


def test_gemini_video_deletes_temporary_upload_when_generation_fails(monkeypatch):
    files = FakeFiles()
    models = FakeModels(error=RuntimeError("private provider response"))
    analyzer = GeminiVideoAnalyzer(
        api_key="test-key",
        client=SimpleNamespace(files=files, models=models),
    )

    with pytest.raises(MultimodalError, match="Gemini could not analyze") as error:
        analyzer.analyze("lesson.mp4", MP4_BYTES, "Summarize this clip.")

    assert "private provider response" not in str(error.value)
    assert files.calls[-1] == ("delete", "files/temporary-id")


def test_gemini_video_reports_unconfirmed_cleanup_when_generation_fails():
    files = FakeFiles(delete_error=True)
    analyzer = GeminiVideoAnalyzer(
        api_key="test-key",
        client=SimpleNamespace(files=files, models=FakeModels(error=RuntimeError("private provider response"))),
    )

    with pytest.raises(MultimodalError, match="could not confirm deletion"):
        analyzer.analyze("lesson.mp4", MP4_BYTES, "Summarize this clip.")


def test_gemini_video_rejects_missing_key_invalid_media_and_invalid_json():
    with pytest.raises(MultimodalCapabilityUnavailable, match="GEMINI_API_KEY"):
        GeminiVideoAnalyzer(api_key="", client=SimpleNamespace())

    analyzer = GeminiVideoAnalyzer(
        api_key="test-key",
        client=SimpleNamespace(files=FakeFiles(), models=FakeModels(text="not json")),
    )
    with pytest.raises(DocumentProcessingError, match="MP4 and WebM"):
        analyzer.analyze("lesson.avi", MP4_BYTES, "Summarize this clip.")
    with pytest.raises(MultimodalError, match="invalid or oversized video analysis"):
        analyzer.analyze("lesson.mp4", MP4_BYTES, "Summarize this clip.")


def test_gemini_video_rejects_malformed_scene_timestamps():
    files = FakeFiles()
    analyzer = GeminiVideoAnalyzer(
        api_key="test-key",
        client=SimpleNamespace(
            files=files,
            models=FakeModels(text=_video_response(scenes=[{
                "start_time": "the middle",
                "end_time": "00:04",
                "description": "A scene.",
            }])),
        ),
    )
    with pytest.raises(MultimodalError, match="invalid or oversized video analysis"):
        analyzer.analyze("lesson.mp4", MP4_BYTES, "Summarize this clip.")
    assert files.calls[-1] == ("delete", "files/temporary-id")


def test_gemini_video_rejects_scene_ranges_outside_clip_duration():
    analyzer = GeminiVideoAnalyzer(
        api_key="test-key",
        client=SimpleNamespace(
            files=FakeFiles(),
            models=FakeModels(text=_video_response(scenes=[{
                "start_time": "00:04",
                "end_time": "00:05",
                "description": "An out of range scene.",
            }])),
        ),
    )
    with pytest.raises(MultimodalError, match="invalid or oversized video analysis"):
        analyzer.analyze("lesson.mp4", MP4_BYTES, "Summarize this clip.")


def test_gemini_video_requires_files_api_support():
    with pytest.raises(MultimodalCapabilityUnavailable, match="Files API support"):
        GeminiVideoAnalyzer(api_key="test-key", client=SimpleNamespace(files=object(), models=FakeModels()))
