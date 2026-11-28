from types import SimpleNamespace

import pytest

from src.agents import AtlasTaskSupervisor, VideoRun
from src.llm import Generation
from src.multimodal import VideoAnalysis, VideoScene
from src.retrieval import Hit, SearchResult
from src.video_processing import VideoFrame


MP4_BYTES = b"\x00\x00\x00\x18ftypisom\x00\x00"


class FakeVideoAnalyzer:
    model = "test-video-model"

    def __init__(self, *, deleted=True):
        self.deleted = deleted
        self.calls = []

    def analyze(self, filename, payload, question):
        self.calls.append((filename, payload, question))
        return VideoAnalysis(
            answer="The presenter describes a solar panel.",
            summary="A presenter explains how a solar panel converts sunlight.",
            transcript="Sunlight reaches the solar panel and creates electrical current.",
            detected_language="English",
            scenes=[VideoScene("00:00", "00:05", "A solar panel diagram appears on screen.")],
            duration_seconds=5.0,
            fps=30.0,
            frames=(VideoFrame(2.5, b"jpeg-frame", 640, 360),),
            model_used=self.model,
            latency_ms=3.0,
            temporary_file_deleted=self.deleted,
        )


class FakeTool:
    source_id = "collection:solar"
    name = "Solar collection"
    threshold = 0.2
    threshold_calibrated = True

    def __init__(self):
        self.queries = []

    def search(self, query, *, top_k):
        self.queries.append(query)
        hits = [Hit(
            chunk_id=f"solar-{index}",
            doc_id="solar-guide",
            text="A photovoltaic cell converts sunlight into electrical current.",
            metadata={"source_title": "Solar guide", "document_type": "pdf", "source_url": ""},
            dense=0.8,
            bm25=1.0,
            score=0.9,
            rank=index,
        ) for index in range(1, top_k + 1)]
        return SearchResult(hits, [], 0.8, {"total_ms": 1.0}, "hybrid", False, query)


class FakeGenerator:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return Generation("The clip explains solar panels [1]; the selected source describes photovoltaic cells [4].", "report-model", 2, 1)


def test_supervisor_routes_video_through_retrieval_and_cited_report():
    tool = FakeTool()
    analyzer = FakeVideoAnalyzer()
    generator = FakeGenerator()
    result = AtlasTaskSupervisor([tool], generator).run(
        "Explain the solar-panel clip and connect it to my notes.",
        source_ids=[tool.source_id],
        video_filename="clip.mp4",
        video_payload=MP4_BYTES,
        video_analyzer=analyzer,
        top_k=2,
    )

    assert isinstance(result, VideoRun)
    assert result.route == "video_research"
    assert result.status == "generated"
    assert result.scenes[0]["start_time"] == "00:00"
    assert result.transcript.startswith("Sunlight reaches")
    assert result.checks["invalid_citations"] == []
    assert tool.queries and "solar panel" in tool.queries[0].casefold()
    assert any(source["document_type"] == "video_transcript_excerpt" for source in result.sources)
    assert any(source["document_type"] == "pdf" for source in result.sources)
    history = result.history_payload()
    assert "transcript" not in history and "answer" not in history and "question" not in history
    assert "Sunlight reaches" not in str(history)


def test_video_only_returns_direct_answer_and_warns_when_remote_cleanup_fails():
    analyzer = FakeVideoAnalyzer(deleted=False)
    result = AtlasTaskSupervisor([], generator=None).run(
        "What happens in the clip?",
        video_filename="clip.mp4",
        video_payload=MP4_BYTES,
        video_analyzer=analyzer,
    )

    assert isinstance(result, VideoRun)
    assert result.status == "video_only"
    assert result.answer == "The presenter describes a solar panel."
    assert any("could not confirm deletion" in warning for warning in result.warnings)
    assert any(step.action == "synthesize_video_and_retrieved_evidence" and step.status == "skipped" for step in result.steps)


def test_video_without_speech_still_returns_visual_summary_and_frames():
    analyzer = FakeVideoAnalyzer()
    original_analyze = analyzer.analyze

    def silent_video(filename, payload, question):
        analysis = original_analyze(filename, payload, question)
        return VideoAnalysis(
            answer=analysis.answer,
            summary=analysis.summary,
            transcript="",
            detected_language="",
            scenes=analysis.scenes,
            duration_seconds=analysis.duration_seconds,
            fps=analysis.fps,
            frames=analysis.frames,
            model_used=analysis.model_used,
            latency_ms=analysis.latency_ms,
            temporary_file_deleted=analysis.temporary_file_deleted,
        )

    analyzer.analyze = silent_video
    result = AtlasTaskSupervisor([], None).run(
        "Describe the main scene.",
        video_filename="clip.mp4",
        video_payload=MP4_BYTES,
        video_analyzer=analyzer,
    )

    assert isinstance(result, VideoRun)
    assert result.status == "video_only"
    assert result.answer == "The presenter describes a solar panel."
    assert result.transcript == ""
    assert result.frames[0].timestamp_label == "00:02"


def test_video_supervisor_rejects_multiple_media_and_missing_video_provider():
    with pytest.raises(ValueError, match="only one image, audio recording, or video"):
        AtlasTaskSupervisor([], None).run(
            "Compare these files.",
            image_filename="x.png",
            image_payload=b"x",
            vision_analyzer=object(),
            video_filename="clip.mp4",
            video_payload=MP4_BYTES,
            video_analyzer=object(),
        )
    with pytest.raises(ValueError, match="video filename, video payload"):
        AtlasTaskSupervisor([], None).run(
            "Summarize.", video_filename="clip.mp4", video_payload=MP4_BYTES,
        )
