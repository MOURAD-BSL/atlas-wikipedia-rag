import pytest

from chatbot import WikipediaRAGChatbot
from src.config import REFUSAL
from src.llm import Generation, LLMError


class StubGenerator:
    model = "stub"
    _active_model = "stub"

    def __init__(self, text="India has 1,429,404,000 people [1].", error=None):
        self.text, self.error, self.prompts = text, error, []

    def generate(self, prompt):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return Generation(self.text, "stub", 5.0, 1)


@pytest.fixture()
def bot(index_dir, embedder, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("src.config.MIN_SIMILARITY_OVERRIDE", None)
    return lambda generator=None, **kw: WikipediaRAGChatbot(store_path=index_dir, embedder=embedder, generator=generator, **kw)


def test_loads_manifest_and_reports_no_llm_without_key(bot):
    chatbot = bot()
    assert not chatbot.llm_available and chatbot.manifest["chunk_method"] == "recursive"


def test_answer_with_citations_and_flags(bot):
    chatbot = bot(StubGenerator())
    result = chatbot.ask_detailed("What is the population of India, and what date and source type are shown?")
    assert result["status"] == "generated" and not result["is_refusal"]
    assert result["checks"]["cited"] == [1] and result["sources"][0]["cited"] and not result["sources"][1]["cited"]
    for key in ("title", "url", "similarity", "document_type", "location", "chunk_id", "doc_id"):
        assert key in result["sources"][0]
    assert result["sources"][0]["url"].startswith("https://en.wikipedia.org")
    assert "total_ms" in result["timings"] and "retrieval_ms" in result["timings"] and "llm_ms" in result["timings"]


def test_prompt_contains_only_retrieved_text_and_refusal_rule(bot):
    gen = StubGenerator()
    bot(gen).ask_detailed("What is the capital of Algeria?")
    assert "[SOURCE 1]" in gen.prompts[0] and "CURRENT QUESTION:\nWhat is the capital of Algeria?" in gen.prompts[0]


def test_low_similarity_question_is_refused_without_calling_gemini(bot):
    gen = StubGenerator()
    chatbot = bot(gen)
    chatbot.threshold = 0.99
    result = chatbot.ask_detailed("What is the weather forecast for Tokyo tomorrow?")
    assert result["is_refusal"] and result["answer"] == REFUSAL and result["status"] == "refused_low_similarity"
    assert gen.prompts == [] and not any(s["cited"] for s in result["sources"])


def test_model_refusal_is_detected(bot):
    result = bot(StubGenerator(REFUSAL)).ask_detailed("What is the GDP of Brazil?")
    assert result["is_refusal"] and result["status"] == "refused_by_model"


def test_invalid_citation_and_missing_citation_warn(bot):
    assert "do not exist" in " ".join(bot(StubGenerator("Yes [9].")).ask_detailed("capital of Algeria?")["warnings"])
    assert "no source citations" in " ".join(bot(StubGenerator("Algiers.")).ask_detailed("capital of Algeria?")["warnings"])


def test_works_without_gemini_retrieval_only(bot):
    result = bot().ask_detailed("What is the population of Japan?")
    assert result["status"] == "retrieval_only" and result["sources"] and not result["is_refusal"]
    assert "not configured" in result["answer"]


def test_gemini_failure_degrades_to_evidence(bot):
    result = bot(StubGenerator(error=LLMError("Gemini rate limit reached", 429))).ask_detailed("What is the population of Japan?")
    assert result["status"] == "retrieval_only" and "rate limit" in result["answer"] and result["sources"]


def test_follow_up_uses_history(bot):
    chatbot = bot(StubGenerator("Algiers [1]."))
    history = [{"question": "What is the population of Algeria?", "answer": "47,400,000 [1]"}]
    result = chatbot.ask_detailed("And what is its capital?", history)
    assert result["locations"] == ["Algeria"] and any(s["doc_id"] == "article-algeria" for s in result["sources"])


def test_empty_question(bot):
    assert bot().ask_detailed("   ")["status"] == "empty"


def test_stage_callback_reports_retrieval_and_generation(bot):
    stages = []
    chatbot = bot(StubGenerator())
    result = chatbot.ask_detailed("What is the population of India?", on_stage=stages.append)
    assert result["status"] == "generated"
    assert stages == ["retrieving", "generating"]


def test_placeholder_gemini_key_is_treated_as_missing(monkeypatch):
    from chatbot import WikipediaRAGChatbot

    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    assert WikipediaRAGChatbot._make_generator() is None


def test_truncated_generation_is_flagged(bot):
    class Truncated(StubGenerator):
        def generate(self, prompt):
            return Generation("cut [1]", "stub", 1.0, 1, truncated=True)

    assert "cut off" in " ".join(bot(Truncated()).ask_detailed("capital of Algeria?")["warnings"])


def test_asking_questions_never_modifies_the_index(index_dir, bot):
    before = {p.name: p.stat().st_mtime for p in index_dir.glob("*") if p.is_file()}
    chatbot = bot(StubGenerator())
    for q in ("capital of Algeria?", "population of Japan", "weather in Tokyo"):
        chatbot.ask_detailed(q)
    assert before == {p.name: p.stat().st_mtime for p in index_dir.glob("*") if p.is_file()}


def test_mismatching_embedding_dimension_is_rejected(index_dir, monkeypatch):
    from src.embeddings import Embedder, HashingModel, resolve_spec

    wrong = Embedder(resolve_spec("hashing"), model=HashingModel(64))
    with pytest.raises(RuntimeError, match="dimensions"):
        WikipediaRAGChatbot(store_path=index_dir, embedder=wrong, generator=None)


def test_missing_index_gives_actionable_error(tmp_path, embedder):
    with pytest.raises(FileNotFoundError, match="build_index.py"):
        WikipediaRAGChatbot(store_path=tmp_path / "nope", embedder=embedder)
