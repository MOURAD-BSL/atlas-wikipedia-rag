import types

import pytest

from src.config import REFUSAL
from src.llm import GeminiGenerator, LLMError, make_prompt
from src.retrieval import Hit


class FakeError(Exception):
    def __init__(self, code, message="boom"):
        super().__init__(message)
        self.code = code


class FakeClient:
    """Mimics client.models.generate_content and plays back a script of errors / texts."""

    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.models = types.SimpleNamespace(generate_content=self._call)

    def _call(self, model, contents, config):
        self.calls.append(model)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return types.SimpleNamespace(text=step, candidates=[types.SimpleNamespace(finish_reason="STOP")])


def make(script, **kw):
    sleeps = []
    gen = GeminiGenerator(client=FakeClient(script), sleep=sleeps.append, **kw)
    return gen, sleeps


def test_success_first_try():
    gen, _ = make(["answer [1]"])
    out = gen.generate("p")
    assert out.text == "answer [1]" and out.attempts == 1 and not out.fallback_used


def test_retries_rate_limit_then_succeeds_with_backoff():
    gen, sleeps = make([FakeError(429), FakeError(503), "ok"], max_retries=3)
    out = gen.generate("p")
    assert out.text == "ok" and out.attempts == 3 and len(sleeps) == 2 and sleeps[1] > sleeps[0] - 0.5


def test_gives_up_after_max_retries():
    gen, _ = make([FakeError(503)] * 4, max_retries=2)
    with pytest.raises(LLMError):
        gen.generate("p")
    assert len(gen.client.calls) == 3


def test_non_retryable_error_fails_immediately_with_clear_message():
    gen, sleeps = make([FakeError(403, "API key not valid")])
    with pytest.raises(LLMError, match="API key"):
        gen.generate("p")
    assert not sleeps and len(gen.client.calls) == 1


def test_model_not_found_switches_to_documented_fallback():
    gen, _ = make([FakeError(404), "hello"], model="gemini-2.5-flash-lite", fallback_model="gemini-3.5-flash-lite")
    out = gen.generate("p")
    assert out.fallback_used and out.model_used == "gemini-3.5-flash-lite"
    assert gen.client.calls == ["gemini-2.5-flash-lite", "gemini-3.5-flash-lite"]


def test_404_without_working_fallback_reports_model_name():
    gen, _ = make([FakeError(404), FakeError(404)], model="a", fallback_model="b")
    with pytest.raises(LLMError, match="not found"):
        gen.generate("p")


def test_timeouts_are_retried():
    gen, _ = make([TimeoutError("request timed out"), "fine"])
    assert gen.generate("p").text == "fine"


def test_prompt_contains_numbered_sources_type_and_history():
    hit = Hit("c1", "population-india", "India has 1.4 billion.", {"document_type": "population_table", "location": "India", "source_title": "List", "source_url": "https://x"})
    prompt = make_prompt("How many?", [hit, hit], [{"question": "old q", "answer": "old a"}])
    assert "[SOURCE 1] (population table; India)" in prompt and "[SOURCE 2]" in prompt
    assert "old q" in prompt and prompt.rstrip().endswith("ANSWER:") and "How many?" in prompt


def test_refusal_sentence_is_in_system_instruction():
    from src.llm import SYSTEM_INSTRUCTION

    assert REFUSAL in SYSTEM_INSTRUCTION
