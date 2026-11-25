from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import config

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["data_explorer", "analytics", "performance", "about", "chat"]


@pytest.fixture()
def app_env(index_dir, monkeypatch):
    monkeypatch.setattr(config, "VECTOR_STORE_PATH", index_dir)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.syspath_prepend(str(ROOT))


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_exceptions(app_env, page):
    at = AppTest.from_file(str(ROOT / "app_pages" / f"{page}.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]


def test_main_app_with_navigation_renders(app_env):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not at.exception and at.title[0].value == "Chat"


def test_chat_answers_in_retrieval_only_mode_and_resets(app_env):
    at = AppTest.from_file(str(ROOT / "app_pages" / "chat.py"), default_timeout=180).run()
    at.session_state["pending_question"] = "What is the population of India?"
    at.run()
    assert not at.exception
    messages = at.session_state["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["result"]["status"] == "retrieval_only" and messages[1]["result"]["sources"]


def test_chat_without_index_shows_instruction_not_traceback(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VECTOR_STORE_PATH", tmp_path / "missing")
    monkeypatch.syspath_prepend(str(ROOT))
    at = AppTest.from_file(str(ROOT / "app_pages" / "chat.py"), default_timeout=60).run()
    assert not at.exception and any("build_index.py" in e.value for e in at.error)


def test_data_pages_work_when_gemini_and_index_are_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VECTOR_STORE_PATH", tmp_path / "missing")
    monkeypatch.syspath_prepend(str(ROOT))
    for page in ("data_explorer", "analytics", "about"):
        at = AppTest.from_file(str(ROOT / "app_pages" / f"{page}.py"), default_timeout=120).run()
        assert not at.exception, page
