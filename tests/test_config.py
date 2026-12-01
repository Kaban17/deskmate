import pytest
from pydantic import ValidationError

from deskmate.config import Settings


def test_defaults(hostile_env, clean_env, monkeypatch):
    monkeypatch.setenv("API_KEY", "k")
    s = Settings(_env_file=None)
    assert s.llm_model == "claude-sonnet-5-5"
    assert s.bot_mode == "off"
    assert (s.context_window, s.context_ttl_s, s.dialog_idle_minutes) == (20, 3600, 30)


def test_api_key_required(clean_env, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    "mode,missing", [("polling", "TELEGRAM_BOT_TOKEN"), ("webhook", "WEBHOOK_SECRET")]
)
def test_bot_mode_requires_its_settings(monkeypatch, mode, missing):
    for k, v in {
        "API_KEY": "k",
        "BOT_MODE": mode,
        "TELEGRAM_BOT_TOKEN": "t",
        "WEBHOOK_BASE_URL": "https://x",
        "WEBHOOK_SECRET": "s",
    }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv(missing)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("value", ["", "   "])
def test_api_key_must_not_be_blank(monkeypatch, value):
    monkeypatch.setenv("API_KEY", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_fixture_ignores_the_environment(hostile_env, settings):
    assert settings.bot_mode == "off" and settings.telegram_bot_token is None
    assert (settings.llm_model, settings.context_window, settings.prompt_version) == (
        "claude-sonnet-5-5",
        20,
        "v1",
    )


def test_stage2_defaults_and_blank_admin_key(hostile_env, clean_env, monkeypatch):
    monkeypatch.setenv("API_KEY", "k")
    monkeypatch.setenv("ADMIN_API_KEY", "   ")
    s = Settings(_env_file=None)
    assert s.qdrant_url == "http://localhost:6333"
    assert s.qdrant_collection == "deskmate_kb"
    assert s.embedding_url == "http://localhost:8001"
    assert s.embedding_model == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    assert s.embedding_dim == 384
    assert s.kb_dir == "data/kb"
    assert (s.rag_top_k, s.agent_max_steps) == (5, 5)
    assert s.admin_api_key is None
