import pytest
from pydantic import ValidationError

from app.config import Settings
from app.providers.llm import get_llm


def test_defaults(settings):
    assert settings.app_name == "DocuMind"
    assert settings.llm_model == "gpt-4o-mini"
    assert settings.temperature == 0.0


def test_environment_variables_override_defaults(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    monkeypatch.setenv("TEMPERATURE", "0.5")
    settings = Settings(_env_file=None)
    assert settings.llm_model == "gpt-4o"
    assert settings.temperature == 0.5


def test_bad_values_fail_early(monkeypatch):
    monkeypatch.setenv("TEMPERATURE", "very hot")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_api_key_is_hidden_when_printed(settings):
    assert "sk-test" not in str(settings)
    assert "sk-test" not in repr(settings.openai_api_key)


def test_get_llm_uses_settings(settings):
    llm = get_llm(settings)  # builds the client only; no API call is made
    assert llm.model_name == settings.llm_model
    assert llm.temperature == settings.temperature


def test_google_api_key_selects_gemini_providers():
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

    from app.providers.embeddings import get_embeddings

    settings = Settings(
        _env_file=None,
        openai_api_key=None,
        google_api_key="test-google-key",
        llm_model="gemini-2.5-flash",
        embedding_model="gemini-embedding-001",
    )
    assert settings.has_llm_key
    assert settings.use_google()
    assert isinstance(get_llm(settings), ChatGoogleGenerativeAI)
    assert isinstance(get_embeddings(settings), GoogleGenerativeAIEmbeddings)
