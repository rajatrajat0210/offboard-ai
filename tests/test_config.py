from app.core.config import Settings


def test_settings_load_from_env_file(tmp_path, monkeypatch):

    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)

    env_file = tmp_path / ".env"

    env_file.write_text(
        "LLM_MODEL=test-llm\n"
        "EMBEDDING_MODEL=test-embedding\n"
    )

    settings = Settings(_env_file=env_file)

    assert settings.llm_model == "test-llm"
    assert settings.embedding_model == "test-embedding"


def test_ollama_default_url():

    settings = Settings(
        _env_file=None,
        llm_model="test-llm",
        embedding_model="test-embedding",
    )

    assert settings.ollama_base_url == "http://localhost:11434"