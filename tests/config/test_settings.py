from app.config.settings import Settings


def test_settings_defaults(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_NAME", raising=False)
    settings = Settings(_env_file=None)
    assert settings.openai_api_key == ""
    assert settings.openai_base_url == "https://api.openai.com/v1"
    assert settings.model_name == "gpt-4o-mini"
    assert settings.database_url == "postgresql://agent:agent@localhost:5432/agent"
    assert settings.chroma_persist_dir == "./chroma_data"
    assert settings.langchain_tracing_v2 is False
