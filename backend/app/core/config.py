"""Environment-backed settings (pydantic-settings); secrets never hardcoded."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=("../.env", ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    supabase_url: str = ""
    supabase_anon_key: str = ""
    supabase_service_role_key: str = ""
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "openai/gpt-oss-120b"
    jina_api_key: str = ""
    embed_model: str = "gemini-embedding-001"


settings = Settings()
