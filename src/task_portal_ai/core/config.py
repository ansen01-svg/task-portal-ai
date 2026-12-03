from decimal import Decimal
from functools import lru_cache

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    debug: bool = False
    log_level: str = "INFO"

    database_url: str

    # Must match the Node API (task-portal-api) — we only verify its tokens, never issue them.
    access_token_secret: SecretStr
    jwt_algorithm: str = "HS256"
    jwt_issuer: str = "task-portal"
    jwt_audience: str = "user"
    auth_cookie_name: str = "access_token"

    cors_origins: list[str] = ["http://localhost:3000"]

    # task-portal-api (Node). Tools call it as the logged-in user.
    portal_api_url: str = "http://localhost:4000"
    portal_timeout_seconds: float = 15
    # Shared with Node: Node calls /index/*, we call Node's /internal/*. None = RAG off.
    internal_api_key: SecretStr | None = None

    # Voyage embeddings + rerank (search_tasks). None = RAG off.
    voyage_api_key: SecretStr | None = None

    # LLM
    anthropic_api_key: SecretStr
    chat_model: str = "claude-sonnet-5-5"
    title_model: str = "claude-haiku-5-5"
    # Reads images and scanned PDFs from project files (small model, like Bobby's transcription)
    vision_model: str = "claude-haiku-5-5"
    max_output_tokens: int = 4096

    # Daily spend caps in USD (0 = no cap). Anthropic's Console only has monthly limits.
    daily_limit_usd: Decimal = Decimal(20)  # everyone together
    daily_user_limit_usd: Decimal = Decimal(5)  # one person
    spend_timezone: str = "Asia/Kolkata"  # where "a day" starts and ends

    @field_validator("internal_api_key", "voyage_api_key", mode="before")
    @classmethod
    def empty_is_none(cls, value: object) -> object:
        """`KEY=` in .env means not set."""
        return value or None


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # values come from the environment


settings = get_settings()
