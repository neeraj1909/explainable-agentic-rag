from pathlib import Path
from typing import Self

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import (
    AnyHttpUrl,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

OPENAI_BASE_URL = "https://api.openai.com/v1"


class ConfigurationError(RuntimeError):
    """Raised when a runtime operation is missing required configuration."""


class AppSettings(BaseSettings):
    """Typed application settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        populate_by_name=True,
    )

    chat_model: str = Field(default="gpt-5.6-sol", validation_alias="OPENAI_CHAT_MODEL")
    chat_streaming: bool = Field(
        default=True,
        validation_alias="OPENAI_CHAT_STREAMING",
    )
    chat_timeout_seconds: PositiveFloat = Field(
        default=30.0,
        validation_alias="OPENAI_CHAT_TIMEOUT_SECONDS",
    )

    embedding_model: str = Field(
        default="text-embedding-3-large",
        validation_alias="OPENAI_EMBEDDING_MODEL",
    )
    openai_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="OPENAI_API_KEY",
    )
    embedding_timeout_seconds: PositiveFloat = Field(
        default=30.0,
        validation_alias="OPENAI_EMBEDDING_TIMEOUT_SECONDS",
    )

    docs_dir: Path = Field(default=Path("docs"), validation_alias="RAG_DOCS_DIR")
    index_dir: Path = Field(
        default=Path(".rag-index"),
        validation_alias="RAG_INDEX_DIR",
    )
    chunk_size: PositiveInt = Field(
        default=800,
        validation_alias="RAG_CHUNK_SIZE",
    )
    chunk_overlap: NonNegativeInt = Field(
        default=120,
        validation_alias="RAG_CHUNK_OVERLAP",
    )
    top_k: PositiveInt = Field(default=5, validation_alias="RAG_TOP_K")
    fetch_k_multiplier: PositiveInt = Field(
        default=4,
        validation_alias="RAG_FETCH_K_MULTIPLIER",
    )
    use_reranker: bool = Field(
        default=False,
        validation_alias="RAG_USE_RERANKER",
    )
    reranker_embedding_model: str = Field(
        default="text-embedding-3-large",
        validation_alias="RAG_RERANKER_EMBEDDING_MODEL",
    )

    phoenix_enabled: bool = Field(
        default=True,
        validation_alias="PHOENIX_ENABLED",
    )
    phoenix_project_name: str = Field(
        default="explainable-agentic-rag",
        validation_alias="PHOENIX_PROJECT_NAME",
    )
    phoenix_collector_endpoint: AnyHttpUrl = Field(
        default="http://localhost:6006/v1/traces",
        validation_alias="PHOENIX_COLLECTOR_ENDPOINT",
    )

    @field_validator(
        "chat_model",
        "embedding_model",
        "reranker_embedding_model",
        "phoenix_project_name",
    )
    @classmethod
    def require_non_empty_strings(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value

    @model_validator(mode="after")
    def validate_chunk_settings(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE")
        return self

    def require_chat_credentials(self) -> None:
        if self.openai_api_key is None or not self.openai_api_key.get_secret_value():
            raise ConfigurationError(
                "Missing required chat setting: OPENAI_API_KEY. "
                "Set it in the environment or `.env`."
            )

    def require_embedding_credentials(self) -> None:
        if self.openai_api_key is None or not self.openai_api_key.get_secret_value():
            raise ConfigurationError(
                "Missing required embedding setting: OPENAI_API_KEY. "
                "Set it in the environment or `.env`."
            )


def get_settings() -> AppSettings:
    """Load and validate the current process configuration."""

    return AppSettings()


def chat_model_options(model: str) -> dict[str, str]:
    """Use the tool-compatible setting required by the default chat model."""
    return {"reasoning_effort": "none"} if model == "gpt-5.6-sol" else {}


def get_llm_client(
    *,
    settings: AppSettings | None = None,
    streaming: bool | None = None,
    temperature: float | None = None,
) -> ChatOpenAI:
    resolved = settings or get_settings()
    resolved.require_chat_credentials()

    kwargs = {
        "model": resolved.chat_model,
        "api_key": resolved.openai_api_key,
        "base_url": OPENAI_BASE_URL,
        "streaming": (resolved.chat_streaming if streaming is None else streaming),
        "timeout": float(resolved.chat_timeout_seconds),
        **chat_model_options(resolved.chat_model),
    }
    if temperature is not None:
        kwargs["temperature"] = temperature

    return ChatOpenAI(**kwargs)


def get_embedding_client(
    *,
    settings: AppSettings | None = None,
) -> OpenAIEmbeddings:
    resolved = settings or get_settings()
    resolved.require_embedding_credentials()

    return OpenAIEmbeddings(
        model=resolved.embedding_model,
        api_key=resolved.openai_api_key,
        base_url=OPENAI_BASE_URL,
        timeout=float(resolved.embedding_timeout_seconds),
    )
