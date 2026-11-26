from pathlib import Path

from pydantic import AnyHttpUrl, Field, PositiveInt
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENT_", env_file=".env", extra="ignore", populate_by_name=True)

    database_path: Path = Path("data/agent.sqlite3")
    max_upload_bytes: PositiveInt = 10 * 1024 * 1024
    ollama_url: AnyHttpUrl = AnyHttpUrl("http://localhost:11434")
    embedding_model: str = Field(default="qwen3-embedding:0.6b", min_length=1)
    embedding_dimension: int = Field(default=1024, ge=1, le=8192)
    embedding_timeout: float = Field(default=10.0, gt=0, le=300)
    embedding_batch_size: int = Field(default=16, ge=1, le=128)

    ollama_base_url: AnyHttpUrl = Field(
        default=AnyHttpUrl("http://localhost:11434"), validation_alias="OLLAMA_BASE_URL",
    )
    ollama_chat_model: str = Field(default="qwen3:4b", min_length=1, validation_alias="OLLAMA_CHAT_MODEL")
    ollama_chat_timeout: float = Field(default=60.0, gt=0, le=600, validation_alias="OLLAMA_CHAT_TIMEOUT")
    ollama_chat_temperature: float = Field(default=0.0, ge=0, le=2, validation_alias="OLLAMA_CHAT_TEMPERATURE")
    ollama_chat_num_ctx: int = Field(default=8192, ge=4096, le=65536, validation_alias="OLLAMA_CHAT_NUM_CTX")
    ollama_chat_num_predict: int = Field(
        default=1200, ge=128, le=2048, validation_alias="OLLAMA_CHAT_NUM_PREDICT",
    )
