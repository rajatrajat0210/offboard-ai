from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    
    chroma_persist_dir: str = str(ROOT_DIR / "data" / "chroma")

    chroma_collection_name: str = "offboardai"

    ollama_base_url: str = "http://localhost:11434"

    llm_model: str = Field(min_length=1)

    embedding_model: str = Field(min_length=1)

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )