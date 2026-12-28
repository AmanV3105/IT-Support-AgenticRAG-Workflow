from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]

class Settings(BaseSettings):
    app_name : str = "IT Support Agentic RAG Workflow"
    app_env : str = "development"
    openai_api_key : str = ""
    pinecone_api_key : str = ""
    tavily_api_key : str = ""
    groq_api_key : str = ""
    openai_embedding_model : str = "text-embedding-3-small"
    groq_model : str = "qwen/qwen3.8-27b"
    index_name : str = "agenticRAG-index"
    namespace : str = "agenticRAG-table"
    top_k : int = 1
    max_retries : int = 3
    chat_username: str = ""
    chat_password: str = ""
    session_timeout_minutes: int = Field(default=10, gt=0)
    audit_db_path : str = str(BASE_DIR / "data" / "audit.db")
    upload_dir : str = str(BASE_DIR / "uploads")
    sample_kb_dir : str = str(BASE_DIR / "data" / "sample_kb")
    model_config = SettingsConfigDict(env_file=str(BASE_DIR / ".env"), extra="ignore")

@lru_cache
def get_settings() -> Settings :
    return Settings()