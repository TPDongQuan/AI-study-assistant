"""
Cấu hình tập trung của ứng dụng, đọc từ file .env.
Tất cả các module khác import `settings` từ đây thay vì đọc os.environ trực tiếp.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # OpenRouter (LLM)
    OPENROUTER_API_KEY: str = ""
    OPENROUTER_MODEL: str = "openrouter/free"
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    OPENROUTER_FALLBACK_MODELS: str = ""
    # Model used by the tool-calling agent. It must support tool calling:
    # check it with `python -m scripts.probe_tool_calling --model <id>`. Empty = use OPENROUTER_MODEL.
    OPENROUTER_AGENT_MODEL: str = ""
    APP_NAME: str = "AI Study Note Assistant"
    APP_URL: str = "http://localhost:8000"

    # Embedding
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Chunking
    CHUNK_SIZE: int = 700
    CHUNK_OVERLAP: int = 100

    # Retrieval 
    TOP_K: int = 4

    # Storage 
    STORAGE_DIR: str = "storage"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
