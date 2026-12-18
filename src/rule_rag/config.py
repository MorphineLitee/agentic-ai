from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    openai_api_key: str = ""
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    chroma_path: str = str(ROOT / "chroma_db")
    collection_name: str = "recon_rules"

    # retrieval
    dense_k: int = 20          # candidates pulled from the vector index
    sparse_k: int = 20         # candidates pulled from BM25
    rrf_k: int = 60            # reciprocal-rank-fusion constant
    top_k: int = 5             # options shown to the user
    min_score: float = 0.40    # final score below this is not shown (tune on real data)
    w_retrieval: float = 0.35  # weight of fused retrieval score in the final score
    w_structure: float = 0.65  # weight of structural (field-level) similarity


def get_settings() -> Settings:
    return Settings()
