"""
Environment-based configuration for the RAG chatbot.

Same pattern as the L1-01 Aria chatbot: one immutable Config object,
validated at startup, read by every other module.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    ollama_model: str
    ollama_base_url: str
    llm_temperature: float
    documents_dir: str
    index_dir: str
    chunk_size: int
    chunk_overlap: int
    top_k: int

    @classmethod
    def from_env(cls) -> "Config":
        try:
            temperature = float(os.getenv("LLM_TEMPERATURE", "0.3"))
        except ValueError:
            raise ValueError("LLM_TEMPERATURE must be a valid float")

        try:
            chunk_size = int(os.getenv("CHUNK_SIZE", "500"))
            chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "75"))
            top_k = int(os.getenv("TOP_K", "3"))
        except ValueError:
            raise ValueError("CHUNK_SIZE, CHUNK_OVERLAP, and TOP_K must be integers")

        if chunk_overlap >= chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")

        return cls(
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            llm_temperature=temperature,
            documents_dir=os.getenv("DOCUMENTS_DIR", "data"),
            index_dir=os.getenv("INDEX_DIR", "index_store"),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=top_k,
        )


config = Config.from_env()
