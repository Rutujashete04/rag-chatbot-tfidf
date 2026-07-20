"""
Vector store: TF-IDF embeddings indexed with FAISS.

Why TF-IDF instead of a neural embedding model? It requires no model
download, no GPU, and no external API - the entire pipeline runs offline
in milliseconds. This mirrors the TF-IDF embedding backend already used in
the candidate's Agentic RAG Document Assistant project, chosen there for
the same reasons.

TF-IDF vectors are sparse; FAISS operates on dense arrays, so vectors are
densified and L2-normalized, letting an inner-product FAISS index
(IndexFlatIP) double as cosine similarity search.
"""

import pickle
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from chatbot.document_loader import Chunk


@dataclass
class SearchResult:
    text: str
    source: str
    chunk_index: int
    score: float


class TfidfVectorStore:
    def __init__(self):
        self.vectorizer: TfidfVectorizer | None = None
        self.index: faiss.Index | None = None
        self.chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]) -> None:
        """Fits the TF-IDF vectorizer on all chunks and builds the FAISS index."""
        self.chunks = chunks
        texts = [c.text for c in chunks]

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=20000,
            ngram_range=(1, 2),
        )
        tfidf_matrix = self.vectorizer.fit_transform(texts)

        dense = tfidf_matrix.toarray().astype("float32")
        dense = normalize(dense, norm="l2", axis=1)

        dim = dense.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(dense)

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        if self.vectorizer is None or self.index is None:
            raise RuntimeError("Vector store has not been built or loaded yet.")

        query_vec = self.vectorizer.transform([query]).toarray().astype("float32")
        query_vec = normalize(query_vec, norm="l2", axis=1)

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx]
            results.append(
                SearchResult(
                    text=chunk.text,
                    source=chunk.source,
                    chunk_index=chunk.chunk_index,
                    score=float(score),
                )
            )
        return results

    def save(self, index_dir: str) -> None:
        directory = Path(index_dir)
        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(directory / "index.faiss"))
        with open(directory / "vectorizer.pkl", "wb") as f:
            pickle.dump(self.vectorizer, f)
        with open(directory / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)

    def load(self, index_dir: str) -> None:
        directory = Path(index_dir)
        index_path = directory / "index.faiss"
        vectorizer_path = directory / "vectorizer.pkl"
        chunks_path = directory / "chunks.pkl"

        if not (index_path.exists() and vectorizer_path.exists() and chunks_path.exists()):
            raise FileNotFoundError(
                f"No index found in '{index_dir}'. Run the ingest command first: "
                f"python -m chatbot.cli ingest"
            )

        self.index = faiss.read_index(str(index_path))
        with open(vectorizer_path, "rb") as f:
            self.vectorizer = pickle.load(f)
        with open(chunks_path, "rb") as f:
            self.chunks = pickle.load(f)
