"""
Document ingestion: loads PDF/TXT files and splits them into overlapping
chunks suitable for embedding and retrieval.
"""

from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from chatbot.config import config

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


@dataclass
class Chunk:
    text: str
    source: str
    chunk_index: int


def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return "\n".join(pages)


def load_documents(documents_dir: str) -> list[tuple[str, str]]:
    """Returns a list of (source_filename, full_text) tuples."""
    directory = Path(documents_dir)
    if not directory.exists():
        raise FileNotFoundError(
            f"Documents directory '{documents_dir}' does not exist. "
            f"Create it and add .pdf/.txt files, or set DOCUMENTS_DIR in .env."
        )

    documents = []
    files = sorted(
        p for p in directory.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(
            f"No .pdf or .txt files found in '{documents_dir}'."
        )

    for path in files:
        try:
            if path.suffix.lower() == ".pdf":
                text = _read_pdf(path)
            else:
                text = _read_txt(path)
            if text.strip():
                documents.append((path.name, text))
            else:
                print(f"[warning] '{path.name}' produced no extractable text - skipping.")
        except Exception as exc:
            print(f"[warning] Failed to read '{path.name}': {exc} - skipping.")

    if not documents:
        raise ValueError("No readable text could be extracted from any document.")

    return documents


def chunk_documents(documents: list[tuple[str, str]]) -> list[Chunk]:
    """Splits each document's text into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Chunk] = []
    for source, text in documents:
        pieces = splitter.split_text(text)
        for idx, piece in enumerate(pieces):
            chunks.append(Chunk(text=piece, source=source, chunk_index=idx))

    if not chunks:
        raise ValueError("Chunking produced zero chunks - check source documents.")

    return chunks
