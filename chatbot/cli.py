"""
Command-line interface for the RAG chatbot.

Usage:
    python -m chatbot.cli ingest     # build the vector index from DOCUMENTS_DIR
    python -m chatbot.cli chat       # start an interactive RAG conversation
"""

import argparse
import sys
import uuid

from chatbot.config import config
from chatbot.document_loader import chunk_documents, load_documents
from chatbot.llm_backend import check_ollama_connection
from chatbot.memory import clear_session
from chatbot.rag_chain import RagChatbot
from chatbot.vector_store import TfidfVectorStore


def run_ingest():
    print(f"Loading documents from '{config.documents_dir}'...")
    documents = load_documents(config.documents_dir)
    print(f"Loaded {len(documents)} document(s): {[d[0] for d in documents]}")

    chunks = chunk_documents(documents)
    print(f"Split into {len(chunks)} chunk(s) "
          f"(chunk_size={config.chunk_size}, overlap={config.chunk_overlap}).")

    store = TfidfVectorStore()
    store.build(chunks)
    store.save(config.index_dir)
    print(f"Index built and saved to '{config.index_dir}'.")


def run_chat():
    print("=" * 60)
    print("  RAG Chatbot (TF-IDF + FAISS retrieval, Ollama generation)")
    print("=" * 60)
    print("Type your question and press Enter.")
    print("Commands: /sources (show last retrieved chunks), /clear, /exit\n")

    if not check_ollama_connection():
        sys.exit(1)

    store = TfidfVectorStore()
    try:
        store.load(config.index_dir)
    except FileNotFoundError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        sys.exit(1)

    bot = RagChatbot(store)
    session_id = str(uuid.uuid4())
    last_sources = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("/exit", "/quit"):
            print("Goodbye!")
            break
        if user_input.lower() == "/clear":
            clear_session(session_id)
            print("[memory cleared]\n")
            continue
        if user_input.lower() == "/sources":
            if not last_sources:
                print("[no sources retrieved yet]\n")
            else:
                for i, s in enumerate(last_sources, start=1):
                    print(f"  [{i}] {s.source} (chunk #{s.chunk_index}, score={s.score:.2f})")
                print()
            continue

        try:
            response = bot.send(user_input, session_id=session_id)
            last_sources = response.sources
            print(f"Assistant: {response.answer}\n")
        except (ValueError, RuntimeError) as exc:
            print(f"[error] {exc}\n", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="RAG chatbot CLI")
    parser.add_argument("command", choices=["ingest", "chat"], help="Command to run")
    args = parser.parse_args()

    if args.command == "ingest":
        run_ingest()
    else:
        run_chat()


if __name__ == "__main__":
    main()
