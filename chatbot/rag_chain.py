"""
RAG chain assembly: retrieval + generation pipeline.

Flow per message:
 1. Embed the user's query with the same TF-IDF vectorizer used to build
    the index, and retrieve the top-k most similar chunks via FAISS.
 2. Format those chunks into a single context block, labeled by source.
 3. Feed {context, history, input} into the prompt -> LLM -> parser chain.
 4. Return both the generated answer and the retrieved sources, so the
    caller can display citations alongside the response.
"""

from dataclasses import dataclass

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

from chatbot.config import config
from chatbot.llm_backend import get_llm
from chatbot.memory import get_session_history
from chatbot.prompts import rag_prompt
from chatbot.vector_store import SearchResult, TfidfVectorStore


@dataclass
class RagResponse:
    answer: str
    sources: list[SearchResult]


def _format_context(results: list[SearchResult]) -> str:
    if not results:
        return "No relevant context was found in the indexed documents."

    blocks = []
    for i, r in enumerate(results, start=1):
        blocks.append(
            f"[{i}] (source: {r.source}, chunk #{r.chunk_index}, "
            f"relevance: {r.score:.2f})\n{r.text}"
        )
    return "\n\n".join(blocks)


class RagChatbot:
    def __init__(self, vector_store: TfidfVectorStore):
        self.vector_store = vector_store
        self.llm = get_llm()

        base_chain = rag_prompt | self.llm | StrOutputParser()
        self.chain = RunnableWithMessageHistory(
            base_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="history",
        )

    def send(self, message: str, session_id: str = "default") -> RagResponse:
        if not message or not message.strip():
            raise ValueError("Message cannot be empty")

        results = self.vector_store.search(message, top_k=config.top_k)
        context = _format_context(results)

        try:
            answer = self.chain.invoke(
                {"input": message, "context": context},
                config={"configurable": {"session_id": session_id}},
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to get a response from the LLM: {exc}") from exc

        return RagResponse(answer=answer, sources=results)
