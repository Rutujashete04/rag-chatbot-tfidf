"""
Prompt design for the RAG chatbot.

The system prompt explicitly instructs the model to ground its answers in
the retrieved context and to admit when the context doesn't contain the
answer, rather than falling back to ungrounded generation.
"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

SYSTEM_PROMPT = """You are a document assistant. Answer the user's question
using ONLY the context provided below, which was retrieved from the
user's own documents.

Rules:
- Base your answer strictly on the given context. Do not use outside
  knowledge or make assumptions beyond what the context supports.
- If the context does not contain enough information to answer, say so
  clearly instead of guessing.
- When relevant, mention which source document your answer is drawn from.
- Be concise and directly answer the question first, then add supporting
  detail if useful.

Context:
{context}
"""

rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ]
)
