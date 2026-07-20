"""
Conversation memory - windowed history, keyed by session_id.

Reused from the L1-01 Aria chatbot so this project demonstrates the same
memory-management pattern layered underneath retrieval-augmented answers.
"""

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage

WINDOW_SIZE = 6  # number of turns (human+AI pairs) to retain

_session_store: dict[str, "WindowedChatMessageHistory"] = {}


class WindowedChatMessageHistory(BaseChatMessageHistory):
    def __init__(self, window_size: int = WINDOW_SIZE):
        self.window_size = window_size
        self._messages: list[BaseMessage] = []

    @property
    def messages(self) -> list[BaseMessage]:
        return self._messages

    def add_message(self, message: BaseMessage) -> None:
        self._messages.append(message)
        max_messages = self.window_size * 2
        if len(self._messages) > max_messages:
            self._messages = self._messages[-max_messages:]

    def clear(self) -> None:
        self._messages = []


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in _session_store:
        _session_store[session_id] = WindowedChatMessageHistory()
    return _session_store[session_id]


def clear_session(session_id: str) -> None:
    if session_id in _session_store:
        _session_store[session_id].clear()
