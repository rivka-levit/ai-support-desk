from dataclasses import dataclass

import tiktoken

from app.llm.client import Message

TOKENS_PER_MESSAGE = 3
REPLY_PRIMER_TOKENS = 3


class ChatHistoryError(RuntimeError):
    pass


@dataclass(frozen=True)
class PreparedHistory:
    messages: list[Message]
    estimated_tokens: int
    context_history_messages: int
    removed_history_messages: int


class TokenCounter:
    def __init__(self, encoding_name: str = 'o200k_base') -> None:
        self._encoding = tiktoken.get_encoding(encoding_name)

    def count_text(self, text: str) -> int:
        """Count tokens in the text."""
        return len(self._encoding.encode(text))

    def count_messages(self, messages: list[Message]) -> int:
        """Count total tokens in all the messages in the list."""
        total = REPLY_PRIMER_TOKENS
        for message in messages:
            total += TOKENS_PER_MESSAGE
            total += self.count_text(message['role'])
            total += self.count_text(message['content'])
        return total
