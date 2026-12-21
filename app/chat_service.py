from dataclasses import dataclass
from time import perf_counter
from threading import Lock

from app.chat_history import ChatHistoryError, SlidingWindowHistory
from app.llm.client import LLMClient, Message
from app.llm.errors import LLMClientError
from app.prompts.support_chat import SUPPORT_CHAT_PROMPT


CHAT_INSTRUCTION = SUPPORT_CHAT_PROMPT.render()


class ChatServiceError(RuntimeError):  # noqa
    pass


@dataclass(frozen=True)
class ChatReply:
    text: str
    session_id: str
    history_messages: int
    context_history_messages: int
    removed_history_messages: int
    estimated_prompt_tokens: int
    model: str
    prompt_id: str
    prompt_version: str
    elapsed_seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    response_id: str


class ChatSession:
    messages: list[Message] = []
    lock: Lock = Lock()


class ChatService:
    def __init__(
            self,
            llm_client: LLMClient,
            history_policy: SlidingWindowHistory
    ) -> None:
        self._llm_client = llm_client
        self._history_policy = history_policy
        self._sessions: dict[str, ChatSession] = {}
        self._sessions_lock = Lock()

    def reply(self, session_id: str, user_text: str) -> ChatReply:
        session_key = self._normalize_session_id(session_id)

        text = user_text.strip()
        if not text:
            raise ChatServiceError('The message must not be empty.')

        session = self._get_or_create_session(session_key)
        with session.lock:
            developer_message = self._build_developer_message()
            user_message = self._build_user_message(text)

            try:
                prepared = self._history_policy.prepare(
                    developer_message=developer_message,
                    history=session.messages,
                    user_message=user_message
                )
            except ChatHistoryError as err:
                raise ChatServiceError(
                    f'Failed to prepare the history: {err}'
                ) from err

        started_at = perf_counter()
        try:
            llm_result = self._llm_client.generate(prepared.messages)
        except LLMClientError as error:
            raise ChatServiceError(
                f'Failed to get a response from the model: {error}'
            ) from error
        elapsed_seconds = perf_counter() - started_at

        if llm_result.finish_reason == 'length':
            raise ChatServiceError(
                'The response has been cut off due to a length limit.'
            )
        if llm_result.finish_reason != 'stop':
            raise ChatServiceError(
                f'The model did not return a complete response.'
                f'Finish reason {llm_result.finish_reason}.'
            )

        reply_text = self._validate_reply(llm_result.text)
        assistant_message = {
            'role': 'assistant',
            'content': reply_text
        }
        session.messages.extend([user_message, assistant_message])
        history_messages = len(session.messages)

        return ChatReply(
            text=reply_text,
            session_id=session_key,
            history_messages=history_messages,
            context_history_messages=prepared.context_history_messages,
            removed_history_messages=prepared.removed_history_messages,
            estimated_prompt_tokens=prepared.estimated_tokens,
            model=llm_result.model,
            prompt_id=SUPPORT_CHAT_PROMPT.prompt_id,
            prompt_version=SUPPORT_CHAT_PROMPT.version,
            elapsed_seconds=elapsed_seconds,
            prompt_tokens=llm_result.prompt_tokens,
            completion_tokens=llm_result.completion_tokens,
            total_tokens=llm_result.total_tokens,
            response_id=llm_result.response_id,
        )

    def reset_session(self, session_id: str) -> None:
        session_key = self._normalize_session_id(session_id)
        with self._sessions_lock:
            session = self._sessions.get(session_key)
        if session is None:
            return
        with session.lock:
            session.messages.clear()

    def _get_or_create_session(self, session_id: str) -> ChatSession:
        with self._sessions_lock:
            session = self._sessions.get(session_id)
            if session is None:
                session = ChatSession()
                self._sessions[session_id] = session
            return session

    @staticmethod
    def _normalize_session_id(session_id: str) -> str:
        session_key = session_id.strip()
        if not session_key:
            raise ChatServiceError('The session_id must not be empty.')
        return session_key

    @staticmethod
    def _build_developer_message() -> Message:
        return {
            'role': 'developer',
            'content': CHAT_INSTRUCTION
        }

    @staticmethod
    def _build_user_message(user_text: str) -> Message:
        return {
            "role": "user",
            "content": (
                "<customer_message>\n"
                f"{user_text}\n"
                "</customer_message>"
            )
        }

    @staticmethod
    def _validate_reply(reply: str | None) -> str:
        if reply is None:
            raise ChatServiceError('The model did not return a response text.')

        cleaned_reply = reply.strip()
        if not cleaned_reply:
            raise ChatServiceError('The model returned an empty response.')

        return cleaned_reply
