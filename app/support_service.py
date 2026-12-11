from dataclasses import dataclass
from time import perf_counter

from app.llm.client import LLMClient, Message
from app.llm.errors import LLMClientError
from app.prompts.support_summary import SUPPORT_SUMMARY_PROMPT

DEVELOPER_INSTRUCTION = SUPPORT_SUMMARY_PROMPT.render(
    response_language='russian'
)


class SupportServiceError(RuntimeError):
    pass


@dataclass(frozen=True)
class SupportSummary:
    text: str
    model: str
    elapsed_seconds: float
    prompt_id: str
    prompt_version: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    response_id: str


class SupportService:
    """Implements an AI-based scenario for summarizing an inquiry."""

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm_client = llm_client

    def summarize(self, user_text: str) -> SupportSummary:
        """
        Summarizes the user's text message.
        Return model's summary with statistics.
        """

        text = user_text.strip()
        if not text:
            raise SupportServiceError('The message should not be empty.')

        started_at = perf_counter()
        try:
            llm_result = self._llm_client.generate(self._build_messages(text))
        except LLMClientError as error:
            raise SupportServiceError(
                f'Failed to get a response from the model: {error}'
            ) from error
        elapsed_seconds = perf_counter() - started_at

        if llm_result.finish_reason == "length":
            raise SupportServiceError(
                'Model response stopped due to length limit'
            )
        if llm_result.finish_reason != "stop":
            raise SupportServiceError(
                'The model did not return the completed resume. '
                f'Reason for completion: {llm_result.finish_reason}.'
            )

        summary = self._validate_summary(llm_result.text)

        return SupportSummary(
            text=summary,
            model=llm_result.model,
            elapsed_seconds=elapsed_seconds,
            prompt_id=SUPPORT_SUMMARY_PROMPT.prompt_id,
            prompt_version=SUPPORT_SUMMARY_PROMPT.version,
            prompt_tokens=llm_result.prompt_tokens,
            completion_tokens=llm_result.completion_tokens,
            total_tokens=llm_result.total_tokens,
            response_id=llm_result.response_id,
        )

    @staticmethod
    def _build_messages(user_text: str) -> list[Message]:
        """Constructs a message, adding service information to it."""

        return [
        {
            'role': 'developer',
            'content': DEVELOPER_INSTRUCTION
        },
        {
            'role': 'user',
            'content': '<customer_request>\n'
                       f'{user_text}\n'
                       '</customer_request>'
        }
    ]

    @staticmethod
    def _validate_summary(summary: str | None) -> str:
        """Validates the summary and returns it if it meets the criteria."""

        if summary is None:
            raise SupportServiceError('The model did not return the resume text.')

        cleaned_summary = summary.strip()

        if not cleaned_summary:
            raise SupportServiceError('Model returned an empty resume.')

        return cleaned_summary
