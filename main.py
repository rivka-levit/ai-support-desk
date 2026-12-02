from time import perf_counter

import openai
from pydantic import ValidationError

from app.config import Settings
from app.llm.client import LLMClient, LLMResult

SYSTEM_INSTRUCTION = (
    'You are assisting a customer support agent. '
    'Briefly summarize the message in a single sentence. '
    'Use only facts from the message. '
    'Do not invent amounts, dates, reasons, or actions. '
    'If there isn\'t enough data, state this directly.'
    'Reply in the language of the user\'s message.'
)


def print_usage(result: LLMResult) -> None:
    """Print out the usage statistics."""

    if result.total_tokens is None:
        print('The provider did not return token statistics')
        return

    print(f'Input Tokens: {result.prompt_tokens}')
    print(f'Output Tokens: {result.completion_tokens}')
    print(f'Total Tokens: {result.total_tokens}')


def build_messages(user_text: str) -> list[dict[str, str]]:
    """Constructs a message, adding service information to it."""

    messages = [
        {
            'role': 'system',
            'content': SYSTEM_INSTRUCTION
        },
        {
            'role': 'user',
            'content': f'Message: {user_text}'
        }
    ]
    return messages


def validate_summary(summary: str | None) -> str:
    """Validates the summary and returns it if it meets the criteria."""

    if summary is None:
        raise ValueError('Model did not return any text')

    cleaned = summary.strip()

    if not cleaned:
        raise ValueError('Model returned an empty summary')
    if len(cleaned) > 300:
        raise ValueError('The resume turned out too long')

    return cleaned


def summarize_request(client: LLMClient, user_text: str, settings: Settings) -> None:
    """Summarizes the user's text message. Return model's summary with statistics."""

    text = user_text.strip()
    if not text:
        print('Error: Message must not be empty.')
        return

    started_at = perf_counter()

    try:
        result = client.generate(build_messages(text))
    except openai.AuthenticationError:
        print('Authorization error. Check API Key is available.')
    except openai.PermissionDeniedError:
        print('Permission denied error. Check API Key permissions.')
    except openai.RateLimitError:
        print('Rate limit exceeded. Please try again later.')
    except openai.APITimeoutError:
        print(
            "Timeout error. The provider didn't manage to answer within "
            "the allotted time."
        )
    except openai.APIConnectionError:
        print('Connection error. Check the network.')
    except openai.APIStatusError as e:
        print(f'The API returned an error with a status {e.status_code}')
        if e.request_id:
            print(f'Request ID: {e.request_id}')
    except openai.APIError as e:
        print(f'API error occurred: {e}')

    else:
        elapsed_seconds = perf_counter() - started_at

        if result.finish_reason == 'length':
            print(
                'Model response stopped due to length limit: '
                f'{settings.max_output_tokens} tokens'
            )
            return
        if result.finish_reason != 'stop':
            print(
                'The model did not return a completed resume. '
                f'Reason for termination: {result.finish_reason}'
            )
            return

        try:
            answer = validate_summary(result.text)
        except ValueError as err:
            print(f'Incorrect model response: {err}')
            return

        print('Result: ')
        print(answer)

        print('\nStatistics:')
        print(f'Response ID: {result.response_id}')
        print(f'Model: {result.model}')
        print(f'Finish Reason: {result.finish_reason}')
        print(f'Time: {elapsed_seconds:.2f} seconds')
        print_usage(result)


def main() -> None:
    try:
        settings = Settings()  # noqa
    except ValidationError as error:
        print('Configuration error: ')
        for issue in error.errors():
            field = ".".join(str(part) for part in issue["loc"])
            print(f"- {field}: {issue['msg']}")
        return

    client = LLMClient(settings)

    print(f"Environment: {settings.app_env}")
    print(f"Model: {settings.model}")

    user_text = input('Enter your text message...\n')
    summarize_request(client, user_text, settings)


if __name__ == "__main__":
    main()
