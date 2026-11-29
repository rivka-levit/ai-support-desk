import os
from time import perf_counter

import openai
from dotenv import load_dotenv
from openai import OpenAI

TEMPERATURE = 0.2
MAX_OUTPUT_TOKENS = 80

SYSTEM_INSTRUCTION = (
    'You are assisting a customer support agent. '
    'Briefly summarize the message in a single sentence. '
    'Use only facts from the message. '
    'Do not invent amounts, dates, reasons, or actions. '
    'If there isn\'t enough data, state this directly.'
    'Reply in the language of the user\'s message.'
)


def print_usage(usage) -> None:
    """Print out the usage statistics."""

    if usage is None:
        print('The provider did not return token statistics')
        return

    print(f'Input Tokens: {usage.prompt_tokens}')
    print(f'Output Tokens: {usage.completion_tokens}')
    print(f'Total Tokens: {usage.total_tokens}')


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


def summarize_request(client: OpenAI, model_name: str | None, user_text: str) -> None:
    """Summarizes the user's text message. Return model's summary with statistics."""

    text = user_text.strip()
    if not text:
        print('Error: Message must not be empty.')
        return

    if not model_name:
        print('Model name not found.')
        return

    started_at = perf_counter()

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=build_messages(text),
            temperature=TEMPERATURE,
            reasoning_effort="none",  # for gpt-6-luna
            max_completion_tokens=MAX_OUTPUT_TOKENS
        )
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
        choice = response.choices[0]

        if choice.finish_reason == 'length':
            print(
                'Model response stopped due to length limit. '
                'Increase MAX_OUTPUT_TOKENS or shorten the task'
            )
            return
        if choice.finish_reason != 'stop':
            print(
                'The model did not return a completed resume. '
                f'Reason for termination: {choice.finish_reason}'
            )
            return

        try:
            answer = validate_summary(choice.message.content)
        except ValueError as err:
            print(f'Incorrect model response: {err}')
            return

        print('Result: ')
        print(answer)

        print('\nStatistics:')
        print(f'Response ID: {response.id}')
        print(f'Model: {response.model}')
        print(f'Finish Reason: {choice.finish_reason}')
        print(f'Time: {elapsed_seconds:.2f} seconds')
        print_usage(response.usage)


def main() -> None:
    load_dotenv()

    token = os.getenv('GPT_API_KEY')
    if not token:
        raise SystemExit(
            'Environment variable "GPT_API_KEY" is not found. '
            'Check .env file in root project.'
        )
    client = OpenAI(api_key=token)
    model_name = os.getenv('MODEL')
    user_text = input('Enter your text message...\n')
    summarize_request(client, model_name, user_text)


if __name__ == "__main__":
    main()
