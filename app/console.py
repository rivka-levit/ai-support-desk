from app.support_service import (
    SupportService,
    SupportServiceError,
    SupportSummary
)


def print_usage(result: SupportSummary) -> None:
    """Print out the usage statistics."""

    if result.total_tokens is None:
        print('The provider did not return token statistics')
        return

    print(f'Input Tokens: {result.prompt_tokens}')
    print(f'Output Tokens: {result.completion_tokens}')
    print(f'Total Tokens: {result.total_tokens}')


def run_console(
        service: SupportService,
        app_env: str,
        configured_model: str
) -> None:
    print(f'Environment: {app_env}')
    print(f'Configured model: {configured_model}')

    user_text = input('Enter your text message...\n')
    try:
        result = service.summarize(user_text)
    except SupportServiceError as error:
        print(f'Failed to create a summary: {error}')
        return

    print('\nSummary of the request:')
    print(result.text)
    print('\nRequest metrics:')
    print(f'Prompt: {result.prompt_id}@{result.prompt_version}')
    print(f'Response model: {result.model}')
    print(f'Response time: {result.elapsed_seconds:.2f} seconds')
    print_usage(result)
    print(f'Response ID: {result.response_id}')
