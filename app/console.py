from app.chat_service import (
    ChatReply,
    ChatService,
    ChatServiceError,
)


def print_usage(result: ChatReply) -> None:
    """Print out the usage statistics."""

    if result.total_tokens is None:
        print('The provider did not return token statistics')
        return

    print(f'Input Tokens: {result.prompt_tokens}')
    print(f'Output Tokens: {result.completion_tokens}')
    print(f'Total Tokens: {result.total_tokens}')


def run_console(
        service: ChatService,
        app_env: str,
        configured_model: str
) -> None:
    print(f'Environment: {app_env}')
    print(f'Configured model: {configured_model}')
    print('Type `/exit` to quit.')

    while True:
        user_text = input('\nYou: ')
        if user_text == '/exit':
            return

        try:
            result = service.reply(user_text)
        except ChatServiceError as error:
            print(f'Chat error: {error}')
            continue

        print(f'Assistant: {result.text}')
        print(f'Prompt: {result.prompt_id}@{result.prompt_version}')
        print(f'Response time: {result.elapsed_seconds:.2f} seconds')
        print_usage(result)
        print(f'Response ID: {result.response_id}')
        print(f'Messages in the history: {result.history_messages}')
