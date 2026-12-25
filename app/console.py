from uuid import uuid4

from app.chat_service import (
    ChatReply,
    ChatService,
    ChatServiceError,
)

try:
    import readline
except ImportError:
    pass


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

    session_id = uuid4().hex
    print(f'Session ID: {session_id}')
    print(f'Commands: \n\t/new - start new dialog, \n\t/exit - quit from the dialog')

    while True:
        user_text = input('\nYou: ')
        command = user_text.strip()
        if command == '/exit':
            return

        if command == '/new':
            service.reset_session(session_id)
            session_id = uuid4().hex
            print(f'New session ID: {session_id}')
            continue

        try:
            result = service.reply(session_id, user_text)
        except ChatServiceError as error:
            print(f'Chat error: {error}')
            continue

        print(f'Assistant: {result.text}')
        print(f'Response session ID: {result.session_id}')
        print(f'Prompt: {result.prompt_id}@{result.prompt_version}')
        print(f'Response time: {result.elapsed_seconds:.2f} seconds')
        print_usage(result)
        print(f'Response ID: {result.response_id}')
        print(f'Number of messages in the history: {result.history_messages}')
        print(f'Number of history messages in the request: {result.context_history_messages}')
        print(f'Number of history messages discarded: {result.removed_history_messages}')
        print(f'Estimated input tokens before the request: {result.estimated_prompt_tokens}')
        print(f'Summary saved: {'yes' if result.has_summary else 'no'}')
        print(f'Summary updated this turn: {'yes' if result.summary_updated else 'no'}')
