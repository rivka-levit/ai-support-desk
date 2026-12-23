from app.prompts.template import PromptTemplate, PromptTemplateError
from app.prompts.support_chat.v1_0_0 import SUPPORT_CHAT_PROMPT_V1_0_0
from app.prompts.support_chat.v1_1_0 import SUPPORT_CHAT_PROMPT_V1_1_0

ACTIVE_SUPPORT_CHAT_VERSION = '1.1.0'

_SUPPORT_CHAT_PROMPTS: dict[str, PromptTemplate] = {
    SUPPORT_CHAT_PROMPT_V1_0_0.version: SUPPORT_CHAT_PROMPT_V1_0_0,
    SUPPORT_CHAT_PROMPT_V1_1_0.version: SUPPORT_CHAT_PROMPT_V1_1_0,
}


def get_support_chat_prompt(version: str | None = None) -> PromptTemplate:
    selected_version = version.strip() if version else ACTIVE_SUPPORT_CHAT_VERSION
    try:
        return _SUPPORT_CHAT_PROMPTS[selected_version]
    except KeyError as error:
        available = ', '.join(_SUPPORT_CHAT_PROMPTS)
        raise PromptTemplateError(
            f'Unknown version of support_chat: {selected_version}. '
            f'Available: {available}'
        ) from error


def list_support_chat_versions() -> tuple[str, ...]:
    return tuple(_SUPPORT_CHAT_PROMPTS)
