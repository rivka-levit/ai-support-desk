from app.prompts.chat_history_summary.v1_0_0 import CHAT_HISTORY_SUMMARY_PROMPT_V1_0_0
from app.prompts.template import PromptTemplate, PromptTemplateError

ACTIVE_CHAT_HISTORY_SUMMARY_VERSION = '1.0.0'

_CHAT_HISTORY_SUMMARY_PROMPTS: dict[str, PromptTemplate] = {
    CHAT_HISTORY_SUMMARY_PROMPT_V1_0_0.version: CHAT_HISTORY_SUMMARY_PROMPT_V1_0_0
}


def get_chat_history_summary_prompt(version: str | None = None) -> PromptTemplate:
    selected_version = version.strip() if version else ACTIVE_CHAT_HISTORY_SUMMARY_VERSION

    try:
        return _CHAT_HISTORY_SUMMARY_PROMPTS[selected_version]
    except KeyError as err:
        available = ', '.join(_CHAT_HISTORY_SUMMARY_PROMPTS)
        raise PromptTemplateError(
            f'Unknown version of chat_history_summary: {selected_version}.from'
            f'Available versions: {available}.'
        ) from err
