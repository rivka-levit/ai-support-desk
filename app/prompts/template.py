from dataclasses import dataclass
from string import Template


class PromptTemplateError(ValueError):
    pass


@dataclass(frozen=True)
class PromptTemplate:
    prompt_id: str
    version: str
    body: str
    required_variables: frozenset[str]
    optional_variables: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.prompt_id.strip():
            raise PromptTemplateError('The prompt identifier must not be empty.')
        if not self.version.strip():
            raise PromptTemplateError('The prompt version must not be empty.')

        duplicated = self.required_variables & self.optional_variables
        if duplicated:
            names = ", ".join(sorted(duplicated))
            raise PromptTemplateError(
                f'Variables that are simultaneously mandatory and '
                f'optional: {names}.'
            )

        template = Template(self.body)
        if not template.is_valid():
            raise PromptTemplateError('The text contains an invalid template variable.')

        placeholders = frozenset(template.get_identifiers())
        declared = self.required_variables | self.optional_variables
        if placeholders != declared:
            expected = ', '.join(sorted(declared)) or 'no'
            actual = ', '.join(sorted(placeholders)) or 'no'
            raise PromptTemplateError(
                'The `body` variables do not match those declared.'
                f'Declared: {expected}. Found: {actual}.'
            )

    def render(self, **variables: str) -> str:
        provided = frozenset(variables)
        missing = self.required_variables - provided
        if missing:
            names = ', '.join(sorted(missing))
            raise PromptTemplateError(f'Required variables were not provided: {names}.')

        allowed = self.required_variables | self.optional_variables
        unexpected = provided - allowed
        if unexpected:
            names = ', '.join(sorted(unexpected))
            raise PromptTemplateError(f'Unknown variables passed: {names}.')

        invalid = sorted(
            name for name, value in variables.items()
            if not isinstance(value, str)
        )
        if invalid:
            names = ', '.join(invalid)
            raise PromptTemplateError(f'The values must be strings: {names}.')

        values = {name: '' for name in self.optional_variables}
        values.update(variables)

        return Template(self.body).substitute(values).strip()
