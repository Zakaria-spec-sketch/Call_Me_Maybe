# ABOUTME: Resolves natural language prompts into function calls via constrained decoding.
# ABOUTME: Builds one JSON object incrementally; the model only fills in values.

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, TYPE_CHECKING

from .constrained import (
    BooleanGrammar,
    EnumGrammar,
    Grammar,
    IntegerGrammar,
    NumberGrammar,
    RegexGrammar,
    generate_constrained,
)
from .models import FunctionCallResult, FunctionDefinition
from .vocab import TokenVocabulary

if TYPE_CHECKING:
    from llm_sdk.llm_sdk import Small_LLM_Model


class FunctionCallingError(Exception):
    """Raised when a prompt cannot be resolved to a valid function call."""


STRING_TOKEN_BUDGET = 48


def _string_grammar() -> Grammar:
    # RegexGrammar allows backslashes, so regex values like \\d+ are reachable.
    return RegexGrammar(STRING_TOKEN_BUDGET)


_GRAMMAR_FACTORIES: Dict[str, Callable[[], Grammar]] = {
    "number": NumberGrammar,
    "integer": IntegerGrammar,
    "boolean": BooleanGrammar,
    "string": _string_grammar,
}


def _build_base_prompt(functions: List[FunctionDefinition]) -> str:
    """Instructions + example + function catalog, up to '[USER REQUEST]'."""
    prompt = (
        "You are a function-calling AI. You must select the correct function "
        "from the list below and extract its parameters based on the user's "
        "request. Your output must be strictly in valid JSON format. String "
        "values are JSON-escaped (a backslash is written as \\\\).\n\n"
        "[EXAMPLES]\n"
        "User Request: What is the sum of -2 and 3?\n"
        "Output:\n"
        '{"prompt": "What is the sum of -2 and 3?", "name": "fn_add", '
        '"parameters": {"a": -2.0, "b": 3.0}}\n\n'
        "User Request: Replace all whitespace in 'a b' with underscores\n"
        "Output:\n"
        '{"prompt": "Replace all whitespace in \'a b\' with underscores", '
        '"name": "fn_replace", "parameters": {"source_string": "a b", '
        '"regex": "\\\\s+", "replacement": "_"}}\n\n'
        "[AVAILABLE FUNCTIONS]\n"
    )
    for fn in functions:
        params = ", ".join(
            f"{name} ({'float' if spec.type == 'number' else spec.type})"
            for name, spec in fn.parameters.items()
        )
        prompt += f"Name: {fn.name}\n"
        prompt += f"Description: {fn.description}\n"
        prompt += f"Parameters: {params if params else 'None'}\n\n"
    prompt += "[USER REQUEST]\n"
    return prompt


def _coerce_value(param_type: str, raw_text: str) -> Any:
    raw_text = raw_text.strip()
    if param_type == "number":
        return float(raw_text)
    if param_type == "integer":
        return int(float(raw_text))
    if param_type == "boolean":
        return raw_text.lower() == "true"
    # Strings are generated as the body of a JSON string: undo JSON escaping.
    try:
        decoded = json.loads(f'"{raw_text}"')
        return decoded if isinstance(decoded, str) else raw_text
    except ValueError:
        return raw_text


class FunctionCaller:
    """Resolves natural language prompts into structured function calls."""

    def __init__(self, model: "Small_LLM_Model") -> None:
        self._model = model
        self._vocab = TokenVocabulary(model.get_path_to_vocab_file())

    def _generate(self, text: str, grammar: Grammar) -> str:
        """Run constrained decoding as a continuation of *text*."""
        input_ids = self._model.encode(text)[0].tolist()
        return generate_constrained(self._model, self._vocab, input_ids, grammar)

    def select_function(
        self, text: str, functions: List[FunctionDefinition]
    ) -> FunctionDefinition:
        """*text* must end right after the opening quote of the "name" value."""
        if not functions:
            raise FunctionCallingError("No function definitions are available.")
        chosen = self._generate(text, EnumGrammar([fn.name for fn in functions]))
        for fn in functions:
            if fn.name == chosen:
                return fn
        raise FunctionCallingError(f"LLM produced an unknown function name: {chosen!r}")

    def extract_parameters(
        self, text: str, function: FunctionDefinition
    ) -> Dict[str, Any]:
        """*text* must end right after '"parameters": {'."""
        parameters: Dict[str, Any] = {}
        for index, (param_name, spec) in enumerate(function.parameters.items()):
            factory = _GRAMMAR_FACTORIES.get(spec.type)
            if factory is None:
                raise FunctionCallingError(
                    f"No grammar configured for parameter type {spec.type!r}."
                )
            is_string = spec.type == "string"

            # Force the structure ourselves: separator, key, opening quote.
            text += ", " if index else ""
            text += f'"{param_name}": ' + ('"' if is_string else "")

            raw_value = self._generate(text, factory())
            if raw_value == "":
                raise FunctionCallingError(
                    f"Could not extract a value for parameter '{param_name}' "
                    f"of function '{function.name}'."
                )
            try:
                parameters[param_name] = _coerce_value(spec.type, raw_value)
            except ValueError as exc:
                raise FunctionCallingError(
                    f"Extracted value {raw_value!r} for '{param_name}' is not a "
                    f"valid {spec.type}."
                ) from exc

            # Feed the committed value back so the next parameter sees it.
            text += raw_value + ('"' if is_string else "")
        return parameters

    def resolve(
        self, prompt: str, functions: List[FunctionDefinition]
    ) -> FunctionCallResult:
        """Resolve a single natural language prompt into a FunctionCallResult."""
        text = (
            _build_base_prompt(functions)
            + f"{json.dumps(prompt)}\n\n[JSON OUTPUT]\n"
            + f'{{"prompt": {json.dumps(prompt)}, "name": "'
        )
        function = self.select_function(text, functions)
        text += f'{function.name}", "parameters": {{'
        parameters = self.extract_parameters(text, function)
        return FunctionCallResult(prompt=prompt, name=function.name, parameters=parameters)