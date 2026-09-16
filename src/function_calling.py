from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, NamedTuple, Optional, TYPE_CHECKING

from .constrained import (
    BooleanGrammar,
    EnumGrammar,
    Grammar,
    IntegerGrammar,
    NumberGrammar,
    StringGrammar,
    generate_constrained,
)


from .models import FunctionCallResult, FunctionDefinition
from .vocab import TokenVocabulary

if TYPE_CHECKING:
    from llm_sdk import Small_LLM_Model


class FunctionCallingError(Exception):
    """Raised when a prompt cannot be resolved to a valid function call."""


def _wrap_chat(system: str, turns: List[tuple[str, str]]) -> str:
    parts = [f"<|im_start|>system\n{system}<|im_end|>\n"]
    for role, content in turns:
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def _build_function_selection_prompt(prompt: str, functions: List[FunctionDefinition]) -> str:
    system = (
        "You are a function dispatcher. Read the user request and reply with ONLY "
        "the name of the single best matching function from the list below. Never "
        "answer the question itself, never add punctuation or explanation."
    )
    catalog_lines = []
    for fn in functions:
        params = ", ".join(f"{name}: {spec.type}" for name, spec in fn.parameters.items())
        catalog_lines.append(f"- {fn.name}({params}): {fn.description}")
    catalog = "\n".join(catalog_lines)


    final_user = f"Available functions:\n{catalog}\n\nUser request: {prompt}"

    return _wrap_chat(
        system,
        [
            ("user", final_user),
        ],
    )

_ORDINAL_WORDS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
}
_CARDINAL_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
}


def _ordinal_word(n: int) -> str:
    return _ORDINAL_WORDS.get(n, f"number-{n}-in-order")


def _cardinal_word(n: int) -> str:
    return _CARDINAL_WORDS.get(n, str(n))


def _format_extraction_question(
    prompt: str,
    function_name: str,
    function_description: str,
    param_name: str,
    param_type: str,
    param_index: int,
    param_count: int,
    known_parameters: Optional[Dict[str, Any]] = None,
) -> str:
    """Build the user-turn text for a single parameter-extraction question.
    """
    lines = [
        f"Target function: {function_name} ({function_description})",
        f"Parameter to extract: '{param_name}' (type {param_type}); it is the "
        f"{_ordinal_word(param_index)} of {_cardinal_word(param_count)} argument(s).",
    ]
    if known_parameters:
        lines.append(
            "Already extracted for THIS SAME function call (do not repeat these "
            "values or avoid overlapping with them just because they're listed here "
            "- extract whatever this specific parameter actually calls for): "
            f"{json.dumps(known_parameters)}"
        )
    lines.append(f"User request: {prompt}")
    if param_type == "string" and ("'" in prompt or '"' in prompt):
        lines.append(
            f"(If more than one quoted span appears above, make sure your answer for "
            f"'{param_name}' reproduces the full correct span in its entirety, all the way "
            "to its own matching closing quote - do not stop early just because a shorter "
            "quoted word appears earlier in the same sentence.)"
        )
    return "\n".join(lines)


_REGEX_PARAM_KEYWORDS = ("regex", "pattern")


def _is_regex_parameter(param_name: str) -> bool:
    """Whether *param_name* refers to a search-pattern argument.

    These need a completely different extraction strategy from ordinary
    string arguments (see `_REGEX_RULE` below), so they're routed to a
    dedicated few-shot bank instead of the generic string one.
    """
    lowered = param_name.lower()
    return any(keyword in lowered for keyword in _REGEX_PARAM_KEYWORDS)



_REGEX_RULE = (
    "Extract ONLY the regex parameter. Never return the source text or replacement.\n"
    "If the request names a quoted target word, reply with that word only.\n"
    "Otherwise, if it describes a category, use: [0-9]+ for numbers, "
    "[aeiouAEIOU] for vowels, [A-Z]+ for uppercase, or [a-z]+ for lowercase.\n"
    "Do not use \\d, \\w, or \\s; use bracket expressions instead."
)

_REGEX_FEW_SHOT: List[tuple[str, str]] = [
    (
        _format_extraction_question(
            "Replace all numbers in 'I have 3 bombs and 5 pens' with COUNT",
            "fn_sample_text_transform",
            "Find a pattern inside a text and replace it with another string.",
            "regex",
            "string",
            2,
            3,
            known_parameters={"input_text": "I have 3 bombs and 5 pens"},
        ),
        "[0-9]+",
    ),
    (
        _format_extraction_question(
            "Replace all vowels in 'quick brown fox jumps' with STAR",
            "fn_sample_text_transform",
            "Find a pattern inside a text and replace it with another string.",
            "regex",
            "string",
            2,
            3,
            known_parameters={"input_text": "quick brown fox jumps"},
        ),
        "[aeiouAEIOU]",
    ),
    (
        _format_extraction_question(
            "Substitute the word 'quick' with 'slow' in 'The quick brown fox jumps over the lazy dog'",
            "fn_sample_text_transform",
            "Find a pattern inside a text and replace it with another string.",
            "regex",
            "string",
            2,
            3,
            known_parameters={"input_text": "The quick brown fox jumps over the lazy dog"},
        ),
        "quick",
    ),

    (
        _format_extraction_question(
            "Substitute the word 'bat' with 'ball' in 'The bat flew past the batter and another bat'",
            "fn_sample_text_transform",
            "Find a pattern inside a text and replace it with another string.",
            "regex",
            "string",
            2,
            3,
            known_parameters={"input_text": "The bat flew past the batter and another bat"},
        ),
        "bat",
    ),
]


_REPLACEMENT_PARAM_KEYWORDS = ("replacement", "replace_with")


def _is_replacement_parameter(param_name: str) -> bool:
    """Whether *param_name* refers to the substitution's replacement text."""
    lowered = param_name.lower()
    return any(keyword in lowered for keyword in _REPLACEMENT_PARAM_KEYWORDS)



_REPLACEMENT_RULE = (
    "Extract ONLY the replacement text inserted by the substitution. "
    "If the request names a punctuation/symbol character, return only that character: "
    "asterisk/star=*, hyphen/dash=-, underscore=_, period/dot=., hash/pound=#, "
    "space=one space. Otherwise return the literal replacement string exactly as written "
    "(e.g., NUMBERS). Do not interpret or translate."
)

_REPLACEMENT_FEW_SHOT: List[tuple[str, str]] = [
    (
        _format_extraction_question(
            "Replace all vowels in 'quick brown fox jumps' with asterisks",
            "fn_sample_text_transform",
            "Find a pattern inside a text and replace it with another string.",
            "replacement",
            "string",
            3,
            3,
            known_parameters={"input_text": "quick brown fox jumps", "regex": "[aeiouAEIOU]"},
        ),
        "*",
    ),
    (
        _format_extraction_question(
            "Replace all numbers in 'I have 3 cats and 5 dogs' with COUNT",
            "fn_sample_text_transform",
            "Find a pattern inside a text and replace it with another string.",
            "replacement",
            "string",
            3,
            3,
            known_parameters={"input_text": "I have 3 cats and 5 dogs", "regex": "[0-9]+"},
        ),
        "COUNT",
    ),
    (
        _format_extraction_question(
            "Substitute the word 'bat' with 'ball' in 'The bat flew past the batter and another bat'",
            "fn_sample_text_transform",
            "Find a pattern inside a text and replace it with another string.",
            "regex",
            "string",
            3,
            3,
            known_parameters={"input_text": "The bat flew past the batter and another bat"},
        ),
        "ball",
    ),
]


class _ParamTypeConfig(NamedTuple):
    """Everything specific to one parameter type: how to prompt for it, how to constrain it."""

    few_shot: List[tuple[str, str]]
    rule: str
    grammar_factory: Callable[[], Grammar]


_PARAM_TYPE_CONFIGS: Dict[str, _ParamTypeConfig] = {
    "number": _ParamTypeConfig(
        few_shot=[

            (
                _format_extraction_question(
                    "What is the sum of 128 and 764?",
                    "fn_sample_add_values",
                    "Add two numeric values together and return their sum.",
                    "value_one",
                    "number",
                    1,
                    2,
                ),
                "128",
            ),
            (
                _format_extraction_question(
                    "What is the sum of 128 and 764?",
                    "fn_sample_add_values",
                    "Add two numeric values together and return their sum.",
                    "value_two",
                    "number",
                    2,
                    2,
                ),
                "764",
            ),

            (
                _format_extraction_question(
                    "What is the square root of 81?",
                    "fn_sample_square_root",
                    "Compute the square root of a number.",
                    "value",
                    "number",
                    1,
                    1,
                ),
                "81",
            ),
        ],
        rule=(
            "Reply with only the raw numeric value exactly as it appears in the request "
            "(digits, at most one decimal point, optional leading '-'). Do not compute, "
            "round, or combine it with any other value. The words describing which "
            "argument this is (e.g. 'first of two') are not numbers and are never part "
            "of the answer — only digits appearing after 'User request:' can be the answer."
        ),
        grammar_factory=NumberGrammar,
    ),
    "integer": _ParamTypeConfig(
        few_shot=[
            (
                _format_extraction_question(
                    "Repeat 'ping' 5 times",
                    "fn_sample_repeat_op",
                    "Repeat a string a given number of times.",
                    "repeat_count",
                    "integer",
                    2,
                    2,
                ),
                "5",
            ),
        ],
        rule=(
            "Reply with only a whole number: digits only, optional leading '-'. "
            "Never include a decimal point. The words describing which argument this is "
            "(e.g. 'first of two') are not numbers and are never part of the answer — only "
            "digits appearing after 'User request:' can be the answer."
        ),
        grammar_factory=IntegerGrammar,
    ),
    "boolean": _ParamTypeConfig(
        few_shot=[
            (
                _format_extraction_question(
                    "Turn on notifications for user dave",
                    "fn_sample_toggle_setting",
                    "Enable or disable a setting for a user.",
                    "should_enable",
                    "boolean",
                    2,
                    2,
                ),
                "true",
            ),
            (
                _format_extraction_question(
                    "Turn off dark mode for user dave",
                    "fn_sample_toggle_setting",
                    "Enable or disable a setting for a user.",
                    "should_enable",
                    "boolean",
                    2,
                    2,
                ),
                "false",
            ),
        ],
        rule=(
            "Reply with exactly 'true' or 'false' (lowercase), matching what the request "
            "implies for this flag. Never reply with anything else."
        ),
        grammar_factory=BooleanGrammar,
    ),
    "string": _ParamTypeConfig(
        few_shot=[

            (
                _format_extraction_question(
                    "Reverse the string 'orbit'",
                    "fn_sample_reverse_text",
                    "Reverse a string and return the reversed result.",
                    "text",
                    "string",
                    1,
                    1,
                ),
                "orbit",
            ),
            (
                _format_extraction_question(
                    "Greet dave",
                    "fn_sample_greet_person",
                    "Greet a user by name.",
                    "person_name",
                    "string",
                    1,
                    1,
                ),
                "dave",
            ),

            (
                _format_extraction_question(
                    "Substitute the word 'quick' with 'slow' in 'The quick brown fox jumps over the lazy dog'",
                    "fn_sample_text_transform",
                    "Find a pattern inside a text and replace it with another string.",
                    "input_text",
                    "string",
                    1,
                    3,
                ),
                "The quick brown fox jumps over the lazy dog",
            ),
            (
                _format_extraction_question(
                    "Substitute the word 'quick' with 'slow' in 'The quick brown fox jumps over the lazy dog'",
                    "fn_sample_text_transform",
                    "Find a pattern inside a text and replace it with another string.",
                    "input_text",
                    "string",
                    3,
                    3,
                ),
                "slow",
            ),
            (
                _format_extraction_question(
                    "Substitute the word 'bat' with 'ball' in 'The bat flew past the batter and another bat'",
                    "fn_sample_text_transform",
                    "Find a pattern inside a text and replace it with another string.",
                    "input_text",
                    "string",
                    1,
                    3,
                ),
                "The bat flew past the batter and another bat",
            ),
        ],
        rule=(
            "Return the raw text value exactly as written: no quotes, relabeling, or changes to "
            "case/special characters. Strip only surrounding single or double quotes. The target "
            "text is usually the longest quoted span and may appear anywhere in the request. Ignore "
            "shorter quoted spans (e.g., a target word like 'cat'). Extract the full longer span "
            "until its own closing quote."
        ),
        grammar_factory=StringGrammar,
    ),
}


def _build_parameter_prompt(
    prompt: str,
    function: FunctionDefinition,
    param_name: str,
    param_type: str,
    param_index: int,
    param_count: int,
    known_parameters: Optional[Dict[str, Any]] = None,
) -> str:
    if param_type == "string" and _is_regex_parameter(param_name):
        few_shot = _REGEX_FEW_SHOT
        rule = _REGEX_RULE
    elif param_type == "string" and _is_replacement_parameter(param_name):
        few_shot = _REPLACEMENT_FEW_SHOT
        rule = _REPLACEMENT_RULE
    else:
        config = _PARAM_TYPE_CONFIGS.get(param_type)
        if config is None:
            raise FunctionCallingError(f"No extraction strategy configured for parameter type {param_type!r}.")
        few_shot = config.few_shot
        rule = config.rule

    system = (
        "You are a precise information-extraction assistant. Given a user request and the "
        "description of one specific function argument, reply with ONLY the raw value for "
        "that argument: no quotes, no labels, no explanation, no surrounding punctuation.\n"
        f"Rules for this argument type ({param_type}): {rule}"
    )
    turns = []
    for question, answer in few_shot:
        turns.append(("user", question))
        turns.append(("assistant", answer))

    final_user = _format_extraction_question(
        prompt,
        function.name,
        function.description,
        param_name,
        param_type,
        param_index,
        param_count,
        known_parameters=known_parameters if param_type == "string" else None,
    )
    turns.append(("user", final_user))
    return _wrap_chat(system, turns)


def _grammar_for_type(param_type: str) -> Grammar:
    config = _PARAM_TYPE_CONFIGS.get(param_type)
    if config is None:
        raise FunctionCallingError(f"No extraction strategy configured for parameter type {param_type!r}.")
    return config.grammar_factory()

def _coerce_value(param_type: str, raw_text: str) -> Any:
    raw_text = raw_text.strip()
    if param_type == "number":
        return float(raw_text)
    if param_type == "integer":
        return int(float(raw_text))
    if param_type == "boolean":
        return raw_text.strip().lower() == "true"
    return raw_text


class FunctionCaller:
    """Resolves natural language prompts into structured function calls."""

    def __init__(self, model: "Small_LLM_Model") -> None:
        self._model = model
        self._vocab = TokenVocabulary(model.get_path_to_vocab_file())

    def select_function(self, prompt: str, functions: List[FunctionDefinition]) -> FunctionDefinition:
        """Ask the LLM to pick the best matching function, constrained to valid names."""
        if not functions:
            raise FunctionCallingError("No function definitions are available.")

        selection_prompt = _build_function_selection_prompt(prompt, functions)
        input_ids = self._model.encode(selection_prompt)[0].tolist()
        grammar = EnumGrammar([fn.name for fn in functions])
        chosen_name = generate_constrained(self._model, self._vocab, input_ids, grammar)

        for fn in functions:
            if fn.name == chosen_name:
                return fn
        raise FunctionCallingError(f"LLM produced an unknown function name: {chosen_name!r}")

    def extract_parameters(self, prompt: str, function: FunctionDefinition) -> Dict[str, Any]:
        """Extract every required argument value for *function* via constrained decoding."""
        parameters: Dict[str, Any] = {}
        param_items = list(function.parameters.items())
        param_count = len(param_items)
        for param_index, (param_name, spec) in enumerate(param_items, start=1):
            param_prompt = _build_parameter_prompt(
                prompt, function, param_name, spec.type, param_index, param_count,
                known_parameters=parameters,
            )
            input_ids = self._model.encode(param_prompt)[0].tolist()
            grammar = _grammar_for_type(spec.type)
            raw_value = generate_constrained(self._model, self._vocab, input_ids, grammar)
            if raw_value == "":
                raise FunctionCallingError(
                    f"Could not extract a value for parameter '{param_name}' "
                    f"of function '{function.name}'."
                )
            try:
                parameters[param_name] = _coerce_value(spec.type, raw_value)
            except ValueError as exc:
                raise FunctionCallingError(
                    f"Extracted value {raw_value!r} for '{param_name}' is not a valid "
                    f"{spec.type}."
                ) from exc
        return parameters

    def resolve(self, prompt: str, functions: List[FunctionDefinition]) -> FunctionCallResult:
        """Resolve a single natural language prompt into a full FunctionCallResult."""
        function = self.select_function(prompt, functions)
        parameters = self.extract_parameters(prompt, function)
        return FunctionCallResult(prompt=prompt, name=function.name, parameters=parameters)