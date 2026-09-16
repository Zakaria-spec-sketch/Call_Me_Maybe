from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Set, TYPE_CHECKING, Tuple

from .vocab import TokenVocabulary

if TYPE_CHECKING:
    from llm_sdk import Small_LLM_Model

NEG_INF = float("-inf")
_DIGITS = set("0123456789")


class Grammar(ABC):
    """Base class describing which text prefixes are acceptable during generation."""

    stop_on_complete: bool = True
    max_new_tokens: int = 16

    @abstractmethod
    def is_valid_prefix(self, text: str) -> bool:
        """Whether *text* could still be extended into a valid final value."""

    @abstractmethod
    def is_complete(self, text: str) -> bool:
        """Whether *text* is already a valid, final value."""

    def charset(self) -> Optional[Set[str]]:
        """Optional restriction on characters that may ever appear.

        Returning a concrete set lets the decoder shrink the candidate token
        pool up front (instead of scanning the whole vocabulary at every
        generation step), which is the main lever available to keep
        generation fast on CPU. ``None`` means "no restriction".
        """
        return None


class EnumGrammar(Grammar):
    """Accepts only text that is a prefix of (and eventually equal to) one candidate."""

    def __init__(self, candidates: List[str]) -> None:
        if not candidates:
            raise ValueError("EnumGrammar requires at least one candidate.")
        self._candidates = candidates
        self.max_new_tokens = max(4, max(len(c) for c in candidates))
        self._charset = set("".join(candidates))

    def charset(self) -> Optional[Set[str]]:
        return self._charset

    def is_valid_prefix(self, text: str) -> bool:
        return any(candidate.startswith(text) for candidate in self._candidates)

    def is_complete(self, text: str) -> bool:
        return text in self._candidates


class NumberGrammar(Grammar):
    """Accepts a JSON-compatible number: an optional '-', digits, optional fraction."""

    max_new_tokens = 20

    stop_on_complete = False

    _TRANSITIONS = {
        "start": {"-": "sign", **{d: "int" for d in _DIGITS}},
        "sign": {d: "int" for d in _DIGITS},
        "int": {**{d: "int" for d in _DIGITS}, ".": "dot"},
        "dot": {d: "frac" for d in _DIGITS},
        "frac": {d: "frac" for d in _DIGITS},
    }
    _ACCEPTING_STATES = {"int", "frac"}
    _CHARSET = _DIGITS | {"-", "."}

    def charset(self) -> Optional[Set[str]]:
        return self._CHARSET

    def _run(self, text: str) -> Optional[str]:
        state = "start"
        for ch in text:
            transitions = self._TRANSITIONS.get(state, {})
            next_state = transitions.get(ch)
            if next_state is None:
                return None
            state = next_state
        return state

    def is_valid_prefix(self, text: str) -> bool:
        if text == "":
            return True
        return self._run(text) is not None

    def is_complete(self, text: str) -> bool:
        state = self._run(text)
        return state in self._ACCEPTING_STATES


class StringGrammar(Grammar):
    """Accepts arbitrary text that stays JSON-string-safe (no quotes/backslashes/control chars)."""

    stop_on_complete = False

    _CHARSET = {chr(c) for c in range(32, 127) if chr(c) not in ('"', "\\")}

    def __init__(self, max_new_tokens: int = 24) -> None:
        self.max_new_tokens = max_new_tokens

    def charset(self) -> Optional[Set[str]]:
        return self._CHARSET

    def is_valid_prefix(self, text: str) -> bool:
        return all(ch not in ('"', "\\") and ch >= " " for ch in text)

    def is_complete(self, text: str) -> bool:
        return True


class RegexGrammar(StringGrammar):
    """Like StringGrammar, but also allows a literal backslash.

    Plain string values never need a raw backslash (disallowing it keeps
    ordinary text trivially JSON-safe with zero extra thought), but a
    *regex* value routinely does - \\d, \\s, \\w, \\. and friends are
    standard shorthand and there is no way to express them without a
    backslash. The final result is still serialized through json.dump
    elsewhere, which escapes backslashes correctly regardless, so allowing
    them here does not reintroduce any JSON-safety issue.
    """

    _CHARSET = {chr(c) for c in range(0x20, 0x7F) if chr(c) != '"'}

    def is_valid_prefix(self, text: str) -> bool:
        return all(ch != '"' and ch >= " " for ch in text)


class BooleanGrammar(EnumGrammar):
    """Accepts either 'true' or 'false' (JSON literals, lowercase)."""

    def __init__(self) -> None:
        super().__init__(["true", "false"])


def generate_constrained(
    model: "Small_LLM_Model",
    vocab: TokenVocabulary,
    prompt_ids: List[int],
    grammar: Grammar,
) -> str:
    """Generate text token-by-token, masking out any token that would break *grammar*.

    At each step, the raw logits produced by the model are inspected: every
    token whose decoded text would make the accumulated string leave the
    grammar's valid-prefix language has its logit set to negative infinity, so
    it can never be selected. Generation stops once the grammar reaches a
    complete state (for grammars that require it), once no candidate token
    remains valid, or once the per-grammar token budget is exhausted.
    """
    accepted_text = ""
    working_ids = list(prompt_ids)

    allowed_chars = grammar.charset()
    candidate_pool: List[Tuple[int, str, str]] = [
        (token_id, piece, piece)
        for token_id, piece in vocab.items()
        if piece and (allowed_chars is None or set(piece) <= allowed_chars)
    ]
    leading_space_pool: List[Tuple[int, str, str]] = []
    if allowed_chars is not None:
        leading_space_pool = [
            (token_id, piece, piece[1:])
            for token_id, piece in vocab.items()
            if len(piece) > 1 and piece[0] == " " and set(piece[1:]) <= allowed_chars
        ]

    for _ in range(grammar.max_new_tokens):
        logits = model.get_logits_from_input_ids(working_ids)
        

        if not grammar.stop_on_complete and accepted_text:
            best_stop_logit = NEG_INF
            best_continue_logit = NEG_INF
            for token_id, logit in enumerate(logits):
                piece = vocab.decode_token(token_id)
                looks_finished = (
                    not piece
                    or "\n" in piece
                    or (allowed_chars is not None and not set(piece) <= allowed_chars)
                )
                if looks_finished:
                    if logit > best_stop_logit:
                        best_stop_logit = logit
                else:
                    if logit > best_continue_logit:
                        best_continue_logit = logit
            if best_stop_logit > best_continue_logit:
                break

        pool = candidate_pool if accepted_text else candidate_pool + leading_space_pool

        best_token_id: Optional[int] = None
        best_content = ""
        best_logit = NEG_INF

        for token_id, piece, content in pool:
            candidate = accepted_text + content
            if not grammar.is_valid_prefix(candidate):
                continue
            logit = logits[token_id] if token_id < len(logits) else NEG_INF
            if logit > best_logit:
                best_logit = logit
                best_token_id = token_id
                best_content = content

        if best_token_id is None:
            break

        accepted_text += best_content
        working_ids.append(best_token_id)

        if grammar.stop_on_complete and grammar.is_complete(accepted_text):
            break

    return accepted_text


class IntegerGrammar(Grammar):
    """Accepts a JSON-compatible integer: an optional '-' followed by digits only."""

    max_new_tokens = 12

    stop_on_complete = False

    _TRANSITIONS = {
        "start": {"-": "sign", **{d: "int" for d in _DIGITS}},
        "sign": {d: "int" for d in _DIGITS},
        "int": {d: "int" for d in _DIGITS},
    }
    _ACCEPTING_STATES = {"int"}
    _CHARSET = _DIGITS | {"-"}

    def charset(self) -> Optional[Set[str]]:
        return self._CHARSET

    def _run(self, text: str) -> Optional[str]:
        state = "start"
        for ch in text:
            transitions = self._TRANSITIONS.get(state, {})
            next_state = transitions.get(ch)
            if next_state is None:
                return None
            state = next_state
        return state

    def is_valid_prefix(self, text: str) -> bool:
        if text == "":
            return True
        return self._run(text) is not None

    def is_complete(self, text: str) -> bool:
        return self._run(text) in self._ACCEPTING_STATES