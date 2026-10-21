from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Set, Tuple, TYPE_CHECKING

import numpy as np

from .vocab import TokenVocabulary

if TYPE_CHECKING:
    from llm_sdk.llm_sdk import Small_LLM_Model

NEG_INF = float("-inf")
_DIGITS = set("0123456789")


class Grammar(ABC):
    """Base class describing which text prefixes are acceptable during generation."""

    stop_on_complete: bool = True
    max_new_tokens: int = 16


    charset_is_sufficient: bool = False
    opens_with_quote: bool = False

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
    charset_is_sufficient = True
    opens_with_quote = True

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

    charset_is_sufficient = True
    _CHARSET = {chr(c) for c in range(0x20, 0x7F) if chr(c) != '"'}

    def is_valid_prefix(self, text: str) -> bool:
        return all(ch != '"' and ch >= " " for ch in text)


class BooleanGrammar(EnumGrammar):
    """Accepts either 'true' or 'false' (JSON literals, lowercase)."""

    def __init__(self) -> None:
        super().__init__(["true", "false"])

_PoolCacheKey = Tuple[int, Optional[frozenset]]
_PoolEntry = Tuple[np.ndarray, List[str], np.ndarray, List[str]]

_pool_cache: Dict[_PoolCacheKey, _PoolEntry] = {}
_finished_mask_cache: Dict[Tuple[_PoolCacheKey, int], np.ndarray] = {}


def _pool_key(vocab: TokenVocabulary, allowed_chars: Optional[Set[str]]) -> _PoolCacheKey:
    return (id(vocab), None if allowed_chars is None else frozenset(allowed_chars))


def _get_pools(vocab: TokenVocabulary, allowed_chars: Optional[Set[str]]) -> _PoolEntry:
    key = _pool_key(vocab, allowed_chars)
    cached = _pool_cache.get(key)
    if cached is not None:
        return cached

    pool_ids: List[int] = []
    pool_contents: List[str] = []
    space_pool_ids: List[int] = []
    space_pool_contents: List[str] = []
    for token_id, piece in vocab.items():
        if not piece:
            continue
        if allowed_chars is None or set(piece) <= allowed_chars:
            pool_ids.append(token_id)
            pool_contents.append(piece)
        elif len(piece) > 1 and piece[0] == " " and set(piece[1:]) <= allowed_chars:
            space_pool_ids.append(token_id)
            space_pool_contents.append(piece[1:])

    entry = (
        np.array(pool_ids, dtype=np.int64),
        pool_contents,
        np.array(space_pool_ids, dtype=np.int64),
        space_pool_contents,
    )
    _pool_cache[key] = entry
    return entry


def _get_finished_mask(
    vocab: TokenVocabulary, allowed_chars: Optional[Set[str]], vocab_size: int
) -> np.ndarray:
    key = (_pool_key(vocab, allowed_chars), vocab_size)
    cached = _finished_mask_cache.get(key)
    if cached is not None:
        return cached

    mask = np.ones(vocab_size, dtype=bool)
    for token_id, piece in vocab.items():
        if token_id >= vocab_size:
            continue
        looks_finished = (
            not piece
            or "\n" in piece
            or (allowed_chars is not None and not set(piece) <= allowed_chars)
        )
        mask[token_id] = looks_finished
    _finished_mask_cache[key] = mask
    return mask


def _valid_head(piece: str, allowed_chars: Optional[Set[str]]) -> str:
    """Longest leading part of *piece* made only of allowed characters.

    Used when the best next token is a "stop" token that bundles real
    content with the closing quote (e.g. '+"'): the content before the
    quote must be kept, only the quote itself ends the value.
    """
    head = []
    for ch in piece:
        if ch == "\n" or (allowed_chars is not None and ch not in allowed_chars):
            break
        head.append(ch)
    return "".join(head)

def generate_constrained(
    model: "Small_LLM_Model",
    vocab: TokenVocabulary,
    prompt_ids: List[int],
    grammar: Grammar,
) -> str:
    """Generate text token-by-token, masking out any token that would break *grammar*.

    At each step, the raw logits produced by the model are inspected: every
    token whose decoded text would make the accumulated string leave the
    grammar's valid-prefix language is excluded, so it can never be selected.
    Generation stops once the grammar reaches a complete state (for grammars
    that require it), once no candidate token remains valid, or once the
    per-grammar token budget is exhausted.
    """
    accepted_text = ""
    working_ids = list(prompt_ids)

    allowed_chars = grammar.charset()
    pool_ids_arr, pool_contents, space_pool_ids_arr, space_pool_contents = _get_pools(
        vocab, allowed_chars
    )

    finished_mask: Optional[np.ndarray] = None

    for _ in range(grammar.max_new_tokens):
        logits = np.asarray(model.get_logits_from_input_ids(working_ids), dtype=np.float32)

        if not grammar.stop_on_complete and accepted_text:
            if finished_mask is None:
                finished_mask = _get_finished_mask(vocab, allowed_chars, logits.shape[0])
            stop_logits = logits[finished_mask]
            continue_logits = logits[~finished_mask]
            best_stop_logit = float(stop_logits.max()) if stop_logits.size else NEG_INF
            best_continue_logit = float(continue_logits.max()) if continue_logits.size else NEG_INF
            if best_stop_logit > best_continue_logit:
                stop_ids = np.flatnonzero(finished_mask)
                best_stop_id = int(stop_ids[int(np.argmax(logits[stop_ids]))])
                head = _valid_head(vocab.decode_token(best_stop_id), allowed_chars)
                if head and grammar.is_valid_prefix(accepted_text + head):
                    accepted_text += head
                break

        use_leading_space = not accepted_text and space_pool_ids_arr.size

        if grammar.charset_is_sufficient:
            if use_leading_space:
                ids_arr = np.concatenate([pool_ids_arr, space_pool_ids_arr])
                contents = pool_contents + space_pool_contents
            else:
                ids_arr, contents = pool_ids_arr, pool_contents

            if ids_arr.size == 0:
                break

            sub_logits = logits[ids_arr]
            best_pos = int(np.argmax(sub_logits))
            best_token_id = int(ids_arr[best_pos])
            best_content = contents[best_pos]
        else:
            pool = list(zip(pool_ids_arr.tolist(), pool_contents))
            if use_leading_space:
                pool += list(zip(space_pool_ids_arr.tolist(), space_pool_contents))

            best_token_id_opt: Optional[int] = None
            best_content = ""
            best_logit = NEG_INF
            for token_id, content in pool:
                candidate = accepted_text + content
                if not grammar.is_valid_prefix(candidate):
                    continue
                logit = float(logits[token_id]) if token_id < logits.shape[0] else NEG_INF
                if logit > best_logit:
                    best_logit = logit
                    best_token_id_opt = token_id
                    best_content = content

            if best_token_id_opt is None:
                break
            best_token_id = best_token_id_opt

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

