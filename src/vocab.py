# ABOUTME: Loads the tokenizer vocabulary and decodes token ids to their raw text pieces.
# ABOUTME: Implements the standard GPT-2 / BPE byte-to-unicode reverse mapping.

from __future__ import annotations

import json
from functools import lru_cache
from typing import Dict, ItemsView, List


@lru_cache(maxsize=1)
def _byte_to_unicode() -> Dict[int, str]:
    """Return the canonical GPT-2 byte-level BPE byte -> unicode-char mapping.

    This is the well known reversible mapping used by byte-level BPE tokenizers
    (GPT-2, GPT-Neo, Qwen, ...) to represent arbitrary bytes as printable
    unicode characters inside the vocabulary file.
    """
    bs: List[int] = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs: List[int] = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


@lru_cache(maxsize=1)
def _unicode_to_byte() -> Dict[str, int]:
    return {v: k for k, v in _byte_to_unicode().items()}


class TokenVocabulary:
    """Loads a tokenizer vocab.json file and exposes id -> decoded-text lookups.

    The vocabulary file maps token strings (encoded with the byte-level BPE
    alphabet) to integer ids. We build the reverse mapping and pre-decode every
    token into its real UTF-8 text so that constrained decoding can reason about
    the actual characters a token would add to the generated text.
    """

    def __init__(self, vocab_file_path: str) -> None:
        with open(vocab_file_path, "r", encoding="utf-8") as handle:
            token_to_id: Dict[str, int] = json.load(handle)

        self._id_to_text: Dict[int, str] = {}
        byte_map = _unicode_to_byte()

        for token_str, token_id in token_to_id.items():
            try:
                raw_bytes = bytes(byte_map[ch] for ch in token_str if ch in byte_map)
                decoded = raw_bytes.decode("utf-8", errors="ignore")
            except (KeyError, ValueError):
                decoded = ""
            self._id_to_text[token_id] = decoded

    def decode_token(self, token_id: int) -> str:
        """Return the decoded text piece for a given token id (empty if unknown)."""
        return self._id_to_text.get(token_id, "")

    def all_token_ids(self) -> List[int]:
        return list(self._id_to_text.keys())

    def items(self) -> ItemsView[int, str]:
        """Iterate over (token_id, decoded_text) pairs."""
        return self._id_to_text.items()
