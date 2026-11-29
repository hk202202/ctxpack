"""Pluggable token counters.

The default counter is a deterministic heuristic (one token per four
characters, rounded up). If ``tiktoken`` is installed it can be selected by
name; it is never imported unless requested.
"""

from __future__ import annotations

from typing import Protocol


class TokenCounter(Protocol):
    """Anything that maps text to a non-negative token count.

    Counts must be monotonic over prefixes and suffixes: a shorter prefix or
    suffix never counts as more tokens than the longer string. ``pack`` relies
    on that when it truncates.
    """

    def count(self, text: str) -> int:
        """Return the token count of ``text``."""


class HeuristicTokenCounter:
    """Approximate tokens as ``ceil(len(text) / 4)``.

    Empty text is 0. This tracks the usual English average for BPE tokenizers
    and stays deterministic so budgets are reproducible without a model file.
    """

    name = "heuristic"

    def count(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError("token counter expected str")
        return (len(text) + 3) // 4

    def __repr__(self) -> str:
        return "HeuristicTokenCounter()"


class TiktokenCounter:
    """Token counter backed by a ``tiktoken`` encoding."""

    def __init__(self, encoding: object) -> None:
        self._encoding = encoding
        name = getattr(encoding, "name", None) or type(encoding).__name__
        self.name = f"tiktoken:{name}"

    def count(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError("token counter expected str")
        if text == "":
            return 0
        encoded = self._encoding.encode(text)  # type: ignore[attr-defined]
        return len(encoded)

    def __repr__(self) -> str:
        return f"TiktokenCounter({self.name!r})"


def get_counter(name: str = "heuristic", encoding: str = "cl100k_base") -> TokenCounter:
    """Build a named counter.

    ``name`` is ``"heuristic"`` or ``"tiktoken"``. ``encoding`` is a tiktoken
    encoding name (``cl100k_base``) or a model name tiktoken knows about.
    """

    if name == "heuristic":
        return HeuristicTokenCounter()
    if name != "tiktoken":
        raise ValueError(
            f"unknown token counter {name!r}; expected 'heuristic' or 'tiktoken'"
        )
    try:
        import tiktoken
    except ImportError as exc:
        raise ImportError(
            "tiktoken is not installed. Install it with: pip install tiktoken "
            "or pip install 'ctxpack[tiktoken]'"
        ) from exc
    try:
        enc = tiktoken.get_encoding(encoding)
    except Exception:
        enc = tiktoken.encoding_for_model(encoding)
    return TiktokenCounter(enc)
