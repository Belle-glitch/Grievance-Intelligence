"""Exact issue-phrase matches for complaints with little context."""

from functools import cache
from pathlib import Path

import yaml

from .normalize import WORDS, normalize_text

_PHRASES_PATH = Path(__file__).with_name("short_issues.yaml")
_MAX_WORDS = 4


def short_words(text: str) -> tuple[str, ...] | None:
    """Tokenize punctuation-insensitively, excluding typed redaction placeholders."""
    words = tuple(
        word.casefold() for word in WORDS.findall(normalize_text(text)) if not word.startswith("[")
    )
    return words if len(words) <= _MAX_WORDS else None


@cache
def _phrase_index() -> dict[tuple[str, ...], str]:
    with _PHRASES_PATH.open(encoding="utf-8") as source:
        phrases = yaml.safe_load(source)
    index = {}
    for issue, variants in phrases.items():
        for phrase in variants:
            words = short_words(phrase)
            if not words:
                raise ValueError(f"Issue phrase must contain one to four words: {phrase!r}")
            previous = index.setdefault(words, issue)
            if previous != issue:
                raise ValueError(f"Issue phrase {phrase!r} matches both {previous} and {issue}")
    return index


def match_short_phrase(words: tuple[str, ...]) -> str | None:
    """Match the whole phrase so that unrelated or conflicting words prompt review."""
    return _phrase_index().get(words)
