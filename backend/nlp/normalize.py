"""Unicode normalization, domain aliases, and approximate Hindi phonetic keys."""

import re
import unicodedata
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType

import yaml

LEXICON_FILE = Path(__file__).with_name("lexicon.yaml")
TAGS = r"\[(?:ADDRESS_NO|EMAIL|ID_NUMBER|PERSON|PHONE)\]"
DEVANAGARI_WORD = r"[\u0900-\u0963\u0971-\u097f]+"
WORDS = re.compile(rf"{TAGS}|{DEVANAGARI_WORD}|[^\W\d_]+(?:'[^\W\d_]+)*|[0-9]+")
TAG_PARTS = re.compile(f"({TAGS})")
SPACE_BEFORE_PUNCTUATION = re.compile(r" +([,.;:!?।])")
REPEATED_PUNCTUATION = re.compile(r"([.!?,।])\1+")
ELONGATED_LETTERS = re.compile(r"([^\W\d_])\1{2,}")
ELONGATED_VOWEL_MARKS = re.compile(r"([\u093e-\u094c\u094e-\u094f\u0955-\u0957])\1+")
ALL_CAPS = re.compile(r"[^\W\d_]+")
VOWELS_AND_PUNCTUATION = re.compile(r"[aeiou]|[^a-z0-9]")
REPEATED_CONSONANTS = re.compile(r"([a-z])\1+")
NO_WIDTH = "\u00ad\u034f\u061c\u180e\u200b\u200c\u200d\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2060\u2066\u2067\u2068\u2069\ufeff"
UNICODE_TRANSLATION = str.maketrans("०१२३४५६७८९", "0123456789", NO_WIDTH)
PUNCTUATION_TRANSLATION = str.maketrans(
    "‘’‚‛“”„‟‐‑‒–—―−…॥，！？：；",
    "''''" + '""""' + "-------.।,!?:;",
)


def normalize_unicode(text: str) -> str:
    """Fold Devanagari digits, remove invisible format marks, and apply NFC."""
    return unicodedata.normalize("NFC", text.translate(UNICODE_TRANSLATION))


def _de_shout(match: re.Match[str]) -> str:
    word = match.group()
    return word.lower() if len(word) > 1 and word.isupper() else word


def normalize_text(text: str) -> str:
    """Clean up script-preserving text while keeping typed redaction tags intact."""
    parts = TAG_PARTS.split(normalize_unicode(text).translate(PUNCTUATION_TRANSLATION))
    for index in range(0, len(parts), 2):
        segment = ALL_CAPS.sub(_de_shout, parts[index])
        segment = ELONGATED_LETTERS.sub(r"\1", segment)
        parts[index] = ELONGATED_VOWEL_MARKS.sub(r"\1", segment)
    text = REPEATED_PUNCTUATION.sub(r"\1", "".join(parts))
    return SPACE_BEFORE_PUNCTUATION.sub(r"\1", " ".join(text.split()))


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(word if word.startswith("[") else word.casefold() for word in WORDS.findall(text))


@dataclass(frozen=True)
class Lexicon:
    concepts: Mapping[str, tuple[str, ...]]
    romanized_markers: Mapping[str, float]
    _concept_aliases: Mapping[tuple[str, ...], str]
    _phonetic_aliases: Mapping[tuple[str, ...], str]
    _max_concept_words: int
    _max_phonetic_words: int


def _alias_index(groups: Mapping[str, list[str] | tuple[str, ...]]) -> dict[tuple[str, ...], str]:
    index = {}
    for canonical, variants in groups.items():
        for spelling in variants:
            tokens = _tokens(normalize_text(spelling))
            if not tokens:
                raise ValueError(f"Empty lexicon spelling for {canonical}")
            previous = index.setdefault(tokens, canonical)
            if previous != canonical:
                raise ValueError(f"Lexicon spelling {spelling!r} also belongs to {previous}")
    return index


@cache
def load_lexicon() -> Lexicon:
    """Read the local concept and Hinglish cue inventory once per process."""
    with LEXICON_FILE.open(encoding="utf-8") as source:
        entries = yaml.safe_load(source)
    concepts = {name: tuple(variants) for name, variants in entries["concepts"].items()}
    markers = {str(word): float(weight) for word, weight in entries["romanized_markers"].items()}
    concept_aliases = _alias_index(concepts)
    phonetic_aliases = _alias_index(entries["phonetic_equivalences"])
    return Lexicon(
        MappingProxyType(concepts),
        MappingProxyType(markers),
        MappingProxyType(concept_aliases),
        MappingProxyType(phonetic_aliases),
        max(map(len, concept_aliases)),
        max(map(len, phonetic_aliases)),
    )


def _match_aliases(
    words: tuple[str, ...], aliases: Mapping[tuple[str, ...], str], longest: int
) -> Iterator[tuple[str, str | None]]:
    start = 0
    while start < len(words):
        for end in range(min(len(words), start + longest), start, -1):
            canonical = aliases.get(words[start:end])
            if canonical is not None:
                yield words[start], canonical
                start = end
                break
        else:
            yield words[start], None
            start += 1


def canonical_concepts(text: str) -> tuple[str, ...]:
    """Return unique concept IDs in occurrence order, using the longest matching aliases."""
    lexicon = load_lexicon()
    matches = _match_aliases(
        _tokens(normalize_text(text)), lexicon._concept_aliases, lexicon._max_concept_words
    )
    return tuple(dict.fromkeys(concept for _, concept in matches if concept is not None))


def _consonants(word: str) -> str:
    if word.startswith("["):
        return word
    if re.match(DEVANAGARI_WORD, word):
        from indic_transliteration import sanscript

        word = sanscript.transliterate(word, sanscript.DEVANAGARI, sanscript.ITRANS)
        word = re.sub(r"M(?=[bp])", "m", word).replace("M", "n")
    letters = unicodedata.normalize("NFD", word.casefold())
    return REPEATED_CONSONANTS.sub(r"\1", VOWELS_AND_PUNCTUATION.sub("", letters))


def phonetic_key(text: str) -> str:
    """Transliterate Devanagari to Latin and keep the resulting consonant skeletons."""
    lexicon = load_lexicon()
    words = _match_aliases(
        _tokens(normalize_text(text)), lexicon._phonetic_aliases, lexicon._max_phonetic_words
    )
    return " ".join(key for word, equivalent in words if (key := _consonants(equivalent or word)))
