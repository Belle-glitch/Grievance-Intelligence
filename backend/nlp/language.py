"""Identify Hindi, English, Romanized Hindi, and mixed-script complaint text."""

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import log, log1p, sqrt
from types import MappingProxyType
from typing import Literal
from unicodedata import normalize

from .normalize import TAGS, load_lexicon, normalize_unicode

LanguageStyle = Literal["hi", "en", "hinglish", "mixed"]

_MODEL_VERSION = 1
_MAX_FEATURES = 2_048
_LATIN_WORD = re.compile(r"[a-z]+", flags=re.ASCII | re.IGNORECASE)
_REDACTION_TAGS = re.compile(TAGS, re.IGNORECASE)
_ENGLISH_FUNCTION_WORDS = frozenset(
    "a am an and are as at been before by can could did do does for from had has have he "
    "her here him his i if in into is it its my of on only or our she should that the their them "
    "there these they this through to under us was we were what when where which who will "
    "with would you your".split()
)


def _without_tags(text: str) -> str:
    return _REDACTION_TAGS.sub(" ", normalize_unicode(text))


def _latin_words(text: str) -> list[str]:
    # Decompose Latin accents so romanization such as pānī can share its ASCII cues.
    folded = "".join(
        character for character in normalize("NFKD", text) if not 0x300 <= ord(character) <= 0x36F
    )
    return _LATIN_WORD.findall(folded)


def _features(words: Iterable[str]) -> set[str]:
    features = set()
    for word in set(words):
        padded = f"^{word}$"
        for length in (3, 4):
            features.update(
                padded[start : start + length] for start in range(len(padded) - length + 1)
            )
    return features


@dataclass(frozen=True, slots=True)
class LanguageModel:
    """Compact classifier for styles that use the same Latin script."""

    weights: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "weights", MappingProxyType(dict(self.weights)))

    def _score(self, words: list[str]) -> float:
        weights = [self.weights[gram] for gram in sorted(_features(words)) if gram in self.weights]
        return sum(weights) / sqrt(len(weights)) if weights else 0.0

    def to_dict(self) -> dict[str, int | dict[str, float]]:
        """Return a versioned payload containing aggregate n-gram weights."""
        return {"version": _MODEL_VERSION, "weights": dict(self.weights)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "LanguageModel":
        if not isinstance(data, Mapping):
            raise ValueError("Unsupported language model format")
        weights = data.get("weights")
        if data.get("version") != _MODEL_VERSION or not isinstance(weights, dict):
            raise ValueError("Unsupported language model format")
        if len(weights) > _MAX_FEATURES or any(
            not isinstance(gram, str)
            or len(gram) not in (3, 4)
            or not isinstance(weight, (float, int))
            or not -3.5 <= weight <= 3.5
            for gram, weight in weights.items()
        ):
            raise ValueError("Invalid language model weights")
        return cls(weights)


def fit_language_model(examples: Iterable[tuple[str, str]]) -> LanguageModel:
    """Fit deterministic character n-gram log odds on redacted training examples.

    Inputs are (text, language style). Hindi and mixed-script cases are handled
    by script rules, so the fitted classifier learns the English/Hinglish split.
    Each document votes once per gram.
    """
    counts: dict[str, Counter[str]] = {"en": Counter(), "hinglish": Counter()}
    documents = Counter()
    for text, label in examples:
        if label not in counts:
            continue
        words = [word.lower() for word in _latin_words(_without_tags(text))]
        if words:
            counts[label].update(_features(words))
            documents[label] += 1
    if not documents["en"] or not documents["hinglish"]:
        raise ValueError("Language training requires both English and Hinglish examples")

    minimum_support = 2 if documents.total() >= 10 else 1
    candidates = []
    for gram in counts["en"].keys() | counts["hinglish"].keys():
        en, hinglish = counts["en"][gram], counts["hinglish"][gram]
        support = en + hinglish
        if support < minimum_support:
            continue
        p_en = (en + 1) / (documents["en"] + 2)
        p_hinglish = (hinglish + 1) / (documents["hinglish"] + 2)
        weight = max(-3.5, min(3.5, log(p_hinglish / p_en)))
        candidates.append((-abs(weight) * log1p(support), gram, round(weight, 6)))
    ranked = sorted(candidates)[:_MAX_FEATURES]
    return LanguageModel({gram: weight for _, gram, weight in ranked})


def detect_language(text: str, model: LanguageModel | None = None) -> LanguageStyle:
    """Detect supported script styles, using fitted n-gram weights when available."""
    text = _without_tags(text)
    latin_words = _latin_words(text)
    deva_letters = sum(
        0x0900 <= ord(character) <= 0x097F and character.isalpha() for character in text
    )
    if deva_letters:
        # Short capitalized unit names and abbreviations occur in otherwise Hindi text.
        substantive = [
            word for word in latin_words if len(word) >= 2 and (len(word) > 3 or not word.isupper())
        ]
        if len(substantive) >= 2:
            latin_letters = sum(map(len, substantive))
            if deva_letters >= 3 and latin_letters / (latin_letters + deva_letters) >= 0.18:
                return "mixed"
        return "hi"

    words = [word.lower() for word in latin_words]
    if not words:
        return "mixed"
    markers = load_lexicon().romanized_markers
    unique = set(words)
    phrases = {" ".join(words[index : index + 2]) for index in range(len(words) - 1)}
    hindi_score = sum(markers.get(term, 0.0) for term in sorted(unique | phrases))
    english_score = 0.38 * len(unique & _ENGLISH_FUNCTION_WORDS)
    ngram_score = model._score(words) if model is not None else 0.0
    if hindi_score + ngram_score * 0.68 - english_score >= 1.35:
        return "hinglish"
    return "en"
