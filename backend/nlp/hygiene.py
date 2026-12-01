"""Prepare complaint text through a single redaction-first boundary."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from .language import LanguageModel, LanguageStyle, detect_language
from .normalize import normalize_text, phonetic_key
from .redact import RedactionSpan, redact_text

ROOT = Path(__file__).resolve().parents[2]
LANGUAGE_MODEL_FILENAME = "language_model.json"


@dataclass(frozen=True, slots=True)
class PreparedText:
    normalized_text: str
    phonetic_key: str
    language_style: LanguageStyle
    redacted_text: str
    redaction_spans: tuple[RedactionSpan, ...]


def prepare_text(text: str, model: LanguageModel | None = None) -> PreparedText:
    """Compute public-facing text fields only after removing recognized identifiers."""
    redacted = redact_text(text)
    normalized = normalize_text(redacted.text)
    return PreparedText(
        normalized_text=normalized,
        phonetic_key=phonetic_key(normalized),
        language_style=detect_language(normalized, model),
        redacted_text=redacted.text,
        redaction_spans=redacted.spans,
    )


def phase2_artifacts() -> Path:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    return ROOT / config["paths"]["processed"] / "phase2"
