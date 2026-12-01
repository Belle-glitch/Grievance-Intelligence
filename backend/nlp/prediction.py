"""Run the selected local taxonomy classifier with the character-only fallback."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from .classifier import Classification, TaxonomyClassifier, load_classifier
from .embeddings import MODEL_SPECS, EmbeddingUnavailable, encode_texts, model_directory
from .hygiene import ROOT, PreparedText
from .normalize import TAG_PARTS

FALLBACK_FILE = "char-ngram.joblib"
SELECTION_FILE = "selection.json"


@lru_cache(maxsize=4)
def _cached_classifier(path: Path, modified: int, size: int) -> TaxonomyClassifier:
    return load_classifier(path)


def _load(path: Path) -> TaxonomyClassifier:
    stat = path.stat()
    return _cached_classifier(path.resolve(), stat.st_mtime_ns, stat.st_size)


def phase3_artifacts() -> Path:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    return ROOT / config["paths"]["processed"] / "phase3"


def hybrid_filename(embedding: str) -> str:
    return f"hybrid-{embedding}-{MODEL_SPECS[embedding].revision[:12]}.joblib"


def predict_taxonomy(
    prepared: PreparedText,
    directory: Path | None = None,
    *,
    cached_query: tuple[str, np.ndarray | None] | None = None,
    cpu_threads: int | None = None,
) -> Classification | None:
    directory = phase3_artifacts() if directory is None else directory
    fallback = directory / FALLBACK_FILE
    if not fallback.is_file() or not any(
        character.isalpha() for character in TAG_PARTS.sub("", prepared.phonetic_key)
    ):
        return None
    selection = directory / SELECTION_FILE
    if selection.is_file():
        embedding = json.loads(selection.read_text(encoding="utf-8")).get("embedding")
        if (
            embedding in MODEL_SPECS
            and (hybrid := directory / hybrid_filename(embedding)).is_file()
        ):
            try:
                vectors = (
                    cached_query[1]
                    if cached_query is not None and cached_query[0] == embedding
                    else encode_texts(
                        embedding,
                        [prepared.normalized_text],
                        model_directory(),
                        cpu_threads=cpu_threads,
                    )
                )
            except EmbeddingUnavailable:
                pass
            else:
                if vectors is not None:
                    return _load(hybrid).predict([prepared.phonetic_key], vectors)[0]
    return _load(fallback).predict([prepared.phonetic_key])[0]
