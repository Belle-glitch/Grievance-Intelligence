"""Discover and name themes in recent unexplained complaints."""

import re
import sqlite3
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from backend.nlp.normalize import WORDS, load_lexicon, normalize_unicode

_NEGATION = frozenset({"no", "not", "nahi", "nahin", "nhi", "नहीं", "नहि"})
_STOP_WORDS = (
    ENGLISH_STOP_WORDS
    | frozenset(
        "aur bhi gaya gayi hai hain hum ka kaha ke ki ko mein me mera par raha rahi se tha thi to ye yeh "
        "और इस एक का कि की के को गया गई थी था पर भी में मैंने यह रहा रही रहे से है हैं".split()
    )
) - _NEGATION
_THEME_ID = re.compile(r"THM-[0-9a-f]{16}")


@dataclass(frozen=True, slots=True)
class EmergingTheme:
    id: str
    service: str
    label: str
    keywords: tuple[str, ...]
    member_ids: tuple[str, ...]
    complaint_count: int
    first_week: int
    last_week: int
    service_window_count: int
    service_sample_count: int
    officer_name: str | None = None


def _tokens(text: str, *, stop_words: Collection[str]) -> list[str]:
    words = (
        word.casefold()
        for word in WORDS.findall(normalize_unicode(text))
        if not word.startswith("[")
    )
    return [word for word in words if word not in stop_words and any(c.isalpha() for c in word)]


def _keywords(
    service: str, texts: list[str], members: Mapping[int, list[int]]
) -> dict[int, tuple[str, ...]]:
    aliases = load_lexicon().concepts.get(service, ())
    stop_words = _STOP_WORDS | {service, *(alias[0] for alias in aliases if len(alias) == 1)}
    tokenize = partial(_tokens, stop_words=stop_words)
    if not any(tokenize(text) for text in texts):
        return {}
    vectorizer = CountVectorizer(
        tokenizer=tokenize, token_pattern=None, lowercase=False, ngram_range=(1, 2)
    )
    per_complaint = vectorizer.fit_transform(texts)
    terms = vectorizer.get_feature_names_out()
    counts = {
        label: np.asarray(per_complaint[indices].sum(axis=0)).ravel()
        for label, indices in members.items()
    }
    # Treat each density cluster as one class. Include noise as background vocabulary.
    totals = np.sum(list(counts.values()), axis=0)
    average_class_words = totals.sum() / len(counts)
    inverse_frequency = np.log1p(average_class_words / totals)
    keywords = {}
    for label, frequencies in counts.items():
        if label < 0 or not frequencies.any():
            continue
        scores = frequencies / frequencies.sum() * inverse_frequency
        ranked = sorted(
            (index for index in np.flatnonzero(frequencies) if terms[index] not in _NEGATION),
            key=lambda index: (-scores[index], terms[index]),
        )
        if ranked:
            keywords[label] = tuple(str(terms[index]) for index in ranked[:5])
    return keywords


def discover_themes(
    rows: Sequence[Mapping],
    embeddings: np.ndarray | None,
    *,
    explained_ids: Collection[str] = (),
    as_of_week: int | None = None,
    lookback_weeks: int = 8,
    min_cluster_size: int = 8,
    max_rows_per_service: int = 1200,
    names: Mapping[str, str] | None = None,
) -> tuple[EmergingTheme, ...]:
    """Run service-local HDBSCAN on aligned vectors in a recent observation window.

    Large cohorts use a deterministic sample spread across the window. Cluster counts
    refer to sampled complaints and the ID is reproducible for identical membership.
    """
    if lookback_weeks < 1 or min_cluster_size < 2 or max_rows_per_service < min_cluster_size:
        raise ValueError("Theme discovery needs a positive window and a valid cluster size.")
    if embeddings is None:
        return ()
    if embeddings.ndim != 2 or len(embeddings) != len(rows) or not embeddings.shape[1]:
        raise ValueError("Theme embeddings must be aligned with complaint rows.")
    if not rows:
        return ()

    last = as_of_week if as_of_week is not None else max(row["week"] for row in rows)
    first = max(1, last - lookback_weeks + 1)
    explained = set(explained_ids)
    cohorts: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        if first <= row["week"] <= last and row["id"] not in explained:
            cohorts[row["service"]].append(index)

    themes = []
    names = names or {}
    for service, positions in sorted(cohorts.items()):
        population = len(positions)
        positions.sort(key=lambda index: (rows[index]["week"], rows[index]["id"]))
        if population > max_rows_per_service:
            positions = [
                positions[i * population // max_rows_per_service]
                for i in range(max_rows_per_service)
            ]
        vectors = np.asarray(embeddings[positions], dtype=np.float32)
        if not np.isfinite(vectors).all():
            raise ValueError("Theme embeddings must be finite.")
        lengths = np.linalg.norm(vectors, axis=1)
        present = lengths > 0
        positions = [
            index for index, has_vector in zip(positions, present, strict=True) if has_vector
        ]
        if len(positions) < 2 * min_cluster_size:
            continue
        unit_vectors = vectors[present] / lengths[present, None]
        labels = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=max(2, min_cluster_size // 2),
            n_jobs=1,
            copy=False,
        ).fit_predict(unit_vectors)
        members: dict[int, list[int]] = defaultdict(list)
        for index, label in enumerate(labels.tolist()):
            members[label].append(index)
        if all(label < 0 for label in members):
            continue
        cluster_words = _keywords(
            service, [rows[index]["text_redacted"] for index in positions], members
        )
        for label, keywords in cluster_words.items():
            cluster = [rows[positions[index]] for index in members[label]]
            ids = tuple(sorted(row["id"] for row in cluster))
            signature = sha256("\n".join((service, *ids)).encode("utf-8")).hexdigest()[:16]
            theme_id = f"THM-{signature}"
            themes.append(
                EmergingTheme(
                    id=theme_id,
                    service=service,
                    label=" · ".join(keywords[:3]),
                    keywords=keywords,
                    member_ids=ids,
                    complaint_count=len(ids),
                    first_week=min(row["week"] for row in cluster),
                    last_week=max(row["week"] for row in cluster),
                    service_window_count=population,
                    service_sample_count=len(positions),
                    officer_name=names.get(theme_id),
                )
            )
    return tuple(
        sorted(themes, key=lambda theme: (-theme.complaint_count, theme.service, theme.id))
    )


def load_theme_names(path: Path) -> dict[str, str]:
    """Read officer names if the independent local store has been initialized."""
    if not path.is_file():
        return {}
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as store:
        table = store.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'theme_names'"
        ).fetchone()
        return dict(store.execute("SELECT id, name FROM theme_names")) if table else {}


def set_theme_name(path: Path, theme_id: str, name: str) -> None:
    """Transactionally assign a name while preserving names for other themes."""
    name = " ".join(name.split())
    if not _THEME_ID.fullmatch(theme_id) or not name:
        raise ValueError("Provide a discovered theme ID and a name.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as store, store:
        store.execute(
            "CREATE TABLE IF NOT EXISTS theme_names (id TEXT PRIMARY KEY, name TEXT NOT NULL)"
        )
        store.execute(
            "INSERT INTO theme_names (id, name) VALUES (?, ?) "
            "ON CONFLICT (id) DO UPDATE SET name = excluded.name",
            (theme_id, name),
        )
