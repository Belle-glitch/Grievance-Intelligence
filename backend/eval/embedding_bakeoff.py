"""Compare multilingual encoders on held-out synthetic complaint evidence."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from backend.nlp.embeddings import (
    MODEL_SPECS,
    EmbeddingUnavailable,
    embedding_vectors,
    encode_texts,
)

Pair = tuple[int, int, int]


def _duplicate_scores(vectors: np.ndarray, pairs: list[Pair]) -> np.ndarray:
    if not pairs:
        return np.empty(0)
    left, right, _ = np.asarray(pairs).T
    return np.einsum("ij,ij->i", vectors[left], vectors[right])


def _threshold(scores: np.ndarray, truth: list[int]) -> float | None:
    if set(truth) != {0, 1}:
        return None
    precision, recall, thresholds = precision_recall_curve(truth, scores)
    total = precision[:-1] + recall[:-1]
    harmonic = np.divide(
        2 * precision[:-1] * recall[:-1], total, out=np.zeros_like(total), where=total > 0
    )
    return float(thresholds[np.argmax(harmonic)])


def _cluster_matches(vectors: np.ndarray, truth: list[str], seed: int) -> np.ndarray | None:
    cause_count = len(set(truth))
    if cause_count < 2 or len(truth) <= cause_count:
        return None
    clusters = KMeans(n_clusters=cause_count, n_init=10, random_state=seed).fit_predict(vectors)
    membership = defaultdict(Counter)
    for cluster, cause in zip(clusters, truth, strict=True):
        membership[cluster][cause] += 1
    majority = {
        cluster: min(counts, key=lambda cause: (-counts[cause], cause))
        for cluster, counts in membership.items()
    }
    return np.array(
        [majority[cluster] == cause for cluster, cause in zip(clusters, truth, strict=True)]
    )


def evaluate_embeddings(
    vectors: np.ndarray,
    labels: Sequence[str],
    splits: Sequence[str],
    language_styles: Sequence[str],
    pairs: Sequence[Pair],
    cause_codes: Sequence[str | None],
    *,
    seed: int,
) -> dict:
    """Fit on training data, tune duplicate threshold on dev, and score test rows.

    A pair must have both endpoints in the same evaluation partition. Grouping
    pairs by the first complaint's style retains cross-language duplicates.
    Cluster purity uses held-out cause rows and the same majority map per style.
    """
    size = len(vectors)
    if any(len(column) != size for column in (labels, splits, language_styles, cause_codes)):
        raise ValueError("Each vector requires a label, split, style and optional cause code.")
    if any(
        not (0 <= left < size and 0 <= right < size and label in (0, 1))
        for left, right, label in pairs
    ):
        raise ValueError("Duplicate pairs must point to valid vector rows and use binary labels.")

    vectors = normalize(vectors, norm="l2", copy=True)
    labels = np.asarray(labels)
    partitions = np.asarray(splits)
    styles = np.asarray(language_styles)
    train = np.flatnonzero(partitions == "train")
    dev = np.flatnonzero(partitions == "dev")
    test = np.flatnonzero(partitions == "test")
    dev_pairs = [pair for pair in pairs if splits[pair[0]] == splits[pair[1]] == "dev"]
    test_pairs = [pair for pair in pairs if splits[pair[0]] == splits[pair[1]] == "test"]
    dev_truth = [pair[2] for pair in dev_pairs]
    dev_similarity = _duplicate_scores(vectors, dev_pairs)
    threshold = _threshold(dev_similarity, dev_truth)
    test_pair_truth = np.array([pair[2] for pair in test_pairs], dtype=np.int8)
    test_pair_styles = np.array([styles[pair[0]] for pair in test_pairs], dtype=str)
    matched_pairs = (
        _duplicate_scores(vectors, test_pairs) >= threshold if threshold is not None else None
    )

    cause_indices = np.array([index for index in test if cause_codes[index]], dtype=int)
    cause_truth = [cause_codes[index] for index in cause_indices]
    dev_causes = np.array([index for index in dev if cause_codes[index]], dtype=int)
    correct = None
    dev_accuracy = None
    with threadpool_limits(limits=4):
        if len(test) and len(set(labels[train])) >= 2:
            probe = LogisticRegression(max_iter=600, random_state=seed)
            probe.fit(vectors[train], labels[train])
            correct = probe.predict(vectors[test]) == labels[test]
            if len(dev):
                dev_accuracy = float(np.mean(probe.predict(vectors[dev]) == labels[dev]))
        cluster_matches = _cluster_matches(vectors[cause_indices], cause_truth, seed)
        dev_cluster_matches = _cluster_matches(
            vectors[dev_causes], [cause_codes[index] for index in dev_causes], seed
        )

    def summarize(
        taxonomy_mask: np.ndarray, pairs_mask: np.ndarray, cause_mask: np.ndarray
    ) -> dict:
        return {
            "taxonomy_accuracy": (
                float(correct[taxonomy_mask].mean())
                if correct is not None and taxonomy_mask.any()
                else None
            ),
            "taxonomy_rows": int(taxonomy_mask.sum()),
            "duplicate_f1": (
                float(
                    f1_score(
                        test_pair_truth[pairs_mask], matched_pairs[pairs_mask], zero_division=0
                    )
                )
                if matched_pairs is not None and pairs_mask.any()
                else None
            ),
            "duplicate_pairs": int(pairs_mask.sum()),
            "positive_pairs": int(test_pair_truth[pairs_mask].sum()),
            "cluster_purity": (
                float(cluster_matches[cause_mask].mean())
                if cluster_matches is not None and cause_mask.any()
                else None
            ),
            "cause_rows": int(cause_mask.sum()),
        }

    return {
        "duplicate_threshold": threshold,
        "duplicate_dev_pairs": len(dev_pairs),
        "linear_probe_train_rows": len(train),
        "selection": {
            "duplicate_f1": float(f1_score(dev_truth, dev_similarity >= threshold, zero_division=0))
            if threshold is not None
            else None,
            "taxonomy_accuracy": dev_accuracy,
            "cluster_purity": float(dev_cluster_matches.mean())
            if dev_cluster_matches is not None
            else None,
        },
        "overall": summarize(
            np.ones(len(test), dtype=bool),
            np.ones(len(test_pairs), dtype=bool),
            np.ones(len(cause_indices), dtype=bool),
        ),
        "by_style": {
            style: summarize(
                styles[test] == style, test_pair_styles == style, styles[cause_indices] == style
            )
            for style in sorted(set(language_styles))
        },
    }


def _latency_by_style(
    key: str,
    texts: Sequence[str],
    splits: Sequence[str],
    styles: Sequence[str],
    model_dir: Path,
    seed: int,
) -> dict[str, float]:
    random = np.random.default_rng(seed)
    results = {}
    for style in sorted(set(styles)):
        rows = [
            index for index, value in enumerate(styles) if value == style and splits[index] == "dev"
        ]
        if not rows:
            continue
        sample = random.choice(rows, size=min(12, len(rows)), replace=False)
        # A warm encoder and singleton calls measure interactive inference latency.
        encode_texts(key, [texts[sample[0]]], model_dir, batch_size=1)
        start = perf_counter()
        for index in sample:
            encode_texts(key, [texts[index]], model_dir, batch_size=1)
        results[style] = 1000 * (perf_counter() - start) / len(sample)
    return results


def run_bakeoff(
    texts: Sequence[str],
    labels: Sequence[str],
    splits: Sequence[str],
    language_styles: Sequence[str],
    pairs: Sequence[Pair],
    cause_codes: Sequence[str | None],
    *,
    model_dir: Path,
    cache_dir: Path,
    seed: int,
) -> dict[str, dict]:
    reports = {}
    for key, spec in MODEL_SPECS.items():
        print(f"Checking embedding candidate {key}.", flush=True)
        row = {"repository": spec.repository, "revision": spec.revision}
        try:
            batch = embedding_vectors(key, texts, cache_dir, model_dir)
        except EmbeddingUnavailable as error:
            reports[key] = {**row, "status": "unavailable", "reason": str(error)}
            continue
        metrics = evaluate_embeddings(
            batch.vectors, labels, splits, language_styles, pairs, cause_codes, seed=seed
        )
        try:
            timings = _latency_by_style(key, texts, splits, language_styles, model_dir, seed)
        except EmbeddingUnavailable:
            # Cached embeddings may be usable on a host without the inference runtime.
            timings = {}
        reports[key] = {
            **row,
            **metrics,
            "status": "measured",
            "milliseconds_per_text": mean(timings.values()) if timings else None,
            "milliseconds_by_style": timings,
            "batch_milliseconds_per_text": batch.milliseconds_per_text,
        }
    return reports


def choose_embedding(candidates: Mapping[str, dict]) -> str | None:
    """Choose equal-weight quality among proven interactive CPU candidates."""
    ranked = []
    for key, candidate in candidates.items():
        latency = candidate.get("milliseconds_per_text")
        if candidate.get("status") != "measured" or latency is None or latency >= 100:
            continue
        measures = [
            candidate["selection"].get(metric)
            for metric in ("duplicate_f1", "taxonomy_accuracy", "cluster_purity")
        ]
        if all(value is not None for value in measures):
            ranked.append((-mean(measures), latency, key))
    return min(ranked)[2] if ranked else None
