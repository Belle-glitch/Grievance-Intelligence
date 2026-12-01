"""Run the offline Phase 3 bake-off, classifier fit, and held-out evaluation."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from backend.datagen.artifacts import write_json
from backend.eval.classification_data import (
    Example,
    embedding_sample,
    load_holdout,
    load_synthetic,
    stratified_sample,
)
from backend.eval.classification_metrics import score_predictions
from backend.eval.embedding_bakeoff import choose_embedding, run_bakeoff
from backend.eval.model_card import write_model_card
from backend.eval.text_hygiene import HARD_SET, corpus_directory
from backend.nlp.classifier import TaxonomyClassifier, fit_classifier, save_classifier
from backend.nlp.embeddings import (
    MODEL_SPECS,
    EmbeddingUnavailable,
    embedding_vectors,
    encode_texts,
    model_directory,
)
from backend.nlp.hygiene import ROOT, prepare_text
from backend.nlp.prediction import FALLBACK_FILE, SELECTION_FILE, hybrid_filename, phase3_artifacts
from backend.nlp.taxonomy import load_taxonomy

REPORT_FILE = "classification_report.json"


def _fit(
    rows: list[Example],
    prototypes: dict[str, list],
    settings: dict,
    seed: int,
    threshold: float,
    representation: str = "char-ngram",
    vectors: np.ndarray | None = None,
    prototype_vectors: dict[str, np.ndarray] | None = None,
) -> TaxonomyClassifier:
    train = [index for index, row in enumerate(rows) if row.split == "train"]
    dev = [index for index, row in enumerate(rows) if row.split == "dev"]
    return fit_classifier(
        [rows[index].key for index in train],
        [rows[index].label for index in train],
        [rows[index].key for index in dev],
        [rows[index].label for index in dev],
        prototype_keys={
            label: [example.phonetic_key for example in values]
            for label, values in prototypes.items()
        },
        seed=seed,
        threshold=threshold,
        label_noise=settings["label_noise_rate"],
        representation=representation,
        train_embeddings=vectors[train] if vectors is not None else None,
        dev_embeddings=vectors[dev] if vectors is not None else None,
        prototype_embeddings=prototype_vectors,
    )


def _score(
    model: TaxonomyClassifier, rows: list[Example], vectors: np.ndarray | None = None
) -> dict:
    keys = [row.key for row in rows]
    return score_predictions(
        rows,
        model.predict_proba(keys, vectors),
        model.classes,
        model.baseline_predict(keys, vectors),
        model.threshold,
    )


def _prototype_embeddings(
    key: str, prototypes: dict[str, list], output: Path, weights: Path
) -> dict[str, np.ndarray]:
    texts = [value.normalized_text for group in prototypes.values() for value in group]
    vectors = embedding_vectors(key, texts, output, weights).vectors
    offsets = np.cumsum([len(group) for group in prototypes.values()])[:-1]
    return dict(zip(prototypes, np.split(vectors, offsets), strict=True))


def _measure_latency(
    model: TaxonomyClassifier, rows: list[Example], embedding: str | None, weights: Path
) -> dict:
    selected = rows[:: max(1, len(rows) // 24)][:24]
    measurements = []
    for row in selected:
        started = perf_counter()
        prepared = prepare_text(row.text)
        vectors = (
            encode_texts(embedding, [prepared.normalized_text], weights) if embedding else None
        )
        model.predict([prepared.phonetic_key], vectors)
        measurements.append((perf_counter() - started) * 1000)
    return {
        "mean_ms": float(np.mean(measurements)),
        "p95_ms": float(np.percentile(measurements, 95)),
        "rows": len(measurements),
    }


def run(size: str, *, char_only: bool, update_card: bool) -> dict:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    seed = config["seed"]
    settings = config["classification"]
    threshold = config["thresholds"]["taxonomy_min_confidence"]
    output = phase3_artifacts()
    if size != "full":
        output /= size
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "vectors"
    weights = model_directory()
    corpus = corpus_directory(size, ("ground_truth_hotspots.csv", "duplicate_pairs.csv"))
    prototypes = {
        label: [prepare_text(phrase) for phrase in taxon.prototypes]
        for label, taxon in load_taxonomy().items()
    }

    print(f"Preparing the {size} corpus and fitting the offline character classifier.", flush=True)
    rows = load_synthetic(corpus)
    observed = {row.label for row in rows}
    if observed - prototypes.keys():
        raise ValueError("The corpus contains labels missing from the authored taxonomy.")
    prototypes = {label: prototypes[label] for label in sorted(observed)}
    fallback = _fit(rows, prototypes, settings, seed, threshold)
    held = [row for row in rows if row.split == "test"]

    benchmark, pairs = embedding_sample(
        rows, corpus / "duplicate_pairs.csv", seed, settings["bakeoff_per_stratum"]
    )
    print(f"Running the local embedding bake-off on {len(benchmark):,} synthetic rows.", flush=True)
    bakeoff = (
        {
            key: {
                "repository": spec.repository,
                "status": "unavailable",
                "reason": "Skipped by --char-only.",
            }
            for key, spec in MODEL_SPECS.items()
        }
        if char_only
        else run_bakeoff(
            [row.text for row in benchmark],
            [row.label for row in benchmark],
            [row.split for row in benchmark],
            [row.style for row in benchmark],
            pairs,
            [row.cause for row in benchmark],
            model_dir=weights,
            cache_dir=cache,
            seed=seed,
        )
    )
    selected = choose_embedding(bakeoff)
    ablation_model = selected or next(
        (key for key, result in bakeoff.items() if result.get("milliseconds_per_text") is not None),
        None,
    )
    sample = stratified_sample(rows, settings["ablation_per_stratum"], seed)
    sample_test = [index for index, row in enumerate(sample) if row.split == "test"]
    models = {"char-ngram": _fit(sample, prototypes, settings, seed, threshold)}
    sample_test_vectors = None
    active = fallback
    corpus_vectors = None
    full_test_vectors = None
    hybrid_latency = None
    embedding_issue = None
    if ablation_model:
        print(f"Caching {ablation_model} vectors for the shared ablation.", flush=True)
        try:
            vectors = embedding_vectors(
                ablation_model, [row.text for row in sample], cache, weights
            ).vectors
            embeddings = _prototype_embeddings(ablation_model, prototypes, cache, weights)
            sample_test_vectors = vectors[sample_test]
        except EmbeddingUnavailable as error:
            embedding_issue = str(error)
            selected = ablation_model = None
    if ablation_model:
        for representation in ("embedding", "hybrid"):
            models[representation] = _fit(
                sample, prototypes, settings, seed, threshold, representation, vectors, embeddings
            )
        if selected:
            # The shared sample controls the ablation. The deployed hybrid uses the entire corpus.
            try:
                hybrid_latency = _measure_latency(models["hybrid"], held, selected, weights)
                if hybrid_latency["mean_ms"] >= 100:
                    selected = None
                else:
                    print(
                        f"Precomputing selected-model vectors for all {len(rows):,} complaints.",
                        flush=True,
                    )
                    corpus_vectors = embedding_vectors(
                        selected, [row.text for row in rows], cache, weights
                    )
            except EmbeddingUnavailable as error:
                embedding_issue = str(error)
                selected = None
            if selected:
                active = _fit(
                    rows,
                    prototypes,
                    settings,
                    seed,
                    threshold,
                    "hybrid",
                    corpus_vectors.vectors,
                    embeddings,
                )
                full_test_vectors = corpus_vectors.vectors[
                    [index for index, row in enumerate(rows) if row.split == "test"]
                ]

    # Final scoring begins only after every model and calibration rule is fixed.
    holdout = load_holdout(HARD_SET)
    holdout_vectors = None
    if ablation_model:
        try:
            holdout_vectors = embedding_vectors(
                ablation_model, [row.text for row in holdout], cache, weights
            ).vectors
        except EmbeddingUnavailable as error:
            embedding_issue = str(error)
            models = {"char-ngram": models["char-ngram"]}
            selected = ablation_model = None
    fallback_held = _score(fallback, held)
    fallback_hard = _score(fallback, holdout)
    ablation = {}
    for representation in ("char-ngram", "embedding", "hybrid"):
        if representation not in models:
            ablation[representation] = {
                "status": "unavailable",
                "reason": embedding_issue or "No local embedding vectors were measured.",
            }
            continue
        use_vectors = representation != "char-ngram"
        ablation[representation] = {
            "status": "measured",
            "synthetic": _score(
                models[representation],
                [sample[index] for index in sample_test],
                sample_test_vectors if use_vectors else None,
            ),
            "hard_set": _score(
                models[representation], holdout, holdout_vectors if use_vectors else None
            ),
        }

    fallback_latency = _measure_latency(fallback, held, None, weights)
    if selected:
        try:
            hybrid_latency = _measure_latency(active, held, selected, weights)
            if hybrid_latency["mean_ms"] >= 100:
                selected = None
        except EmbeddingUnavailable as error:
            embedding_issue = str(error)
            selected = None
    active_held = _score(active, held, full_test_vectors) if selected else fallback_held
    active_hard = _score(active, holdout, holdout_vectors) if selected else fallback_hard
    training_text = {row.text for row in rows if row.split == "train"}
    report = {
        "schema_version": 1,
        "size": size,
        "seed": seed,
        "confidence_threshold": threshold,
        "ablation_embedding": ablation_model,
        "ablation": ablation,
        "bakeoff_rows": len(benchmark),
        "test_rows_with_identical_normalized_training_text": sum(
            row.text in training_text for row in held
        ),
        "bakeoff": bakeoff,
        "selected_embedding": selected,
        "embedding_issue": embedding_issue,
        "corpus_vector_cache": str(corpus_vectors.path.relative_to(output).as_posix())
        if corpus_vectors and corpus_vectors.path
        else None,
        "fallback": {
            "synthetic": fallback_held,
            "hard_set": fallback_hard,
            "training_rows": fallback.train_count,
            "label_flips": fallback.noise_count,
            "temperature": fallback.temperature,
            "latency": fallback_latency,
        },
        "hybrid_latency": hybrid_latency,
        "active": {"synthetic": active_held, "hard_set": active_hard},
    }
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        save_classifier(fallback, stage / FALLBACK_FILE)
        (stage / FALLBACK_FILE).replace(output / FALLBACK_FILE)
        if selected:
            filename = hybrid_filename(selected)
            save_classifier(active, stage / filename)
            (stage / filename).replace(output / filename)
        write_json(stage / SELECTION_FILE, {"embedding": selected})
        (stage / SELECTION_FILE).replace(output / SELECTION_FILE)
        write_json(stage / REPORT_FILE, report)
        (stage / REPORT_FILE).replace(output / REPORT_FILE)
    if update_card:
        write_model_card(report, ROOT / "docs/MODEL_CARD.md")
    print(f"Report: {output / REPORT_FILE}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("small", "full"), default="full")
    parser.add_argument(
        "--char-only",
        action="store_true",
        help="Exercise the fallback without local embedding models.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if the active classifier misses its baseline or latency gate.",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        report = run(
            args.size,
            char_only=args.char_only,
            update_card=args.size == "full" and not args.char_only,
        )
    held = report["active"]["synthetic"]["overall"]
    hard = report["active"]["hard_set"]["overall"]
    latency = (
        report["hybrid_latency"] if report["selected_embedding"] else report["fallback"]["latency"]
    )
    passed = held["macro_f1"] > held["zero_shot_macro_f1"] and latency["mean_ms"] < 100
    print(
        f"Held-out template macro-F1 {held['macro_f1']:.4f} (prototype baseline {held['zero_shot_macro_f1']:.4f})."
    )
    print(
        f"Authored holdout macro-F1 {hard['macro_f1']:.4f}. Warm mean {latency['mean_ms']:.2f} ms/complaint."
    )
    print(f"Classification checks {'passed' if passed else 'failed'}.")
    return int(args.check and not passed)


if __name__ == "__main__":
    raise SystemExit(main())
