"""Evaluate Phase 2 redaction and language style against the synthetic benchmarks."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import yaml

from backend.datagen.artifacts import file_hashes, write_json
from backend.datagen.generate import generate
from backend.nlp.hygiene import LANGUAGE_MODEL_FILENAME, ROOT, phase2_artifacts
from backend.nlp.language import LanguageModel, detect_language, fit_language_model
from backend.nlp.normalize import normalize_text, normalize_unicode
from backend.nlp.redact import RedactionSpan, redact_text

MINIMUM_RECALL = 0.97
REPORT_FILENAME = "hygiene_report.json"
HARD_SET = ROOT / "data/fixtures/hard_set.csv"
CORPUS_COLUMNS = ["id", "text_raw", "lang_style", "split"]
REQUIRED_FILES = {"complaints.parquet", "planted_pii.csv"}
STYLES = ("hi", "en", "hinglish", "mixed")


@dataclass(frozen=True, slots=True)
class PlantedSpan:
    start: int
    end: int
    kind: str
    value: str


def read_truth(path: Path) -> dict[str, list[PlantedSpan]]:
    truth = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            truth[row["complaint_id"]].append(
                PlantedSpan(
                    int(row["start_offset"]), int(row["end_offset"]), row["pii_type"], row["value"]
                )
            )
    return dict(truth)


def corpus_rows(corpus: Path) -> Iterable[dict]:
    parquet = pq.ParquetFile(corpus / "complaints.parquet")
    for batch in parquet.iter_batches(batch_size=4096, columns=CORPUS_COLUMNS):
        yield from batch.to_pylist()


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _metrics(expected: int, predicted: int, exact: int) -> dict[str, float | int]:
    return {
        "expected": expected,
        "predicted": predicted,
        "exact_matches": exact,
        "precision": _rate(exact, predicted),
        "recall": _rate(exact, expected),
    }


def _coordinates(span: PlantedSpan | RedactionSpan) -> tuple[int, int, str]:
    return span.start, span.end, span.kind


def evaluate_redaction(
    rows: Iterable[dict], truth: dict[str, list[PlantedSpan]]
) -> tuple[dict, list[tuple[str, str]]]:
    expected = Counter()
    predicted = Counter()
    exact = Counter()
    missed = []
    leaks = []
    training = []
    visited = set()
    row_count = 0

    for row in rows:
        row_count += 1
        complaint_id = row["id"]
        text = row["text_raw"]
        redacted = redact_text(text)
        predicted.update(span.kind for span in redacted.spans)
        predicted_coordinates = {_coordinates(span) for span in redacted.spans}
        labels = truth.get(complaint_id, ())
        if labels:
            visited.add(complaint_id)
            remaining = normalize_unicode(redacted.text).casefold()
        for label in labels:
            if text[label.start : label.end] != label.value:
                raise ValueError(f"Inconsistent planted label offsets for {complaint_id}.")
            expected[label.kind] += 1
            location = {
                "complaint_id": complaint_id,
                "kind": label.kind,
                "start": label.start,
                "end": label.end,
            }
            if _coordinates(label) in predicted_coordinates:
                exact[label.kind] += 1
            else:
                missed.append(location)
            if normalize_unicode(label.value).casefold() in remaining or not any(
                span.start <= label.start and label.end <= span.end for span in redacted.spans
            ):
                leaks.append(location)
        if row["split"] == "train":
            training.append((normalize_text(redacted.text), row["lang_style"]))

    if visited != truth.keys():
        raise ValueError("Some planted identifier labels have no corresponding complaint.")
    if not expected:
        raise ValueError("The evaluation corpus has no planted identifier labels.")
    return {
        "complaints": row_count,
        **_metrics(expected.total(), predicted.total(), exact.total()),
        "by_kind": {
            kind: _metrics(expected[kind], predicted[kind], exact[kind])
            for kind in sorted(expected.keys() | predicted.keys())
        },
        "missed_spans": missed,
        "leaked_spans": leaks,
        "minimum_recall": MINIMUM_RECALL,
    }, training


def evaluate_language(path: Path, model: LanguageModel) -> dict:
    confusion = {label: Counter() for label in STYLES}
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            redacted = redact_text(row["text_raw"])
            predicted = detect_language(normalize_text(redacted.text), model)
            confusion[row["lang_style"]][predicted] += 1
    total = sum(predictions.total() for predictions in confusion.values())
    correct = sum(predictions[label] for label, predictions in confusion.items())
    return {
        "total": total,
        "correct": correct,
        "accuracy": _rate(correct, total),
        "by_style": {
            label: {
                "total": predictions.total(),
                "correct": predictions[label],
                "accuracy": _rate(predictions[label], predictions.total()) if predictions else None,
            }
            for label, predictions in confusion.items()
        },
        "confusion": {
            label: {prediction: predictions[prediction] for prediction in STYLES}
            for label, predictions in confusion.items()
        },
    }


def corpus_directory(size: str, extra_files: tuple[str, ...] = ()) -> Path:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    directory = ROOT / config["paths"]["raw"] / size
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return generate(size)
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    if metadata.get("synthetic") is not True or metadata.get("size") != size:
        raise ValueError("Evaluation requires the Phase 1 synthetic corpus for the selected size.")
    if metadata["seed"] != config["seed"]:
        return generate(size)
    hashes = file_hashes(directory)
    recorded = metadata["sha256"]
    if any(
        filename not in hashes or hashes[filename] != recorded.get(filename)
        for filename in REQUIRED_FILES.union(extra_files)
    ):
        raise ValueError("Phase 1 corpus files changed. Regenerate the dataset before evaluation.")
    return directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("small", "full"), default="full")
    args = parser.parse_args()
    directory = corpus_directory(args.size)
    redaction, training = evaluate_redaction(
        corpus_rows(directory), read_truth(directory / "planted_pii.csv")
    )
    passed = not redaction["leaked_spans"] and redaction["recall"] >= MINIMUM_RECALL
    output = phase2_artifacts()
    output.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": 1, "corpus_size": args.size, "redaction": redaction}
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        if passed:
            model = fit_language_model(training)
            report["language_style"] = evaluate_language(HARD_SET, model)
            report["training_rows"] = len(training)
            write_json(stage / LANGUAGE_MODEL_FILENAME, model.to_dict())
            (stage / LANGUAGE_MODEL_FILENAME).replace(output / LANGUAGE_MODEL_FILENAME)
        write_json(stage / REPORT_FILENAME, report)
        (stage / REPORT_FILENAME).replace(output / REPORT_FILENAME)

    print(
        f"Redaction over {redaction['complaints']:,} synthetic complaints: "
        f"precision {redaction['precision']:.2%}, recall {redaction['recall']:.2%}, "
        f"{len(redaction['leaked_spans'])} leaked spans."
    )
    if passed:
        language = report["language_style"]
        print(
            f"Hard-set language accuracy: {language['correct']}/{language['total']} ({language['accuracy']:.2%})."
        )
        for label, scores in language["by_style"].items():
            if scores["total"]:
                print(
                    f"  {label}: {scores['correct']}/{scores['total']} ({scores['accuracy']:.2%})"
                )
    print(f"Report: {output / REPORT_FILENAME}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
