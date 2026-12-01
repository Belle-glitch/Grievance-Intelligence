"""Build, inspect, and evaluate the Phase 5 analytics archive offline."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from threadpoolctl import threadpool_limits

from backend.analytics.case_files import (
    CaseFile,
    collect_case_evidence,
    explained_ids,
    make_case_files,
)
from backend.analytics.closure_queue import WEIGHTS, ReviewItem, score_closures, summarize_queue
from backend.analytics.history import load_history
from backend.analytics.hotspots import detect_hotspots
from backend.analytics.interventions import load_interventions
from backend.analytics.themes import discover_themes, load_theme_names, set_theme_name
from backend.analytics.trends import detect_alerts, monthly_baseline
from backend.datagen.artifacts import write_json
from backend.eval.analytics_metrics import evaluate_alerts, evaluate_closures, evaluate_hotspots
from backend.eval.analytics_report import print_results, write_report
from backend.eval.classification_data import csv_rows
from backend.eval.text_hygiene import corpus_directory
from backend.nlp.hygiene import ROOT
from backend.nlp.normalize import normalize_unicode
from backend.nlp.pipeline import ARCHIVE_FILE, INDEX_FILE, phase4_artifacts

REPORT_FILE = "analytics_report.json"
CASES_FILE = "case_files.json"
THEMES_FILE = "themes.json"
NAMES_FILE = "theme_names.sqlite3"
REVIEW_SCHEMA = pa.schema(
    [
        ("complaint_id", pa.string()),
        ("service", pa.string()),
        ("location_key", pa.string()),
        ("closed_at", pa.int64()),
        ("score", pa.float64()),
        ("flagged", pa.bool_()),
        ("components", pa.struct([(key, pa.float64()) for key in WEIGHTS])),
        ("closure_hours", pa.float64()),
        ("peer_closure_median_hours", pa.float64()),
        ("remark_match", pa.float64()),
        ("match_method", pa.string()),
        ("days_to_reopen", pa.float64()),
        ("days_to_related_report", pa.float64()),
    ]
)


def analytics_directory(config: dict, size: str) -> Path:
    directory = ROOT / config["paths"]["processed"] / "phase5"
    return directory if size == "full" else directory / size


def _phase4(size: str) -> Path:
    archive = phase4_artifacts()
    if size != "full":
        archive /= size
    if not all(
        (archive / name).is_file()
        for name in (INDEX_FILE, ARCHIVE_FILE, "links.parquet", "closures.parquet")
    ):
        from backend.eval.linking import run as prepare_archive

        prepare_archive(size, update_report=False)
    return archive


def _verify_evidence(cases: tuple[CaseFile, ...], corpus: Path) -> dict:
    samples = {}
    examples = 0
    for case in cases:
        for evidence in case.evidence.cause_text.values():
            for example in evidence.examples:
                if example.source_text[example.span.start : example.span.end] != example.span.text:
                    raise ValueError("A case evidence span does not match its redacted source.")
                samples.setdefault(example.complaint_id, set()).add(
                    normalize_unicode(example.source_text).casefold()
                )
                examples += 1
    checked = 0
    for row in csv_rows(corpus / "planted_pii.csv"):
        if row["complaint_id"] in samples:
            value = normalize_unicode(row["value"]).casefold()
            if any(value in text for text in samples[row["complaint_id"]]):
                raise ValueError("A planted identifier survived in a case evidence sample.")
            checked += 1
    return {"verified_spans": examples, "sampled_planted_identifiers_checked": checked}


def _closure_truth(corpus: Path) -> dict[str, str]:
    labels = pq.read_table(corpus / "complaints.parquet", columns=["id", "closure_quality"])
    return dict(zip(labels["id"].to_pylist(), labels["closure_quality"].to_pylist(), strict=True))


def _publish(output: Path, reviews: tuple[ReviewItem, ...], artifacts: dict[str, dict]) -> None:
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        pq.write_table(
            pa.Table.from_pylist([asdict(review) for review in reviews], schema=REVIEW_SCHEMA),
            stage / "closure_queue.parquet",
            compression="zstd",
        )
        for name, document in artifacts.items():
            write_json(stage / name, document)
        for name in ("closure_queue.parquet", *artifacts):
            (stage / name).replace(output / name)


def run(size: str, config: dict) -> dict:
    corpus = corpus_directory(size, ("ground_truth_hotspots.csv", "planted_pii.csv"))
    output = analytics_directory(config, size)
    output.mkdir(parents=True, exist_ok=True)
    print(f"Preparing redacted analytics signals for the {size} corpus.", flush=True)
    history = load_history(corpus, _phase4(size))
    rows = history.rows
    settings = config["analytics"]
    thresholds = config["thresholds"]
    dates = {f"{name}_date": date for name, date in config["date_range"].items()}
    print(f"Scoring {len(rows):,} complaints against district service peers.", flush=True)
    hotspots = detect_hotspots(
        rows,
        min_repeats=thresholds["hotspot_min_repeats"],
        window_days=thresholds["hotspot_window_days"],
    )
    bundles = collect_case_evidence(rows, hotspots)
    reviews = score_closures(
        rows, days=settings["closure_recurrence_days"], flag_score=settings["closure_flag_score"]
    )
    weekly = detect_alerts(rows, **dates)
    monthly = monthly_baseline(rows, **dates)

    # The labels enter only this evaluation and the scalar calibration of confidence.
    truth = csv_rows(corpus / "ground_truth_hotspots.csv")
    metrics, temperature = evaluate_hotspots(hotspots, bundles, truth)
    cases = make_case_files(hotspots, bundles, temperature=temperature)
    since = max(row["week"] for row in rows) - settings["theme_lookback_weeks"] + 1
    explained = explained_ids(rows, cases, since) if history.embeddings is not None else set()
    themes = discover_themes(
        rows,
        history.embeddings,
        explained_ids=explained,
        lookback_weeks=settings["theme_lookback_weeks"],
        names=load_theme_names(output / NAMES_FILE),
    )
    evidence = _verify_evidence(cases, corpus)
    if any(len(case.likely_causes) != 2 or not case.recommendations for case in cases):
        raise ValueError("Every hotspot needs two likely causes and a mapped recommendation.")
    report = {
        "schema_version": 1,
        "model_version": "phase5-v1",
        "size": size,
        "complaints": len(rows),
        "repeat_inputs": {
            "observed_reopenings": history.observed_reopenings,
            "supported_repeat_links": history.supported_repeat_links,
            "recurrence_reports": sum(row["repeated"] for row in rows),
        },
        **metrics,
        "closures": evaluate_closures(reviews, _closure_truth(corpus)),
        "alerts": evaluate_alerts(weekly, monthly, truth, start_date=dates["start_date"]),
        "weekly_alert_count": len(weekly),
        "monthly_alert_count": len(monthly),
        "evidence": evidence,
        "themes": {
            "count": len(themes),
            "encoder": history.encoder,
            "explained_excluded": len(explained),
            "lookback_weeks": settings["theme_lookback_weeks"],
        },
        "interventions": len(load_interventions()),
        "top_cases": [
            {
                "id": case.hotspot.id,
                "severity": case.hotspot.severity,
                "likely_cause": case.likely_causes[0].cause_code,
                "top_recommendation": case.recommendations[0].intervention.code,
            }
            for case in cases[:3]
        ],
    }
    _publish(
        output,
        reviews,
        {
            CASES_FILE: {"cases": [asdict(case) for case in cases]},
            "alerts.json": {
                "weekly": [asdict(alert) for alert in weekly],
                "monthly_baseline": [asdict(alert) for alert in monthly],
            },
            "closure_summary.json": {
                "groups": [asdict(group) for group in summarize_queue(reviews)]
            },
            THEMES_FILE: {
                "encoder": history.encoder,
                "themes": [asdict(theme) for theme in themes],
            },
            REPORT_FILE: report,
        },
    )
    if size == "full":
        write_report(report, ROOT / "docs/ANALYTICS_REPORT.md")
    return report


def _read(path: Path) -> dict:
    if not path.is_file():
        raise ValueError("Run make eval-analytics to build the analytics archive.")
    return json.loads(path.read_text(encoding="utf-8"))


def _display(document: object) -> None:
    print(json.dumps(document, ensure_ascii=False, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", default="full", choices=("small", "full"))
    parser.add_argument(
        "--check", action="store_true", help="Require a complete labeled evaluation."
    )
    commands = parser.add_subparsers(dest="command")
    cases = commands.add_parser("cases", help="Print the top hotspot case files as JSON.")
    cases.add_argument("--limit", type=int, default=3)
    commands.add_parser("themes", help="View emerging themes and current officer-assigned names.")
    name = commands.add_parser("name-theme", help="Set an officer-assigned theme name locally.")
    name.add_argument("theme_id")
    name.add_argument("name")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    output = analytics_directory(config, args.size)
    try:
        if args.command == "cases":
            if args.limit < 1:
                raise ValueError("The case limit must be positive.")
            _display(_read(output / CASES_FILE)["cases"][: args.limit])
            return 0
        if args.command in {"themes", "name-theme"}:
            document = _read(output / THEMES_FILE)
            if args.command == "name-theme":
                if not any(theme["id"] == args.theme_id for theme in document["themes"]):
                    raise ValueError("The generated archive has no theme with that ID.")
                names_path = output / NAMES_FILE
                set_theme_name(names_path, args.theme_id, args.name)
                _display(
                    {
                        "theme_id": args.theme_id,
                        "officer_name": load_theme_names(names_path)[args.theme_id],
                    }
                )
            else:
                names = load_theme_names(output / NAMES_FILE)
                for theme in document["themes"]:
                    theme["officer_name"] = names.get(theme["id"])
                _display(document)
            return 0
        with threadpool_limits(limits=2):
            report = run(args.size, config)
    except ValueError as error:
        parser.error(str(error))
    passed = print_results(report, output / REPORT_FILE)
    return int(args.check and not passed)


if __name__ == "__main__":
    raise SystemExit(main())
