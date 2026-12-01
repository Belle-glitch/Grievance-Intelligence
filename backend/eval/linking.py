"""Fit Phase 4 link cutoffs and build and evaluate the local Complaint Lab archive."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime
from math import ceil
from os.path import relpath
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from scipy.sparse import save_npz
from threadpoolctl import threadpool_limits

from backend.datagen.artifacts import file_hashes, write_json
from backend.eval.classification_data import csv_rows
from backend.eval.linking_data import (
    add_issue_hints,
    labeled_pairs,
    load_history,
    phase3_vectors,
    verified_archive_identifiers,
)
from backend.eval.linking_retrieval import calibrate_archive, evaluate_retrieval, gold_links
from backend.eval.text_hygiene import corpus_directory
from backend.nlp.closure import ClosureAssessment, analyze_closures
from backend.nlp.embeddings import (
    MODEL_SPECS,
    EmbeddingUnavailable,
    embedding_vectors,
    model_directory,
)
from backend.nlp.evidence import (
    SummaryFacts,
    extract_cause_evidence,
    summarize_evidence,
    summary_is_grounded,
)
from backend.nlp.hygiene import LANGUAGE_MODEL_FILENAME, ROOT, phase2_artifacts
from backend.nlp.language import LanguageModel
from backend.nlp.normalize import normalize_text
from backend.nlp.pipeline import (
    ARCHIVE_FILE,
    ARCHIVE_SCHEMA,
    INDEX_FILE,
    LEXICAL_FILE,
    ComplaintIndex,
    analyze_complaint,
    phase4_artifacts,
    ticket_from_record,
)
from backend.nlp.prediction import FALLBACK_FILE, phase3_artifacts
from backend.nlp.threads import LinkingResult, PairMatcher, evaluate_pairs, fit_thresholds

REPORT_FILE = "linking_report.json"


def _precision_recall(truth: list[bool], predicted: list[bool]) -> dict:
    exact = sum(actual and guess for actual, guess in zip(truth, predicted, strict=True))
    positive = sum(truth)
    flagged = sum(predicted)
    return {
        "expected": positive,
        "flagged": flagged,
        "true_positive": exact,
        "precision": exact / flagged if flagged else 0.0,
        "recall": exact / positive if positive else 0.0,
    }


def _style_samples(rows: list[dict], stratum: str, limit: int, seed: int) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row[stratum]].append(row)
    rng = Random(seed)
    return [
        row
        for key in sorted(groups)
        for row in rng.sample(groups[key], min(limit, len(groups[key])))
    ]


def _evidence(rows: list[dict], corpus: Path, limit: int, seed: int) -> dict:
    truth = {row["hotspot_id"]: row for row in csv_rows(corpus / "ground_truth_hotspots.csv")}
    labeled = []
    for row in rows:
        if row["split"] != "test":
            continue
        planted = truth.get(row["hotspot_id"], {})
        cause = planted.get("true_cause_code")
        end = planted.get("intervention_applied_week")
        if cause and (not end or row["week"] < int(end)):
            labeled.append({**row, "cause_code": cause, "stratum": (cause, row["lang_style"])})
    sampled = _style_samples(labeled, "stratum", limit, seed)
    counts: dict[str, Counter] = defaultdict(Counter)
    for row in sampled:
        sources = {
            "complaint": row["text_redacted"],
            "closure_remark": row["closure_remark_redacted"] or "",
        }
        matches = extract_cause_evidence(sources["complaint"], sources["closure_remark"])
        totals = counts[row["cause_code"]]
        totals["rows"] += 1
        totals["matched_cause"] += any(
            match.cause_code == row["cause_code"] and match.spans for match in matches
        )
        for match in matches:
            for span in match.spans:
                if sources[span.source][span.start : span.end] != span.text or not span.text:
                    raise ValueError(f"An evidence span does not index the source for {row['id']}.")
                totals["verified_spans"] += 1
    combined = sum(counts.values(), Counter())
    return {
        "rows": combined["rows"],
        "matched_cause": combined["matched_cause"],
        "verified_spans": combined["verified_spans"],
        "by_cause": counts,
    }


def _closures(
    rows: list[dict], encoder: str | None, vectors: np.ndarray | None, output: Path
) -> tuple[list[ClosureAssessment | None], dict]:
    remarks = [row["closure_remark_redacted"] for row in rows]
    aligned = None
    if encoder and vectors is not None:
        normalized = {text: normalize_text(text) for text in set(remarks) if text}
        unique = sorted(set(normalized.values()))
        if unique:
            try:
                batch = embedding_vectors(
                    encoder, unique, output / "closure_vectors", model_directory()
                ).vectors
            except EmbeddingUnavailable:
                pass
            else:
                positions = {text: index for index, text in enumerate(unique)}
                aligned = np.zeros_like(vectors)
                for index, remark in enumerate(remarks):
                    if remark:
                        aligned[index] = batch[positions[normalized[remark]]]
    assessed = analyze_closures(
        [row["text_redacted"] for row in rows],
        remarks,
        complaint_keys=[row["phonetic_key"] for row in rows],
        complaint_vectors=vectors if aligned is not None else None,
        remark_vectors=aligned,
    )
    observed = [
        (row, result) for row, result in zip(rows, assessed, strict=True) if result is not None
    ]
    for row, result in observed:
        for span in result.action_spans:
            if row["closure_remark_redacted"][span.start : span.end] != span.text:
                raise ValueError(
                    f"A closure action span does not index its source for {row['id']}."
                )
    return assessed, {
        "assessed": len(observed),
        "clusters": len({result.cluster_id for _, result in observed}),
        "generic": _precision_recall(
            [row["closure_quality"] == "unverified" for row, _ in observed],
            [result.generic_flag for _, result in observed],
        ),
        "concrete_actions": sum(result.concrete_action for _, result in observed),
        "match_methods": Counter(result.match_method for _, result in observed),
        "mean_match": float(np.mean([result.semantic_match for _, result in observed]))
        if observed
        else None,
    }


def _summaries(
    rows: list[dict], assessed: list[ClosureAssessment | None], links: LinkingResult
) -> list[dict]:
    repeats = Counter()
    for chain in links.repeat_chains:
        repeats[chain.service, chain.location_key] += sum(
            event.kind == "repeat" for event in chain.events
        )
    repeats = +repeats
    locations = {key for key, _ in repeats.most_common(5)}
    groups = defaultdict(list)
    for row, result in zip(rows, assessed, strict=True):
        key = row["service"], row["location_key"]
        if key in locations:
            groups[key].append((row, result))
    summaries = []
    for service, location in sorted(groups):
        sector = groups[service, location]
        elapsed = sector[-1][0]["created_at"] - sector[0][0]["created_at"]
        facts = SummaryFacts(
            len(sector),
            service,
            location,
            max(1, ceil((elapsed + 1) / (7 * 86400000))),
            reopened_count=sum(row["reopened_flag"] for row, _ in sector),
            generic_closure_count=sum(
                result.generic_flag for _, result in sector if result is not None
            ),
        )
        rendered = summarize_evidence(facts)
        if not summary_is_grounded(rendered, facts):
            raise ValueError("A generated summary contained an unsupported number.")
        summaries.append({"facts": asdict(facts), "text": rendered})
    return summaries


def _json_times(record: dict) -> dict:
    return {
        key: value.isoformat() if isinstance(value, datetime) else value
        for key, value in record.items()
    }


def _publish(
    output: Path,
    records: list[dict],
    matcher: PairMatcher,
    links: LinkingResult,
    assessed: list[ClosureAssessment | None],
    metadata: dict,
    report: dict,
) -> None:
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        pq.write_table(
            pa.Table.from_pylist(records, schema=ARCHIVE_SCHEMA),
            stage / ARCHIVE_FILE,
            compression="zstd",
        )
        save_npz(stage / LEXICAL_FILE, matcher.char_vectors)
        pq.write_table(
            pa.Table.from_pylist([asdict(pair) for pair in links.links]),
            stage / "links.parquet",
            compression="zstd",
        )
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {
                        "complaint_id": row["id"],
                        "closure_remark_redacted": row["closure_remark_redacted"],
                        **asdict(result),
                    }
                    for row, result in zip(records, assessed, strict=True)
                    if result is not None
                ]
            ),
            stage / "closures.parquet",
            compression="zstd",
        )
        write_json(
            stage / "threads.json",
            {"threads": [_json_times(asdict(item)) for item in links.duplicate_threads]},
        )
        chains = []
        for chain in links.repeat_chains:
            values = _json_times(asdict(chain))
            values["events"] = [_json_times(event) for event in values["events"]]
            chains.append(values)
        write_json(stage / "repeat_chains.json", {"chains": chains})
        hashes = file_hashes(stage)
        metadata["sha256"] = {name: hashes[name] for name in (ARCHIVE_FILE, LEXICAL_FILE)}
        write_json(stage / INDEX_FILE, metadata)
        write_json(stage / REPORT_FILE, report)
        for filename in (*hashes, REPORT_FILE, INDEX_FILE):
            (stage / filename).replace(output / filename)


def _latency(index: ComplaintIndex, rows: list[dict], seed: int) -> dict:
    language_path = phase2_artifacts() / LANGUAGE_MODEL_FILENAME
    model = (
        LanguageModel.from_dict(json.loads(language_path.read_text(encoding="utf-8")))
        if language_path.is_file()
        else None
    )
    cases = _style_samples(rows, "lang_style", 8, seed)
    arguments = {"model": model, "index": index}
    analyze_complaint(cases[0]["text_redacted"], **arguments)
    samples = []
    for case in cases:
        started = perf_counter()
        analyze_complaint(
            case["text_redacted"] + " | phone 0000001234",
            location_key=case["location_key"],
            **arguments,
        )
        samples.append((perf_counter() - started) * 1000)
    return {
        "samples": len(samples),
        "mean_ms": float(np.mean(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
    }


def run(size: str, *, update_report: bool = True) -> dict:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    settings = config["linking"]
    seed = config["seed"]
    windows = {key: settings[key] for key in ("duplicate_days", "repeat_days")}
    corpus = corpus_directory(
        size, ("duplicate_pairs.csv", "repeat_pairs.csv", "ground_truth_hotspots.csv")
    )
    output = phase4_artifacts()
    if size != "full":
        output /= size
    output.mkdir(parents=True, exist_ok=True)
    print(f"Preparing redacted {size} complaint history.", flush=True)
    rows = load_history(corpus)
    checked = verified_archive_identifiers(rows, corpus)
    encoder, vector_file, vectors = phase3_vectors(rows, size)
    hinted = add_issue_hints(rows, size)
    tickets = [ticket_from_record(row) for row in rows]
    pairs = labeled_pairs(corpus, rows)
    gold = gold_links(corpus)
    print(f"Fitting link thresholds on {len(pairs['dev']):,} development pairs.", flush=True)
    char = PairMatcher(tickets, **windows)
    thresholds = {"char": fit_thresholds(char, pairs["dev"])}
    pair_metrics = {"char": evaluate_pairs(char, pairs["test"], thresholds["char"])}
    matcher = char
    active = "char"
    if vectors is not None:
        active = "hybrid"
        matcher = PairMatcher(tickets, vectors, char_vectors=char.char_vectors, **windows)
        thresholds[active] = fit_thresholds(matcher, pairs["dev"])
        pair_metrics[active] = evaluate_pairs(matcher, pairs["test"], thresholds[active])
    print(
        "Calibrating archive cutoffs against development replay and unlinked tickets.", flush=True
    )
    archive_thresholds = {}
    for method, model in (
        (("char", char), ("hybrid", matcher)) if active == "hybrid" else (("char", char),)
    ):
        archive_thresholds[method], dev_rows = calibrate_archive(
            model, rows, gold, thresholds[method]
        )
    print(f"Linking {len(rows):,} complaints with {active} scores.", flush=True)
    links = matcher.link(archive_thresholds[active])
    records = [
        {
            **row,
            "duplicate_thread_id": links.duplicate_thread_by_ticket.get(row["id"]),
            "repeat_chain_id": links.repeat_chain_by_ticket.get(row["id"]),
        }
        for row in rows
    ]
    print("Assessing closure remarks and measuring the warm Complaint Lab pipeline.", flush=True)
    assessed, closures = _closures(rows, encoder, vectors, output)
    index = ComplaintIndex(records, matcher, archive_thresholds, encoder)
    latency = _latency(index, rows, seed)
    report = {
        "schema_version": 1,
        "size": size,
        "rows": len(rows),
        "encoder": encoder,
        "pair_method": active,
        "thresholds": {key: asdict(value) for key, value in thresholds.items()},
        "archive_thresholds": {key: asdict(value) for key, value in archive_thresholds.items()},
        "development_pairs": len(pairs["dev"]),
        "development_replay_rows": dev_rows,
        "test_pairs": len(pairs["test"]),
        "pair_metrics": pair_metrics,
        "archive_retrieval": evaluate_retrieval(links.links, rows, gold),
        "predicted_issue_hints": hinted,
        "duplicates": len(links.duplicate_threads),
        "repeat_chains": len(links.repeat_chains),
        "links": dict(Counter(pair.kind for pair in links.links)),
        "reopen_events": sum(
            event.kind == "reopen" for chain in links.repeat_chains for event in chain.events
        ),
        "evidence": _evidence(rows, corpus, settings["evidence_rows_per_cause_and_style"], seed),
        "closures": closures,
        "summaries": _summaries(rows, assessed, links),
        "planted_identifiers_checked": checked,
        "latency": latency,
    }
    metadata = {
        "schema_version": 1,
        "rows": len(rows),
        "encoder": encoder,
        "encoder_revision": MODEL_SPECS[encoder].revision if encoder else None,
        "embedding_file": relpath(vector_file, output) if vector_file else None,
        "windows": windows,
        "thresholds": report["archive_thresholds"],
    }
    _publish(output, records, matcher, links, assessed, metadata, report)
    if size == "full" and update_report:
        _write_report(report, ROOT / "docs/LINKING_REPORT.md")
    print(f"Report: {output / REPORT_FILE}", flush=True)
    return report


def _write_report(report: dict, path: Path) -> None:
    lines = [
        "# Complaint linking and evidence",
        "",
        "## Held-out duplicate and repeat pairs",
        "",
        f"Thresholds used {report['development_pairs']:,} development pairs. This table uses {report['test_pairs']:,} labeled pairs with both endpoints in held-out templates. It measures pair decisions. The archive makes one best eligible link per later complaint.",
        "",
        "| Representation | Relation | Positive pairs | Precision | Recall | F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for method, groups in report["pair_metrics"].items():
        for relation, row in groups.items():
            lines.append(
                f"| {method} | {relation} | {row['support']:,} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Full history replay",
            "",
            f"Archive cutoffs also use {report['development_replay_rows']:,} development arrivals and their eligible training/development history, including unlinked cases. Test replay scores all {report['archive_retrieval']['duplicate']['incoming_test_rows']:,} test arrivals against their earlier history. A correct suggestion has the expected relation and points to the planted prior incident.",
            "",
            "| Relation | Positive arrivals | Proposed links | Correct prior incident | Precision | Recall |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for relation, row in report["archive_retrieval"].items():
        lines.append(
            f"| {relation} | {row['support']:,} | {row['predicted']:,} | {row['true_positive']:,} | {row['precision']:.3f} | {row['recall']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"The archive used {report['predicted_issue_hints']:,} confident issue hints from the saved classifier. The simulator chooses a parent randomly from eligible reports and generates text from the shared ward and issue. Several prior tickets can have the same observable issue and location because the text carries no asset ID.",
        ]
    )
    evidence = report["evidence"]
    closures = report["closures"]
    latency = report["latency"]
    lines.extend(
        [
            "",
            "## Archive and evidence",
            "",
            f"The synthetic archive contains {report['rows']:,} complaints, {report['duplicates']:,} duplicate threads and {report['repeat_chains']:,} repeat chains. Repeat history includes {report['reopen_events']:,} recorded reopen events.",
            f"Evidence matched the planted cause in {evidence['matched_cause']:,} of {evidence['rows']:,} stratified held-out complaints. All {evidence['verified_spans']:,} emitted evidence spans re-sliced from the redacted source. Some planted cases contain abbreviated text with limited causal evidence.",
            f"Closure assessment covered {closures['assessed']:,} remarks in {closures['clusters']:,} clusters. The generic flag achieved {closures['generic']['precision']:.1%} precision and {closures['generic']['recall']:.1%} recall against synthetic unverified closures.",
            f"The warmed Complaint Lab averaged {latency['mean_ms']:.1f} ms over {latency['samples']} complaints, with a {latency['p95_ms']:.1f} ms p95. The archive check found zero surviving values across {report['planted_identifiers_checked']:,} planted spans.",
            "",
            "## Grounded summaries",
            "",
            *(f"- {summary['text']}" for summary in report["summaries"]),
            "",
            "## Scope",
            "",
            "Links and cause cues are suggestions for review. The candidate hotspot key identifies a service and synthetic location. Hotspot scoring follows in the analytics phase. Speech-to-text is designed, consented-only, not enabled.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("small", "full"), default="full")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Require held-out support, verified spans and summaries, and the warm mean latency target.",
    )
    parser.add_argument(
        "--ensure-taxonomy",
        action="store_true",
        help="Fit the Phase 3 models when their artifacts are absent.",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        location = phase3_artifacts() if args.size == "full" else phase3_artifacts() / args.size
        if args.ensure_taxonomy and not all(
            (location / name).is_file() for name in (FALLBACK_FILE, "classification_report.json")
        ):
            from backend.eval.classification import run as fit_taxonomy

            fit_taxonomy(args.size, char_only=False, update_card=args.size == "full")
        report = run(args.size)
    pairs = report["pair_metrics"][report["pair_method"]]
    for relation, values in pairs.items():
        print(
            f"{relation.capitalize()} held-out precision {values['precision']:.1%}, recall {values['recall']:.1%}."
        )
    for relation, values in report["archive_retrieval"].items():
        print(
            f"{relation.capitalize()} archive replay precision {values['precision']:.1%}, recall {values['recall']:.1%}."
        )
    print(
        f"Complaint Lab warm mean {report['latency']['mean_ms']:.1f} ms, p95 {report['latency']['p95_ms']:.1f} ms."
    )
    passed = (
        all(row["support"] and row["true_positive"] for row in pairs.values())
        and all(
            row["support"] and row["true_positive"] for row in report["archive_retrieval"].values()
        )
        and report["evidence"]["verified_spans"] > 0
        and bool(report["summaries"])
        and report["latency"]["mean_ms"] < 300
    )
    print(f"Linking checks {'passed' if passed else 'failed'}.")
    return int(args.check and not passed)


if __name__ == "__main__":
    raise SystemExit(main())
