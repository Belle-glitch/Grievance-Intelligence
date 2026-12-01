"""Export actual model and analytics results for the offline DEMO-LITE page."""

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from hashlib import file_digest
from math import isclose
from pathlib import Path
from statistics import mean, variance

import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
IST = timezone(timedelta(hours=5, minutes=30))
DATA_BLOCK = re.compile(r'(<script id="demo-data" type="application/json">)[\s\S]*?(</script>)')
WARMUP_WEEKS = 6
SAMPLES = (
    (
        "Hindi · Handpump supply and redaction",
        "hi",
        "हैंडपंप से एक बूंद भी नहीं आ रही है। मिस्त्री ने बताया कि स्टोर में पुर्जे खत्म हैं। "
        "मेरा नाम लुमावती तालमेक है। फोन ००००००१२३४।",
    ),
    (
        "Hindi · Tanker schedule",
        "hi",
        "मोहल्ले में टैंकर नहीं आया। टैंकर का समय बदल गया लेकिन नई सूचना मोहल्ले तक नहीं पहुंची।",
    ),
    (
        "Hinglish · Repeat pipe leak",
        "hinglish",
        "Pipeline ke joint se paani leak ho raha hai. Pichle hafte phir se clamp laga diya, "
        "lekin ab paani sadak par beh raha hai.",
    ),
    (
        "Hinglish · Billing transfers",
        "hinglish",
        "Mera paani ka bill galat hai. Complaint ko idhar udhar transfer karte rahe, "
        "kisi desk ne zimmedari nahi li.",
    ),
    (
        "English · Water quality and closure",
        "en",
        "Tap water has a foul smell. The ticket was marked fixed without verification, "
        "and the smell remains.",
    ),
    (
        "English · Streetlight outage",
        "en",
        "The street light outside our lane stays off after dark. The contractor has not been paid "
        "and no repair crew has returned.",
    ),
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_digest(path: Path, expected: str) -> None:
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"The checked snapshot file changed: {path.name}.")


def event_date(epoch: int) -> date:
    return datetime.fromtimestamp(epoch / 1000, IST).date()


def event_week(epoch: int, start: date) -> int:
    return 1 + (event_date(epoch) - start).days // 7


def add_timelines(rows: list[dict], cases: list[dict], start: date) -> None:
    periods = {
        (case["hotspot"]["service"], case["hotspot"]["location_key"]): case for case in cases
    }
    counters = defaultdict(Counter)
    for row in rows:
        scope = row["service"], row["location_key"]
        if scope not in periods:
            continue
        for column, label in (
            ("created_at", "complaints"),
            ("first_closed_at", "closures"),
            ("reopened_at", "reopens"),
        ):
            if (epoch := row[column]) is not None:
                counters[scope][event_week(epoch, start), label] += 1
    for scope, case in periods.items():
        hot = case["hotspot"]
        counter = counters[scope]
        case["timeline"] = [
            {
                "week": week,
                **{key: counter[week, key] for key in ("complaints", "closures", "reopens")},
            }
            for week in range(hot["start_week"], hot["end_week"] + 1)
        ]
        if sum(period["complaints"] for period in case["timeline"]) != hot["complaint_count"]:
            raise ValueError(f"The complaint timeline disagrees with {hot['id']}.")


def weekly_series(dates: list[date], start: date, end: date, signal: dict) -> list[dict]:
    from backend.analytics.trends import _ALPHA, _BASELINE_ALPHA, _observe

    weeks = ((end - start).days + 1) // 7
    counts = Counter(1 + (day - start).days // 7 for day in dates if start <= day <= end)
    warmup = [counts[week] / 7 for week in range(1, WARMUP_WEEKS + 1)]
    expected_rate = smoothed_rate = mean(warmup)
    variance_per_day = variance(warmup) * 7
    series = []
    for week in range(1, weeks + 1):
        last_day = start + timedelta(days=week * 7 - 1)
        count = counts[week]
        measured = {"week": week, "date": last_day.isoformat(), "count": count}
        if week <= WARMUP_WEEKS:
            series.append({**measured, "ewma": None, "upper": None, "expected": None})
            continue
        prior = (1 - _ALPHA) * smoothed_rate
        smoothed_rate = prior + _ALPHA * count / 7
        observation = _observe(count, 7, expected_rate, variance_per_day, smoothed_rate)
        if week == signal["week"]:
            detected = date.fromisoformat(signal["detected_on"])
            exposure = signal["exposure_days"]
            first_day = last_day - timedelta(days=6)
            observed_count = sum(first_day <= day <= detected for day in dates)
            partial = _observe(
                observed_count,
                exposure,
                expected_rate,
                variance_per_day,
                prior + _ALPHA * observed_count / exposure,
            )
            if observed_count != signal["count"] or not all(
                isclose(getattr(partial, field), signal[key], rel_tol=1e-9, abs_tol=1e-9)
                for field, key in (
                    ("upper", "ewma_upper"),
                    ("smoothed", "ewma"),
                    ("expected", "expected"),
                )
            ):
                raise ValueError("The chart could not reproduce the stored Phase 5 alert.")
        series.append(
            {
                **measured,
                "ewma": observation.smoothed,
                "upper": observation.upper,
                "expected": observation.expected,
            }
        )
        residual = count - observation.expected
        clipped = max(-3 * observation.sigma, min(3 * observation.sigma, residual))
        expected_rate = max(0.0, (observation.expected + _BASELINE_ALPHA * clipped) / 7)
        variance_per_day = (
            1 - _BASELINE_ALPHA
        ) * variance_per_day + _BASELINE_ALPHA * clipped**2 / 7
    return series


def emerging_issues(
    report: dict, alerts: dict, rows: list[dict], start: date, end: date
) -> list[dict]:
    def selected(records: list[dict], issue: dict, detected_on: str) -> dict:
        return next(
            event
            for event in records
            if event["detected_on"] == detected_on
            and event["service"] == issue["service"]
            and issue["location_key"] in (event["location_key"], *event["member_locations"])
        )

    result = []
    for record in report["alerts"]["by_issue"]:
        if record["weekly_detected_on"] is None or record["monthly_detected_on"] is None:
            continue
        weekly = selected(alerts["weekly"], record, record["weekly_detected_on"])
        monthly = selected(alerts["monthly_baseline"], record, record["monthly_detected_on"])
        lead_days = (
            date.fromisoformat(monthly["detected_on"]) - date.fromisoformat(weekly["detected_on"])
        ).days
        if lead_days != record["lead_days"]:
            raise ValueError("The alert dates disagree with the reported comparison.")
        dates = [
            event_date(row["created_at"])
            for row in rows
            if row["service"] == record["service"] and row["location_key"] == record["location_key"]
        ]
        result.append(
            {
                "issue": {**record, "lead_days": lead_days},
                "weekly_alert": weekly,
                "monthly_alert": monthly,
                "series": weekly_series(dates, start, end, weekly),
            }
        )
    return result


def matched_impact(manifest: dict, scenario_file: Path) -> list[dict]:
    with scenario_file.open(encoding="utf-8", newline="") as source:
        scenarios = {row["hotspot_id"]: row for row in csv.DictReader(source)}

    def rate(period: dict) -> dict:
        reports, repeated = period["reports"], period["repeat_reports"]
        if not 0 < reports or not 0 <= repeated <= reports:
            raise ValueError("The matched-control outcome has an invalid denominator or count.")
        return {"reports": reports, "repeat_reports": repeated, "rate": repeated / reports}

    result = []
    for effect in manifest["intervention_counts"]:
        scenario = scenarios[effect["hotspot_id"]]
        periods = effect["periods"]
        treated = {key: rate(periods[f"treated_{key}"]) for key in ("pre", "post")}
        control = {key: rate(periods[f"control_{key}"]) for key in ("pre", "post")}
        delta = (treated["post"]["rate"] - treated["pre"]["rate"]) - (
            control["post"]["rate"] - control["pre"]["rate"]
        )
        result.append(
            {
                "hotspot_id": effect["hotspot_id"],
                "service": scenario["service"],
                "location_key": scenario["location"],
                "control_location_key": scenario["matched_control_location"],
                "intervention_week": effect["intervention_week"],
                "start_week": int(scenario["start_week"]),
                "end_week": int(scenario["end_week"]),
                "treated": treated,
                "control": control,
                "difference_in_differences": delta,
            }
        )
    return result


def lab_samples() -> list[dict]:
    from backend.nlp.hygiene import LANGUAGE_MODEL_FILENAME, phase2_artifacts
    from backend.nlp.language import LanguageModel
    from backend.nlp.pipeline import analyze_complaint, load_lab_index

    index = load_lab_index()
    path = phase2_artifacts() / LANGUAGE_MODEL_FILENAME
    model = LanguageModel.from_dict(read_json(path)) if path.is_file() else None
    if index is None:
        raise ValueError("The Complaint Lab archive is missing. Run make eval-nlp first.")
    result = []
    for title, expected_style, text in SAMPLES:
        analysis = analyze_complaint(text, index=index, model=model, limit=0)
        prepared = analysis.text
        taxonomy = analysis.taxonomy
        tags = list(dict.fromkeys(span.kind for span in prepared.redaction_spans))
        if prepared.language_style != expected_style or taxonomy is None:
            raise ValueError(
                f"The fitted pipeline did not produce the expected demo result for {title}."
            )
        if not result and (
            not {"PERSON", "PHONE"} <= set(tags)
            or "लुमावती" in prepared.redacted_text
            or "००००००१२३४" in prepared.redacted_text
        ):
            raise ValueError("The demo sample must redact both fictional identifiers.")
        result.append(
            {
                "title": title,
                "language_style": prepared.language_style,
                "redacted_text": prepared.redacted_text,
                "redaction_tags": tags,
                "category": taxonomy.label,
                "confidence": taxonomy.confidence,
                "cause_evidence": [asdict(cause) for cause in analysis.cause_evidence],
            }
        )
    return result


def build_data() -> dict:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    processed = ROOT / config["paths"]["processed"]
    raw = ROOT / config["paths"]["raw"] / "full"
    manifest = read_json(raw / "manifest.json")
    scenario = raw / "ground_truth_hotspots.csv"
    check_digest(scenario, manifest["sha256"][scenario.name])
    archive = processed / "phase4" / "archive.parquet"
    index = read_json(archive.parent / "index.json")
    check_digest(archive, index["sha256"][archive.name])
    rows = pq.read_table(
        archive,
        columns=[
            "service",
            "location_key",
            "created_at",
            "first_closed_at",
            "reopened_at",
        ],
    ).to_pylist()
    analytics = processed / "phase5"
    report = read_json(analytics / "analytics_report.json")
    cases = read_json(analytics / "case_files.json")["cases"]
    if (
        manifest["synthetic"] is not True
        or len(rows) != report["complaints"]
        or len(cases) != report["hotspots"]["predicted"]
    ):
        raise ValueError(
            "The Phase 4 and Phase 5 artifacts must use the same full synthetic snapshot."
        )
    start = date.fromisoformat(manifest["date_range_ist"]["start"])
    end = date.fromisoformat(manifest["date_range_ist"]["end"])
    add_timelines(rows, cases, start)
    latest_week = max(event_week(row["created_at"], start) for row in rows)
    recurrence = report["repeat_inputs"]["recurrence_reports"]
    print("Running the local Complaint Lab pipeline for six samples.", flush=True)
    return {
        "snapshot": {
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "complaints": report["complaints"],
            "model_version": report["model_version"],
        },
        "kpis": {
            "repeat_rate": recurrence / report["complaints"],
            "recurrence_reports": recurrence,
            "open_hotspots": sum(latest_week in case["hotspot"]["active_weeks"] for case in cases),
            "emerging_alerts": report["alerts"]["caught_weekly"],
            "recommendations_awaiting": sum(bool(case["recommendations"]) for case in cases),
        },
        "cases": cases,
        "emerging": emerging_issues(report, read_json(analytics / "alerts.json"), rows, start, end),
        "samples": lab_samples(),
        "impact": matched_impact(manifest, scenario),
        "evaluation": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--data-only", action="store_true", help="Write data.json without updating HTML."
    )
    group.add_argument(
        "--embed-only", action="store_true", help="Embed the previously exported snapshot."
    )
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    DEMO.mkdir(exist_ok=True)
    data_path = DEMO / "data.json"
    html_path = DEMO / "index.html"
    html = None if args.data_only else html_path.read_text(encoding="utf-8")
    if html is not None and len(DATA_BLOCK.findall(html)) != 1:
        parser.error(
            "index.html must contain exactly one demo-data script of type application/json."
        )
    if args.embed_only:
        document = data_path.read_text(encoding="utf-8").strip()
    else:
        # Prevent HTML parser delimiters from being interpreted inside the embedded copy.
        document = json.dumps(
            build_data(), ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        document = document.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
        data_path.write_text(document + "\n", encoding="utf-8", newline="\n")
    if html is not None:
        embedded = DATA_BLOCK.sub(lambda match: f"{match[1]}\n{document}\n{match[2]}", html)
        html_path.write_text(embedded, encoding="utf-8", newline="\n")
    print(f"Demo snapshot {'embedded' if html is not None else 'exported'}.")


if __name__ == "__main__":
    main()
