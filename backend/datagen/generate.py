"""Build the Phase 1 synthetic complaint corpus from the project seed."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import TemporaryDirectory

import yaml

from backend.datagen.artifacts import (
    COMPLAINTS,
    HOTSPOT_COLUMNS,
    PAIR_COLUMNS,
    PII_COLUMNS,
    TRANSFERS,
    file_hashes,
    write_csv,
    write_json,
    write_parquet,
)
from backend.datagen.geography import Cell, geojson, make_cells
from backend.datagen.patterns import (
    DEFAULT_PROFILE,
    Pattern,
    Profile,
    load_patterns,
    simulate_lifecycle,
)
from backend.datagen.pii import plant_identifiers
from backend.datagen.text import Service, TextCatalog, load_catalog, render_text

ROOT = Path(__file__).resolve().parents[2]
IST = timezone(timedelta(hours=5, minutes=30))
HOURS = tuple(range(24))
HOUR_WEIGHTS = (1, 1, 1, 1, 1, 2, 4, 7, 10, 12, 11, 10, 9, 8, 8, 9, 10, 12, 12, 9, 7, 5, 3, 2)


@dataclass(frozen=True, slots=True)
class ScheduledReport:
    created_at: datetime
    week: int
    cell: Cell
    service: str
    pattern: Pattern | None
    profile: Profile


@dataclass(frozen=True, slots=True)
class PriorReport:
    id: str
    created_at: datetime
    issue_type: str
    asset_id: str
    incident_id: str
    first_closed_at: datetime | None
    closed_at: datetime | None
    reopened_at: datetime | None


def _schedule(
    rng: Random,
    config: dict,
    size: int,
    start: date,
    end: date,
    cells: list[Cell],
    services: dict[str, Service],
    patterns: tuple[Pattern, ...],
) -> list[ScheduledReport]:
    settings = config["datagen"]
    dates = [start + timedelta(days=number) for number in range((end - start).days + 1)]
    weeks = [dates[offset : offset + 7] for offset in range(0, len(dates), 7)]
    active = {
        (pattern.location, pattern.service, week): pattern
        for pattern in patterns
        for week in range(pattern.start_week, pattern.end_week + 1)
    }
    slots = []
    weights = []
    calendars = {}
    for week, days in enumerate(weeks, start=1):
        for service, spec in services.items():
            day_weights = [settings["weekday_weights"][day.weekday()] for day in days]
            if spec.dept == "public_health_engineering":
                day_weights = [
                    weight * settings["water_month_weights"][day.month - 1]
                    for day, weight in zip(days, day_weights, strict=True)
                ]
            calendars[week, service] = (days, day_weights)
            baseline = settings["service_weights"][service] * sum(day_weights)
            for cell in cells:
                pattern = active.get((cell.ward_cell, service, week))
                slots.append((week, service, cell, pattern))
                weights.append(baseline * (pattern.volume_weight(week) if pattern else 1))

    counts = Counter(rng.choices(range(len(slots)), weights=weights, k=size))
    scheduled = []
    for index, count in sorted(counts.items()):
        week, service, cell, pattern = slots[index]
        profile = pattern.profile(week) if pattern else DEFAULT_PROFILE
        days, day_weights = calendars[week, service]
        for day in rng.choices(days, weights=day_weights, k=count):
            hour = (
                rng.randrange(17, 22)
                if profile.evening_only
                else rng.choices(HOURS, HOUR_WEIGHTS)[0]
            )
            clock = time(hour, rng.randrange(60), rng.randrange(60))
            scheduled.append(
                ScheduledReport(
                    datetime.combine(day, clock, IST), week, cell, service, pattern, profile
                )
            )
    return sorted(scheduled, key=lambda report: report.created_at)


def _find_parent(
    rng: Random, report: ScheduledReport, history: deque[PriorReport]
) -> tuple[str, PriorReport | None]:
    roll = rng.random()
    profile = report.profile
    created_at = report.created_at
    if roll < profile.repeat_probability:
        minimum, maximum = map(lambda days: timedelta(days=days), profile.repeat_delay_days)
        candidates = []
        for previous in history:
            if previous.first_closed_at is None:
                continue
            closed = previous.first_closed_at
            if previous.reopened_at is not None and previous.reopened_at <= created_at:
                closed = previous.closed_at
            if closed is not None and minimum <= created_at - closed <= maximum:
                candidates.append(previous)
        if candidates:
            return "repeat", rng.choice(candidates)
    elif roll < profile.repeat_probability + profile.duplicate_probability:
        candidates = [
            previous
            for previous in history
            if timedelta() < created_at - previous.created_at <= timedelta(days=4)
            and (previous.first_closed_at is None or created_at < previous.first_closed_at)
        ]
        if candidates:
            return "duplicate", rng.choice(candidates)
    return "initial", None


def _pair(earlier: str, later: str, relation: str) -> dict:
    return {
        "complaint_id_a": earlier,
        "complaint_id_b": later,
        "label": int(relation == "duplicate"),
        "relation": relation,
    }


def _render_reports(
    rng: Random,
    config: dict,
    size: str,
    scheduled: list[ScheduledReport],
    cutoff: datetime,
    catalog: TextCatalog,
) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict]]:
    settings = config["datagen"]
    languages = settings["language_weights"]
    channels = settings["channel_weights"]
    reports = []
    transfers = []
    duplicate_pairs = []
    repeat_pairs = []
    pii_records = []
    known_reports: dict[tuple[str, str], deque[PriorReport]] = defaultdict(
        lambda: deque(maxlen=512)
    )
    pii_count = round(settings["planted_pii_rate"] * len(scheduled))
    pii_positions = set(rng.sample(range(1, len(scheduled) + 1), k=pii_count))

    for sequence, report in enumerate(scheduled, start=1):
        complaint_id = f"SYN-{size[0].upper()}-{sequence:06d}"
        cell = report.cell
        service = catalog.services[report.service]
        location_key = cell.ward_cell
        history = known_reports[location_key, report.service]
        kind, parent = _find_parent(rng, report, history)
        if parent is not None:
            asset_id = parent.asset_id
            issue = parent.issue_type
        else:
            asset_id = f"{location_key}/{report.service}/{rng.randrange(1, 9):02d}"
            issue = rng.choice(tuple(service.issues))
        incident_id = parent.incident_id if kind == "duplicate" else complaint_id
        lang = rng.choices(tuple(languages), tuple(languages.values()))[0]
        channel = rng.choices(tuple(channels), tuple(channels.values()))[0]
        state = simulate_lifecycle(rng, report.created_at, report.profile, lang, cutoff)
        rendered = render_text(
            rng,
            catalog,
            service=report.service,
            lang_style=lang,
            issue_type=issue,
            cause_code=report.profile.evidence_code,
            location=cell.block_hi if lang == "hi" else cell.block,
            channel=channel,
        )
        text = rendered.text
        if sequence in pii_positions:
            text, planted = plant_identifiers(rng, complaint_id, sequence, text, lang)
            pii_records.extend(planted)
        reports.append(
            {
                "id": complaint_id,
                "created_at": report.created_at,
                "assigned_at": state.assigned_at,
                "first_response_at": state.first_response_at,
                "district": cell.district,
                "block": cell.block,
                "ward_cell": cell.ward_cell,
                "dept": service.dept,
                "service": report.service,
                "issue_type": issue,
                "channel": channel,
                "lang_style": lang,
                "text_raw": text,
                "template_id": rendered.template_id,
                "split": rendered.split,
                "noise_types": rendered.noise_types,
                "has_planted_pii": sequence in pii_positions,
                "status": state.status,
                "first_closed_at": state.first_closed_at,
                "closed_at": state.closed_at,
                "closure_remark_raw": state.closure_remark,
                "closure_quality": state.closure_quality,
                "reopened_at": state.reopened_at,
                "reopened_flag": state.reopened_flag,
                "reopen_count": state.reopen_count,
                "transfer_count": state.transfer_count,
                "week": report.week,
                "location_key": location_key,
                "asset_id": asset_id,
                "incident_id": incident_id,
                "report_kind": kind,
                "prior_complaint_id": parent.id if parent else None,
                "hotspot_id": report.pattern.hotspot_id if report.pattern else None,
            }
        )
        for index, event in enumerate(state.transfer_events, start=1):
            transfers.append(
                {
                    "complaint_id": complaint_id,
                    "transfer_index": index,
                    "transferred_at": event.transferred_at,
                    "from_unit": event.from_unit,
                    "to_unit": event.to_unit,
                }
            )
        if parent is not None:
            duplicate_pairs.append(_pair(parent.id, complaint_id, kind))
            if kind == "repeat":
                repeat_pairs.append({**duplicate_pairs[-1], "label": 1})
        elif rng.random() < 0.16:
            near = next(
                (
                    previous
                    for previous in history
                    if previous.asset_id != asset_id
                    and previous.issue_type == issue
                    and timedelta() < report.created_at - previous.created_at <= timedelta(days=3)
                ),
                None,
            )
            if near is not None:
                duplicate_pairs.append(_pair(near.id, complaint_id, "independent"))
        if kind != "duplicate":
            history.appendleft(
                PriorReport(
                    complaint_id,
                    report.created_at,
                    issue,
                    asset_id,
                    incident_id,
                    state.first_closed_at,
                    state.closed_at,
                    state.reopened_at,
                )
            )
    return reports, transfers, duplicate_pairs, repeat_pairs, pii_records


def _intervention_counts(patterns: tuple[Pattern, ...], reports: list[dict]) -> list[dict]:
    counts = []
    for pattern in patterns:
        week = pattern.intervention_applied_week
        if week is None:
            continue
        by_period = {
            name: Counter()
            for name in ("treated_pre", "treated_post", "control_pre", "control_post")
        }
        areas = {pattern.location: "treated", pattern.matched_control_location: "control"}
        for row in reports:
            area = areas.get(row["ward_cell"])
            if area and row["service"] == pattern.service and pattern.contains_week(row["week"]):
                period = "pre" if row["week"] < week else "post"
                by_period[f"{area}_{period}"][row["report_kind"]] += 1
        counts.append(
            {
                "hotspot_id": pattern.hotspot_id,
                "intervention_week": week,
                "periods": {
                    name: {"reports": values.total(), "repeat_reports": values["repeat"]}
                    for name, values in by_period.items()
                },
            }
        )
    return counts


def generate(
    size: str, output: Path | None = None, config_path: Path = ROOT / "config.yaml"
) -> Path:
    """Write one corpus and return its directory. All inputs are local."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    settings = config["datagen"]
    start = date.fromisoformat(config["date_range"]["start"])
    end = date.fromisoformat(config["date_range"]["end"])
    if (end - start).days != 363:
        raise ValueError(
            "The synthetic scenario calendar must cover 52 weeks (364 inclusive days)."
        )
    catalog = load_catalog(config["seed"], settings["active_domains"])
    cells = make_cells(config["districts"], ROOT / "data/configs/locations.yaml")
    cell_ids = {cell.ward_cell for cell in cells}
    patterns = tuple(
        pattern
        for pattern in load_patterns()
        if pattern.location in cell_ids and pattern.service in catalog.services
    )
    if output is None:
        output = ROOT / config["paths"]["raw"] / size
    rng = Random(config["seed"])
    scheduled = _schedule(
        rng, config, settings["sizes"][size], start, end, cells, catalog.services, patterns
    )
    cutoff = datetime.combine(end, time.max, IST)
    reports, transfers, duplicates, repeats, pii = _render_reports(
        rng, config, size, scheduled, cutoff, catalog
    )
    manifest = {
        "schema_version": 1,
        "synthetic": True,
        "seed": config["seed"],
        "size": size,
        "date_range_ist": config["date_range"],
        "complaints": len(reports),
        "language_counts": Counter(row["lang_style"] for row in reports),
        "department_counts": Counter(row["dept"] for row in reports),
        "channel_counts": Counter(row["channel"] for row in reports),
        "status_counts": Counter(row["status"] for row in reports),
        "split_counts": Counter(row["split"] for row in reports),
        "noise_counts": Counter(
            mode for row in reports for mode in (row["noise_types"] or ["clean"])
        ),
        "templates": len({row["template_id"] for row in reports}),
        "rows_with_planted_pii": sum(row["has_planted_pii"] for row in reports),
        "planted_pii_spans": len(pii),
        "duplicate_pairs": sum(pair["label"] for pair in duplicates),
        "repeat_pairs": len(repeats),
        "transfer_events": len(transfers),
        "geo_cells": len(cells),
        "intervention_counts": _intervention_counts(patterns, reports),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".datagen-") as temporary:
        staged = Path(temporary)
        write_parquet(staged / "complaints.parquet", COMPLAINTS, reports)
        write_parquet(staged / "transfer_history.parquet", TRANSFERS, transfers)
        write_csv(
            staged / "ground_truth_hotspots.csv",
            HOTSPOT_COLUMNS,
            [pattern.truth_row() for pattern in patterns],
        )
        write_csv(staged / "duplicate_pairs.csv", PAIR_COLUMNS, duplicates)
        write_csv(staged / "repeat_pairs.csv", PAIR_COLUMNS, repeats)
        write_csv(staged / "planted_pii.csv", PII_COLUMNS, pii)
        write_json(staged / "grid_cells.geojson", geojson(cells))
        copyfile(ROOT / "data/fixtures/hard_set.csv", staged / "hard_set.csv")
        manifest["sha256"] = file_hashes(staged)
        write_json(staged / "manifest.json", manifest)
        output.mkdir(parents=True, exist_ok=True)
        for filename in (*manifest["sha256"], "manifest.json"):
            (staged / filename).replace(output / filename)
    return output
