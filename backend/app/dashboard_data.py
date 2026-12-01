"""Serve the already-scored synthetic snapshot without refitting any models."""

from datetime import date
from functools import cache, cached_property
from os import getenv
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from backend.datagen.geography import geojson, make_cells
from scripts.export_demo import add_timelines, event_date, matched_impact, read_json, weekly_series

from .db import REPO_ROOT

_EVENT_COLUMNS = ["service", "location_key", "created_at", "first_closed_at", "reopened_at"]
_CACHE_FILES = (
    "case_files.json",
    "analytics_report.json",
    "alerts.json",
    "closure_queue.parquet",
    "closure_summary.json",
)


def _headline(case: dict) -> str:
    hotspot = case["hotspot"]
    service = hotspot["service"].replace("_", " ").capitalize()
    place = hotspot["block"] or hotspot["location_key"]
    weeks = hotspot["end_week"] - hotspot["start_week"] + 1
    likely = case["likely_causes"][0]["label"]
    return (
        f"{service} complaints in {place} keep coming back. "
        f"There were {hotspot['complaint_count']:,} complaints in {weeks} weeks, "
        f"and {hotspot['reopen_count']:,} reopened. The likely cause is {likely.lower()}."
    )


def _summary(case: dict) -> dict:
    return {
        **case["hotspot"],
        "likely_cause": case["likely_causes"][0]["label"],
        "headline": _headline(case),
    }


class DashboardData:
    def __init__(self, root: Path, preferred_size: str = "full") -> None:
        config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
        processed = root / config["paths"]["processed"]
        phase5 = processed / "phase5"
        candidates = {"full": phase5, "small": phase5 / "small"}
        order = ("small", "full") if preferred_size == "small" else ("full", "small")
        size = next(
            (
                size
                for size in order
                if all((candidates[size] / file).is_file() for file in _CACHE_FILES)
            ),
            None,
        )
        self.source_size = size or "full"
        raw = root / config["paths"]["raw"] / self.source_size
        packaged = read_json(root / "demo" / "data.json")
        self._snapshot = packaged["snapshot"]
        self._report = packaged["evaluation"]
        self._emerging = packaged["emerging"]
        self._impact = packaged["impact"]
        self._phase5 = candidates[self.source_size]
        self._cached_outputs = size is not None
        self.cases = packaged["cases"]
        if self._cached_outputs:
            self.cases = read_json(self._phase5 / "case_files.json")["cases"]
            self._report = read_json(self._phase5 / "analytics_report.json")
            self._alerts = read_json(self._phase5 / "alerts.json")
            self._snapshot = {
                "start_date": config["date_range"]["start"],
                "end_date": config["date_range"]["end"],
                "complaints": self._report["complaints"],
                "model_version": self._report["model_version"],
            }
            phase4 = processed / "phase4"
            if size == "small":
                phase4 /= "small"
                self._impact = []
            self._fill_timelines(packaged, phase4 / "archive.parquet")
            manifest = raw / "manifest.json"
            scenarios = raw / "ground_truth_hotspots.csv"
            if manifest.is_file() and scenarios.is_file():
                self._impact = matched_impact(read_json(manifest), scenarios)
        else:
            self._alerts = {
                "weekly": [item["weekly_alert"] for item in self._emerging],
                "monthly_baseline": [item["monthly_alert"] for item in self._emerging],
            }
        self._case_by_id = {case["hotspot"]["id"]: case for case in self.cases}
        self.recommendation_ids = set()
        for hotspot_id, case in self._case_by_id.items():
            for recommendation in case["recommendations"]:
                recommendation_id = f"{hotspot_id}--{recommendation['intervention']['code']}"
                recommendation["id"] = recommendation_id
                self.recommendation_ids.add(recommendation_id)

        grid = raw / "grid_cells.geojson"
        geometry = (
            read_json(grid)
            if grid.is_file()
            else geojson(
                make_cells(config["districts"], root / "data" / "configs" / "locations.yaml")
            )
        )
        self._geometry = {feature["id"]: feature for feature in geometry["features"]}

    def _fill_timelines(self, packaged: dict, archive: Path) -> None:
        by_id = {case["hotspot"]["id"]: case for case in packaged["cases"]}
        same_snapshot = self._snapshot == packaged["snapshot"]
        for case in self.cases:
            previous = by_id.get(case["hotspot"]["id"])
            if same_snapshot and previous and previous["hotspot"] == case["hotspot"]:
                case["timeline"] = previous["timeline"]

        needs_timeline = [case for case in self.cases if "timeline" not in case]
        has_same_alerts = (
            same_snapshot and self._report["alerts"] == packaged["evaluation"]["alerts"]
        )
        start, end = (date.fromisoformat(self._snapshot[f"{key}_date"]) for key in ("start", "end"))
        rows = (
            pq.read_table(archive, columns=_EVENT_COLUMNS).to_pylist()
            if (needs_timeline or not has_same_alerts) and archive.is_file()
            else []
        )
        if needs_timeline and rows:
            add_timelines(rows, needs_timeline, start)
        if not has_same_alerts:
            self._emerging = self._emerging_records(rows, start, end)
        for case in needs_timeline:
            case.setdefault("timeline", [])

    def _emerging_records(self, rows: list[dict], start: date, end: date) -> list[dict]:
        def selected(source: str, issue: dict, detected_on: str | None) -> dict | None:
            return next(
                (
                    event
                    for event in self._alerts[source]
                    if event["detected_on"] == detected_on
                    and event["service"] == issue["service"]
                    and issue["location_key"] in (event["location_key"], *event["member_locations"])
                ),
                None,
            )

        records = []
        for issue in self._report["alerts"]["by_issue"]:
            weekly = selected("weekly", issue, issue["weekly_detected_on"])
            monthly = selected("monthly_baseline", issue, issue["monthly_detected_on"])
            dates = [
                event_date(row["created_at"])
                for row in rows
                if row["service"] == issue["service"]
                and row["location_key"] == issue["location_key"]
            ]
            records.append(
                {
                    "issue": issue,
                    "weekly_alert": weekly,
                    "monthly_alert": monthly,
                    "series": weekly_series(dates, start, end, weekly) if dates and weekly else [],
                }
            )
        return records

    def overview(self) -> dict:
        recurrence = self._report["repeat_inputs"]["recurrence_reports"]
        total = self._snapshot["complaints"]
        last_week = (
            date.fromisoformat(self._snapshot["end_date"])
            - date.fromisoformat(self._snapshot["start_date"])
        ).days // 7 + 1
        return {
            "headline": _headline(self.cases[0])
            if self.cases
            else "No recurring hotspots were found.",
            "counts": {
                "complaints": total,
                "recurrence_reports": recurrence,
                "repeat_rate": recurrence / total if total else None,
                "hotspots": len(self.cases),
                "open_hotspots": sum(
                    last_week in case["hotspot"]["active_weeks"] for case in self.cases
                ),
                "emerging_alerts": self._report["alerts"]["caught_weekly"],
                "recommendations_awaiting": sum(
                    bool(case["recommendations"]) for case in self.cases
                ),
            },
            "top_hotspots": [_summary(case) for case in self.cases[:3]],
            "snapshot": {**self._snapshot, "synthetic": True},
        }

    def hotspots(self, district: str | None = None, service: str | None = None) -> dict:
        summaries = [_summary(case) for case in self.cases]
        matching = [
            item
            for item in summaries
            if (district is None or item["district"].casefold() == district.casefold())
            and (service is None or item["service"].casefold() == service.casefold())
        ]
        features = []
        for item in matching:
            feature = self._geometry.get(item["location_key"])
            if feature is not None:
                features.append(
                    {
                        "type": "Feature",
                        "id": item["id"],
                        "geometry": feature["geometry"],
                        "properties": {
                            "hotspot_id": item["id"],
                            "location_key": item["location_key"],
                            "district": item["district"],
                            "service": item["service"],
                            "severity": item["severity"],
                            "likely_cause": item["likely_cause"],
                        },
                    }
                )
        return {
            "hotspots": matching,
            "geojson": {"type": "FeatureCollection", "features": features},
            "districts": sorted({item["district"] for item in summaries}),
            "services": sorted({item["service"] for item in summaries}),
        }

    def case_file(self, hotspot_id: str) -> dict | None:
        return self._case_by_id.get(hotspot_id)

    @property
    def snapshot_start_date(self) -> str:
        return self._snapshot["start_date"]

    def alerts(self) -> dict:
        return {
            **self._alerts,
            "emerging": self._emerging,
            "coverage": "complete" if self._cached_outputs else "packaged_snapshot",
        }

    @cached_property
    def _flagged_closures(self) -> pa.Table | None:
        path = self._phase5 / "closure_queue.parquet"
        if not self._cached_outputs or not path.is_file():
            return None
        columns = [
            "complaint_id",
            "service",
            "location_key",
            "closed_at",
            "score",
            "flagged",
            "components",
            "closure_hours",
            "peer_closure_median_hours",
            "remark_match",
            "match_method",
            "days_to_reopen",
            "days_to_related_report",
        ]
        return pq.read_table(path, columns=columns, filters=[("flagged", "=", True)])

    @cached_property
    def _closure_summary(self) -> list[dict]:
        path = self._phase5 / "closure_summary.json"
        return read_json(path)["groups"] if self._cached_outputs and path.is_file() else []

    def closure_queue(self, limit: int, offset: int) -> dict:
        flagged = self._flagged_closures
        totals = self._report["closures"]
        return {
            "items": flagged.slice(offset, limit).to_pylist() if flagged is not None else [],
            "total": flagged.num_rows if flagged is not None else totals["predicted"],
            "reviewed": totals["reviewed"],
            "limit": limit,
            "offset": offset,
            "summary": self._closure_summary,
            "available": flagged is not None,
        }

    def impact(self) -> dict:
        return {
            "comparisons": [
                {**comparison, "control_label": "no action taken"} for comparison in self._impact
            ],
            "description": (
                "Repeat rates before and after each simulated intervention, compared with a "
                "similar place with no action taken. The comparison describes the simulation."
            ),
        }

    def evaluation(self) -> dict:
        return {
            **self._report,
            "explanations": {
                "hotspot_precision": "The share of flagged places that matched planted hotspots.",
                "hotspot_recall": "The share of planted hotspots that the dashboard found.",
                "cause_top_2": "How often the planted explanation was among the first two suggestions.",
                "closure_precision": "The share of flagged closures that were planted as unverified.",
                "closure_recall": "The share of planted unverified closures that were flagged.",
                "lead_days": "Calendar days between the weekly warning and monthly report.",
            },
            "limitations": [
                "The complaint records, places, and interventions are synthetic.",
                "The detector also flagged matched controls.",
                "The closure queue missed many simulated unverified closures.",
            ],
        }


@cache
def dashboard_data() -> DashboardData:
    return DashboardData(REPO_ROOT, preferred_size=getenv("DASHBOARD_DATA_SIZE", "full"))
