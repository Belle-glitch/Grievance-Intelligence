"""Measure Phase 5 predictions against synthetic truth outside runtime inference."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from math import log

from backend.analytics.causes import (
    EvidenceBundle,
    cause_probabilities,
    fit_cause_temperature,
    rank_causes,
)
from backend.analytics.closure_queue import ReviewItem
from backend.analytics.hotspots import Hotspot
from backend.analytics.trends import TrendAlert

_HOTSPOT_RECALL_TARGET = 0.85
_CAUSE_TOP_2_TARGET = 0.75
_ALERT_LEAD_DAYS_TARGET = 14
_DETECTION_STATUS = {
    (True, True): "both",
    (True, False): "weekly_only",
    (False, True): "monthly_only",
    (False, False): "neither",
}


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _binary_metrics(expected: int, predicted: int, true_positive: int) -> dict:
    return {
        "expected": expected,
        "predicted": predicted,
        "true_positive": true_positive,
        "false_positive": predicted - true_positive,
        "false_negative": expected - true_positive,
        "precision": _ratio(true_positive, predicted),
        "recall": _ratio(true_positive, expected),
    }


def _target(row: Mapping) -> dict:
    return {
        "planted_id": row["hotspot_id"],
        "service": row["service"],
        "location_key": row["location"],
        "start_week": int(row["start_week"]),
        "end_week": int(row["end_week"]),
    }


def _period_overlap(item: Hotspot, target: Mapping) -> int:
    return (
        min(item.end_week, int(target["end_week"]))
        - max(item.start_week, int(target["start_week"]))
        + 1
    )


def _location_evaluation(rows: list[dict], ranked_locations: Mapping) -> dict:
    details = []
    for row in rows:
        candidate = ranked_locations.get((row["service"], row["location"]))
        rank, item = candidate if candidate else (None, None)
        details.append(
            {
                **_target(row),
                "rank": rank,
                "hotspot_id": item.id if item else None,
                "severity": item.severity if item else None,
            }
        )
    selected = sum(item["rank"] is not None for item in details)
    rejected = len(details) - selected
    return {
        "total": len(details),
        "selected": selected,
        "rejected": rejected,
        "rejection_rate": _ratio(rejected, len(details)),
        "majority_rejected": rejected > selected,
        "by_location": details,
    }


def _calibrate(examples: list[tuple[str, EvidenceBundle, str, str]]) -> tuple[dict, float]:
    locations = sorted({location for location, _, _, _ in examples})
    published = fit_cause_temperature([(bundle, label) for _, bundle, label, _ in examples])
    bins = defaultdict(list)
    log_losses = []
    brier_scores = []
    for held_out in locations:
        fitted = fit_cause_temperature(
            [(bundle, label) for location, bundle, label, _ in examples if location != held_out]
        )
        for location, bundle, label, top in examples:
            if location != held_out:
                continue
            probabilities = cause_probabilities(bundle, fitted)
            confidence = probabilities[top]
            bins[min(9, int(confidence * 10))].append((top == label, confidence))
            log_losses.append(-log(probabilities[label]))
            brier_scores.append(
                sum(
                    (probability - (code == label)) ** 2
                    for code, probability in probabilities.items()
                )
            )
    count = len(examples)
    ece = (
        sum(abs(sum(right - confidence for right, confidence in group)) for group in bins.values())
        / count
        if count
        else None
    )
    return {
        "method": "leave-one-location-out",
        "samples": count,
        "locations": len(locations),
        "multiclass_brier": sum(brier_scores) / count if count else None,
        "log_loss": sum(log_losses) / count if count else None,
        "ece": ece,
        "temperature": published,
    }, published


def evaluate_hotspots(
    hotspots: Sequence[Hotspot],
    bundles: Mapping[str, EvidenceBundle],
    truth: Sequence[dict],
) -> tuple[dict, float]:
    """Evaluate scope and overlapping weeks, with one match per planted positive.

    Cause coverage uses every labeled positive as the denominator. Decoys and
    controls show their strongest selected rank anywhere in the observed history.
    """
    active = [row for row in truth if row["kind"] in {"hotspot", "emerging"}]
    possible = defaultdict(list)
    for row in active:
        possible[row["service"], row["location"]].append(row)

    matched = {}
    ranked_locations = {}
    for rank, item in enumerate(
        sorted(hotspots, key=lambda hotspot: (-hotspot.severity, hotspot.id)), 1
    ):
        scope = item.service, item.location_key
        ranked_locations.setdefault(scope, (rank, item))
        candidates = [
            row
            for row in possible.get(scope, ())
            if row["hotspot_id"] not in matched and _period_overlap(item, row) > 0
        ]
        if candidates:
            target = max(
                candidates, key=lambda row: (_period_overlap(item, row), row["hotspot_id"])
            )
            matched[target["hotspot_id"]] = rank, item

    hotspot_metrics = _binary_metrics(len(active), len(hotspots), len(matched))
    hotspot_rows = []
    cause_rows = []
    calibration = []
    for row in active:
        candidate = matched.get(row["hotspot_id"])
        rank, item = candidate if candidate else (None, None)
        description = {
            **_target(row),
            "hotspot_id": item.id if item else None,
            "rank": rank,
        }
        hotspot_rows.append(description)
        expected = row.get("true_cause_code")
        if not expected:
            continue
        bundle = bundles.get(item.id) if item else None
        findings = [value.cause_code for value in rank_causes(bundle)] if bundle is not None else []
        cause_rows.append({**description, "expected_cause": expected, "predicted_causes": findings})
        if bundle is not None and findings:
            calibration.append((row["location"], bundle, expected, findings[0]))

    top_1 = sum(row["expected_cause"] in row["predicted_causes"][:1] for row in cause_rows)
    top_2 = sum(row["expected_cause"] in row["predicted_causes"] for row in cause_rows)
    top_2_accuracy = _ratio(top_2, len(cause_rows))
    confidence, temperature = _calibrate(calibration)
    return {
        "hotspots": {
            **hotspot_metrics,
            "recall_target": _HOTSPOT_RECALL_TARGET,
            "target_met": hotspot_metrics["recall"] >= _HOTSPOT_RECALL_TARGET,
            "by_target": hotspot_rows,
        },
        "causes": {
            "targets": len(cause_rows),
            "matched_targets": len(calibration),
            "top_1_hits": top_1,
            "top_2_hits": top_2,
            "top_1_accuracy": _ratio(top_1, len(cause_rows)),
            "top_2_accuracy": top_2_accuracy,
            "top_2_target": _CAUSE_TOP_2_TARGET,
            "target_met": top_2_accuracy >= _CAUSE_TOP_2_TARGET,
            "by_target": cause_rows,
        },
        "decoys": _location_evaluation(
            [row for row in truth if row["kind"] == "decoy"], ranked_locations
        ),
        "controls": _location_evaluation(
            [row for row in truth if row["kind"] == "control"], ranked_locations
        ),
        "confidence": confidence,
    }, temperature


def evaluate_closures(reviews: Sequence[ReviewItem], truth_by_id: Mapping[str, str | None]) -> dict:
    """Count synthetic unverified closures as positives and leave unlabeled reviews unscored."""
    known = {complaint_id for complaint_id, label in truth_by_id.items() if label}
    unverified = {
        complaint_id for complaint_id, label in truth_by_id.items() if label == "unverified"
    }
    reviewed = {item.complaint_id for item in reviews}
    flagged = {item.complaint_id for item in reviews if item.flagged}
    return {
        **_binary_metrics(len(unverified), len(flagged & known), len(flagged & unverified)),
        "reviewed": len(reviewed),
        "labeled_reviews": len(reviewed & known),
        "unlabeled_flagged": len(flagged - known),
    }


def _first_signal(alerts: Sequence[TrendAlert], target: Mapping) -> TrendAlert | None:
    return min(
        (
            alert
            for alert in alerts
            if alert.service == target["service"]
            and alert.week >= target["start_week"]
            and (
                alert.location_key == target["location_key"]
                or target["location_key"] in alert.member_locations
            )
        ),
        key=lambda alert: (alert.week, alert.detected_on or "9999-12-31", alert.id),
        default=None,
    )


def evaluate_alerts(
    weekly: Sequence[TrendAlert],
    monthly: Sequence[TrendAlert],
    truth: Sequence[dict],
    *,
    start_date: str | date | None = None,
) -> dict:
    """Compare the first matching weekly and monthly reports after each emerging issue starts."""
    anchor = date.fromisoformat(start_date) if isinstance(start_date, str) else start_date
    comparisons = []
    for row in truth:
        if row["kind"] != "emerging":
            continue
        target = _target(row)
        first_weekly = _first_signal(weekly, target)
        first_monthly = _first_signal(monthly, target)
        observed_weekly = first_weekly.detected_on if first_weekly else None
        observed_monthly = first_monthly.detected_on if first_monthly else None
        weekly_date = date.fromisoformat(observed_weekly) if observed_weekly else None
        monthly_date = date.fromisoformat(observed_monthly) if observed_monthly else None
        planted_start = anchor + timedelta(weeks=target["start_week"] - 1) if anchor else None
        lead = (monthly_date - weekly_date).days if weekly_date and monthly_date else None
        status = _DETECTION_STATUS[first_weekly is not None, first_monthly is not None]
        comparisons.append(
            {
                **target,
                "planted_start_date": planted_start.isoformat() if planted_start else None,
                "weekly_week": first_weekly.week if first_weekly else None,
                "weekly_detected_on": observed_weekly,
                "weekly_delay_days": (weekly_date - planted_start).days
                if weekly_date and planted_start
                else None,
                "monthly_week": first_monthly.week if first_monthly else None,
                "monthly_detected_on": observed_monthly,
                "monthly_delay_days": (monthly_date - planted_start).days
                if monthly_date and planted_start
                else None,
                "lead_days": lead,
                "lead_weeks": lead / 7 if lead is not None else None,
                "status": status,
                "meets_target": lead is not None and lead >= _ALERT_LEAD_DAYS_TARGET,
            }
        )
    early = sum(row["meets_target"] for row in comparisons)
    return {
        "issues": len(comparisons),
        "caught_weekly": sum(row["weekly_week"] is not None for row in comparisons),
        "caught_monthly": sum(row["monthly_week"] is not None for row in comparisons),
        "caught_two_weeks_early": early,
        "lead_target_days": _ALERT_LEAD_DAYS_TARGET,
        "target_met": bool(comparisons) and early == len(comparisons),
        "by_issue": comparisons,
    }
