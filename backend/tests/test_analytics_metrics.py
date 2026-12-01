from types import SimpleNamespace

import pytest

from backend.eval import analytics_metrics as metrics


def _truth(key, service, location, start, end, *, kind="hotspot", cause="X") -> dict:
    return {
        "hotspot_id": key,
        "kind": kind,
        "service": service,
        "location": location,
        "start_week": str(start),
        "end_week": str(end),
        "true_cause_code": cause if kind in {"hotspot", "emerging"} else "",
    }


def _hotspot(key, service, location, start, end, severity):
    return SimpleNamespace(
        id=key,
        service=service,
        location_key=location,
        start_week=start,
        end_week=end,
        severity=severity,
    )


def _signal(key, service, scope, members, week, detected):
    return SimpleNamespace(
        id=key,
        service=service,
        location_key=scope,
        member_locations=members,
        week=week,
        detected_on=detected,
    )


def test_hotspot_precision_and_cause_coverage_with_location_held_out(monkeypatch) -> None:
    cohorts = [
        _truth("H1", "handpump", "A", 5, 7),
        _truth("H2", "tanker", "A", 8, 9, cause="Y"),
        _truth("H3", "pipeline", "B", 5, 9, cause="Y"),
        _truth("H4", "street_lighting", "C", 15, 18),
        _truth("D1", "water_quality", "D", 5, 6, kind="decoy"),
        _truth("D2", "water_quality", "E", 1, 2, kind="decoy"),
        _truth("C1", "pipeline", "F", 5, 9, kind="control"),
    ]
    candidates = [
        _hotspot("A-water", "handpump", "A", 1, 5, 0.8),
        _hotspot("A-tanker", "tanker", "A", 8, 9, 0.7),
        _hotspot("B-pipe", "pipeline", "B", 6, 8, 0.6),
        _hotspot("C-after", "street_lighting", "C", 19, 20, 0.9),
        _hotspot("D-decoy", "water_quality", "D", 1, 2, 1.0),
        _hotspot("F-control", "pipeline", "F", 1, 2, 0.5),
    ]
    bundles = {"A-water": ("X", "Y"), "A-tanker": ("X", "Y"), "B-pipe": ("Y", "X")}
    fitted = []

    def fit(examples):
        fitted.append(examples)
        return 0.14

    monkeypatch.setattr(metrics, "fit_cause_temperature", fit)
    monkeypatch.setattr(
        metrics,
        "rank_causes",
        lambda ranks: tuple(SimpleNamespace(cause_code=label) for label in ranks),
    )
    monkeypatch.setattr(
        metrics, "cause_probabilities", lambda ranks, _temperature: dict(zip(ranks, (0.8, 0.2)))
    )

    result, published_temperature = metrics.evaluate_hotspots(candidates, bundles, cohorts)
    assert result["hotspots"]["precision"] == 0.5
    assert result["hotspots"]["recall"] == 0.75
    assert result["hotspots"]["by_target"][0]["hotspot_id"] == "A-water"
    assert result["hotspots"]["by_target"][3]["hotspot_id"] is None
    assert result["causes"]["top_1_accuracy"] == 0.5
    assert result["causes"]["top_2_accuracy"] == 0.75
    assert result["decoys"]["selected"] == 1
    assert result["decoys"]["by_location"][0]["rank"] == 1
    assert result["controls"]["selected"] == 1
    assert result["confidence"]["locations"] == 2
    assert result["confidence"]["samples"] == 3
    assert result["confidence"]["multiclass_brier"] == pytest.approx(0.48)
    assert result["confidence"]["ece"] == pytest.approx(0.8 - 2 / 3)
    assert published_temperature == 0.14
    assert fitted[1] == [(bundles["B-pipe"], "Y")]
    assert fitted[2] == [(bundles["A-water"], "X"), (bundles["A-tanker"], "Y")]


def test_closure_metrics_include_unreviewed_positives_and_separate_unknown_flags() -> None:
    truth = {"positive": "unverified", "ordinary": "verified", "missed": "unverified"}
    reviews = tuple(
        SimpleNamespace(complaint_id=key, flagged=True)
        for key in ("positive", "ordinary", "unknown")
    )
    result = metrics.evaluate_closures(reviews, truth)
    assert result["precision"] == result["recall"] == 0.5
    assert result["reviewed"] == 3
    assert result["labeled_reviews"] == result["expected"] == 2
    assert result["unlabeled_flagged"] == result["false_negative"] == 1


def test_alerts_use_cluster_members_and_report_exact_calendar_lead() -> None:
    truth = [_truth("E1", "tanker", "A", 50, 52, kind="emerging")]
    weekly = [
        _signal("before-start", "tanker", "A", (), 49, "2025-12-14"),
        _signal("other-service", "handpump", "A", (), 50, "2025-12-21"),
        _signal("correct", "tanker", "CLUSTER-1", ("A", "B"), 50, "2025-12-21"),
        _signal("later", "tanker", "A", (), 52, "2026-01-04"),
    ]
    monthly = [_signal("monthly", "tanker", "A", (), 52, "2026-01-04")]
    result = metrics.evaluate_alerts(weekly, monthly, truth, start_date="2025-01-06")
    assert result["target_met"]
    assert result["caught_two_weeks_early"] == 1
    assert result["by_issue"][0]["lead_days"] == 14
    assert result["by_issue"][0]["lead_weeks"] == 2
    assert result["by_issue"][0]["weekly_delay_days"] == 6
    assert result["by_issue"][0]["monthly_delay_days"] == 20

    observed = metrics.evaluate_alerts(weekly, (), truth)
    assert observed["by_issue"][0]["status"] == "weekly_only"
    assert observed["by_issue"][0]["lead_days"] is None
    assert observed["by_issue"][0]["lead_weeks"] is None
    assert observed["caught_two_weeks_early"] == 0

    delayed = metrics.evaluate_alerts(weekly[-1:], weekly[2:3], truth)
    assert delayed["by_issue"][0]["lead_days"] == -14
    assert not delayed["target_met"]
