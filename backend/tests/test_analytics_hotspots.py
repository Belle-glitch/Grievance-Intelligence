import pytest

from backend.analytics.hotspots import detect_hotspots


def _series(location, week, *, count, repeats, reopened=0, transfers=0, wards=None):
    wards = wards or (location,)
    return [
        {
            "week": week,
            "district": "Pilot",
            "block": "Central",
            "service": "handpump",
            "location_key": location,
            "ward_cell": wards[index % len(wards)],
            "repeated": index < repeats,
            "reopened_flag": index < reopened,
            "transfer_count": 4 if index < transfers else 0,
        }
        for index in range(count)
    ]


def _peers(weeks=range(1, 7)):
    return [
        row
        for week in weeks
        for peer in range(4)
        for row in _series(f"peer-{peer}", week, count=20, repeats=2, reopened=1)
    ]


def test_rate_anomaly_and_persistence_outweigh_raw_volume() -> None:
    rows = _peers()
    for week in range(1, 7):
        rows += _series("target", week, count=20, repeats=14, reopened=8, wards=("east", "west"))
        rows += _series("busy", week, count=60, repeats=6, reopened=3)
    findings = detect_hotspots(reversed(rows))
    assert len(findings) == 1
    finding = findings[0]
    assert finding.location_key == "target"
    assert finding.start_week == 1 and finding.end_week == 6
    assert finding.repeat_count == 84 and finding.reopen_count == 48
    assert finding.repeat_rate == pytest.approx(0.70)
    assert finding.peer_repeat_rate == pytest.approx(0.10)
    assert finding.wards_affected == 2
    assert finding.duration_weeks == 6
    assert finding.peer_z > 2
    assert 0 < finding.severity <= 1 and finding.severity == sum(finding.factors.values())


def test_one_week_spike_and_small_sample_do_not_trigger() -> None:
    rows = _peers()
    rows += _series("spike", 3, count=150, repeats=100, reopened=80)
    rows += _series("sparse", 1, count=2, repeats=2, reopened=2)
    rows += _series("sparse", 2, count=3, repeats=3, reopened=3)
    assert detect_hotspots(rows) == ()


def test_transfers_support_sustained_recurrence_without_reopens() -> None:
    rows = _peers()
    for week in range(4, 7):
        rows += _series("routing", week, count=22, repeats=12, transfers=20)
    assert detect_hotspots(rows, weeks=4) == ()
    [finding] = detect_hotspots(rows)
    assert finding.location_key == "routing"
    assert finding.active_weeks == (4, 5, 6)
    assert finding.reopen_count == 0
