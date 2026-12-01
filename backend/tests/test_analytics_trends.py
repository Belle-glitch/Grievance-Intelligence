from datetime import UTC, datetime, timedelta

from backend.analytics.trends import detect_alerts, monthly_baseline


def _weekly_rows():
    for week in range(1, 9):
        for count, location, cluster in ((3, "east", "central"), (1, "west", "central")):
            for _ in range(count):
                yield {
                    "week": week,
                    "district": "Pilot",
                    "service": "tanker",
                    "location_key": location,
                    "location_cluster": cluster,
                }
    for count, location, cluster in ((30, "east", "central"), (7, "quiet", "quiet")):
        for _ in range(count):
            yield {
                "week": 7,
                "district": "Pilot",
                "service": "tanker",
                "location_key": location,
                "location_cluster": cluster,
            }
    yield {
        "week": 8,
        "district": "Pilot",
        "service": "tanker",
        "location_key": "new ward",
        "location_cluster": "central",
    }


def test_alert_requires_volume_and_reports_current_cluster_in_completed_week() -> None:
    [alert] = detect_alerts(_weekly_rows(), start_date="2025-01-06", end_date="2025-03-02")
    assert alert.week == 7 and alert.detected_on == "2025-02-23"
    assert alert.period_status == "complete" and alert.exposure_days == 7
    assert alert.location_key == "central" and alert.member_locations == ("east", "west")
    assert alert.count == 34 and alert.expected == 4
    assert alert.ewma > alert.ewma_upper and alert.count_z > 8
    assert alert.severity == "critical"
    assert detect_alerts(_weekly_rows(), start_date="2025-01-06", end_date="2025-02-22") == ()


def test_provisional_alert_uses_only_elapsed_days_at_the_earliest_cutoff() -> None:
    rows = []
    anchor = datetime(2025, 1, 6, 12, tzinfo=UTC)
    arrivals = [(week, 1, 4, "central") for week in range(1, 7)]
    arrivals.extend(((7, 1, 8, "central"), (7, 2, 4, "central"), (7, 6, 40, "late ward")))
    for week, day, count, ward in arrivals:
        when = anchor + timedelta(days=(week - 1) * 7 + day - 1)
        rows += [
            {
                "created_at": int(when.timestamp() * 1000),
                "week": week,
                "district": "Pilot",
                "service": "tanker",
                "location_key": ward,
                "location_cluster": "central",
            }
            for _ in range(count)
        ]
    assert detect_alerts(rows, start_date="2025-01-06", end_date="2025-02-17") == ()
    [provisional] = detect_alerts(rows, start_date="2025-01-06", end_date="2025-02-18")
    [full_replay] = detect_alerts(rows, start_date="2025-01-06", end_date="2025-02-23")
    assert full_replay == provisional
    assert provisional.detected_on == "2025-02-18"
    assert provisional.period_status == "provisional" and provisional.exposure_days == 2
    assert provisional.expected == 8 / 7 and provisional.count == 12
    assert provisional.member_locations == ("central",)


def test_monthly_baseline_uses_actual_calendar_end_and_ignores_partial_month() -> None:
    rows = []
    for month, count in ((1, 3), (2, 3), (3, 3), (4, 30)):
        timestamp = int(datetime(2025, month, 17, tzinfo=UTC).timestamp() * 1_000)
        rows += [
            {
                "created_at": timestamp,
                "district": "Pilot",
                "service": "tanker",
                "location_key": "central",
            }
            for _ in range(count)
        ]
    assert monthly_baseline(rows, start_date="2025-01-06", end_date="2025-04-29") == ()
    [alert] = monthly_baseline(rows, start_date="2025-01-06", end_date="2025-04-30")
    assert alert.detected_on == "2025-04-30" and alert.month == "2025-04"
    assert alert.week == 17 and alert.count == 30
    assert alert.ewma > alert.ewma_upper
