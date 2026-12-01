"""Checks for the configured planted mechanisms and their observable lifecycles."""

from datetime import UTC, datetime, timedelta, timezone
from random import Random
from statistics import mean, median

from backend.datagen.patterns import (
    DEFAULT_PROFILE,
    Lifecycle,
    Profile,
    load_patterns,
    simulate_lifecycle,
)

STARTED = datetime(2025, 5, 1, 18, tzinfo=UTC)
CUTOFF = STARTED + timedelta(days=120)


def simulate_sample(profile: Profile, count: int = 300) -> list[Lifecycle]:
    rng = Random(181)
    return [simulate_lifecycle(rng, STARTED, profile, "en", CUTOFF) for _ in range(count)]


def test_planted_lifecycles_have_distinct_observable_signals() -> None:
    profiles = {pattern.hotspot_id: pattern.initial_profile for pattern in load_patterns()}
    baseline = simulate_sample(DEFAULT_PROFILE)
    parts = simulate_sample(profiles["H01"])
    vacancy = simulate_sample(profiles["H02"])
    patch = simulate_sample(profiles["H03"])
    contractor = simulate_sample(profiles["H04"])
    routing = simulate_sample(profiles["H05"])
    fast_closure = simulate_sample(profiles["H06"])

    assert (
        mean(row.reopened_flag for row in parts) - mean(row.reopened_flag for row in baseline) > 0.3
    )
    assert median(row.first_response_at - STARTED for row in vacancy) >= timedelta(days=5)
    assert any("Work will be done" in (row.closure_remark or "") for row in vacancy)
    patch_reopens = [row.reopened_at - row.first_closed_at for row in patch if row.reopened_flag]
    assert len(patch_reopens) > 100
    assert all(timedelta(days=10) <= delay <= timedelta(days=25) for delay in patch_reopens)
    assert (
        sum("Work started, not completed" in (row.closure_remark or "") for row in contractor) > 200
    )
    assert min(row.transfer_count for row in routing) >= 3
    assert any(
        outgoing.from_unit == incoming.to_unit and outgoing.to_unit == incoming.from_unit
        for row in routing
        for incoming, outgoing in zip(row.transfer_events, row.transfer_events[1:])
    )
    closed = [row for row in fast_closure if row.first_closed_at is not None]
    assert len(closed) > 200
    assert all(row.first_closed_at - STARTED < timedelta(hours=2) for row in closed)
    assert {row.closure_remark for row in closed} == {"Complaint resolved."}


def test_temporal_windows_and_intervention_profiles() -> None:
    patterns = load_patterns()
    keyed = {pattern.hotspot_id: pattern for pattern in patterns}
    assert len(keyed) == 14
    assert len({pattern.true_cause_code for pattern in patterns if pattern.true_cause_code}) == 8
    ageing, emerging = keyed["H07"], keyed["H08"]
    assert all(ageing.profile(week).evening_only for week in range(15, 28))
    assert not ageing.profile(14).evening_only
    assert emerging.volume_weight(49) == 1
    assert 1 < emerging.volume_weight(50) < emerging.volume_weight(51) < emerging.volume_weight(52)
    assert all(
        pattern.volume_weight(pattern.start_week) > 20
        and pattern.initial_profile.repeat_probability < DEFAULT_PROFILE.repeat_probability
        for pattern in patterns
        if pattern.kind == "decoy"
    )

    controls = {
        (pattern.location, pattern.service): pattern
        for pattern in patterns
        if pattern.kind == "control"
    }
    treated_count = 0
    for treated in patterns:
        week = treated.intervention_applied_week
        if week is None:
            continue
        treated_count += 1
        control = controls[treated.matched_control_location, treated.service]
        assert treated.volume_weight(week - 1) == control.volume_weight(week - 1)
        assert (
            treated.profile(week - 1).repeat_probability
            == control.profile(week - 1).repeat_probability
        )
        assert (
            treated.profile(week).repeat_probability < control.profile(week).repeat_probability / 3
        )
        assert control.intervention_applied_week is None
    assert treated_count == len(controls) == 3


def test_observation_cutoff_keeps_events_in_order() -> None:
    profile = next(
        pattern.initial_profile for pattern in load_patterns() if pattern.hotspot_id == "H05"
    )
    rng = Random(181)
    rows = [
        simulate_lifecycle(rng, STARTED, profile, "hi", STARTED + timedelta(hours=hour))
        for hour in range(180)
    ]
    assert {row.status for row in rows} >= {"open", "assigned", "transferred", "closed"}
    for hour, row in enumerate(rows):
        transfers = [event.transferred_at for event in row.transfer_events]
        timeline = [
            STARTED,
            row.assigned_at,
            *transfers,
            row.first_response_at,
            row.first_closed_at,
            row.reopened_at,
            row.closed_at,
        ]
        observed = [timestamp for timestamp in timeline if timestamp is not None]
        assert observed == sorted(observed)
        assert observed[-1] <= STARTED + timedelta(hours=hour)


def test_generated_lifecycles_reproduce_each_planted_cause(complaint_rows: list[dict]) -> None:
    rows = complaint_rows
    assert {row["status"] for row in rows} == {
        "open",
        "assigned",
        "transferred",
        "closed",
        "reopened",
    }
    assert all(
        row["week"] == 52 and row["assigned_at"] is None and row["first_response_at"] is None
        for row in rows
        if row["status"] == "open"
    )
    hotspots = {
        pattern.hotspot_id: pattern for pattern in load_patterns() if pattern.true_cause_code
    }
    cases = {
        hotspot_id: [
            row
            for row in rows
            if row["hotspot_id"] == hotspot_id
            and (
                pattern.intervention_applied_week is None
                or row["week"] < pattern.intervention_applied_week
            )
        ]
        for hotspot_id, pattern in hotspots.items()
    }
    assert all(len(group) >= 12 for group in cases.values())

    parts = cases["H01"]
    parts_pattern = hotspots["H01"]
    peer_groups = [
        [
            row["reopened_flag"]
            for row in rows
            if row["ward_cell"] == cell
            and row["service"] == parts_pattern.service
            and parts_pattern.start_week <= row["week"] < parts_pattern.intervention_applied_week
        ]
        for cell in {row["ward_cell"] for row in rows if row["ward_cell"].startswith("GWALIOR-")}
        if cell not in {parts_pattern.location, parts_pattern.matched_control_location}
    ]
    peer_median = median(mean(flags) for flags in peer_groups if flags)
    assert mean(row["reopened_flag"] for row in parts) - peer_median > 0.30

    vacancy = cases["H02"]
    assert median(
        row["first_response_at"] - row["created_at"] for row in vacancy if row["first_response_at"]
    ) >= timedelta(days=5)
    assert mean(row["closure_quality"] == "no_visit" for row in vacancy) > 0.65

    patch_reopens = [
        row["reopened_at"] - row["first_closed_at"] for row in cases["H03"] if row["reopened_flag"]
    ]
    assert len(patch_reopens) >= 10
    assert all(timedelta(days=10) <= lag <= timedelta(days=25) for lag in patch_reopens)

    contractor = cases["H04"]
    incomplete = [row for row in contractor if row["closure_quality"] == "work_incomplete"]
    assert len(incomplete) / len(contractor) > 0.70
    assert all(row["closure_remark_raw"] for row in incomplete)
    assert mean(row["transfer_count"] >= 3 for row in cases["H05"]) > 0.95

    fast_closure = cases["H06"]
    prematurely_closed = [row for row in fast_closure if row["first_closed_at"] is not None]
    assert len(prematurely_closed) / len(fast_closure) > 0.85
    assert all(
        row["first_closed_at"] - row["created_at"] < timedelta(hours=2)
        and row["closure_quality"] == "unverified"
        for row in prematurely_closed
    )
    assert mean(row["report_kind"] == "repeat" for row in fast_closure) > 0.15

    ist = timezone(timedelta(hours=5, minutes=30))
    assert all(
        15 <= row["week"] <= 27 and 17 <= row["created_at"].astimezone(ist).hour <= 21
        for row in cases["H07"]
    )
    emerging = hotspots["H08"]
    before_surge = [
        row
        for row in rows
        if row["ward_cell"] == emerging.location
        and row["service"] == emerging.service
        and 47 <= row["week"] <= 49
    ]
    assert {row["week"] for row in cases["H08"]} == {50, 51, 52}
    assert len(cases["H08"]) >= 4 * max(len(before_surge), 1)


def test_generated_decoys_are_busy_but_rarely_repeat(complaint_rows: list[dict]) -> None:
    rows = complaint_rows
    for decoy in (pattern for pattern in load_patterns() if pattern.kind == "decoy"):
        matching = [
            row
            for row in rows
            if row["ward_cell"] == decoy.location and row["service"] == decoy.service
        ]
        during = [row for row in matching if row["hotspot_id"] == decoy.hotspot_id]
        active_weeks = decoy.end_week - decoy.start_week + 1
        normal_weekly_volume = (len(matching) - len(during)) / (52 - active_weeks)
        assert len(during) / active_weeks > 4 * max(normal_weekly_volume, 1)
        assert mean(row["report_kind"] == "repeat" for row in during) < 0.12


def test_generated_interventions_reduce_repeats_relative_to_controls(
    complaint_rows: list[dict],
) -> None:
    def rates(
        location: str, service: str, start: int, end: int, intervention: int
    ) -> tuple[float, float]:
        matching = [
            row
            for row in complaint_rows
            if row["ward_cell"] == location
            and row["service"] == service
            and start <= row["week"] <= end
        ]
        pre = [row["report_kind"] == "repeat" for row in matching if row["week"] < intervention]
        post = [row["report_kind"] == "repeat" for row in matching if row["week"] >= intervention]
        assert min(len(pre), len(post)) >= 20
        return mean(pre), mean(post)

    for treatment in (pattern for pattern in load_patterns() if pattern.intervention_applied_week):
        window = (treatment.start_week, treatment.end_week, treatment.intervention_applied_week)
        pre, post = rates(treatment.location, treatment.service, *window)
        control_pre, control_post = rates(
            treatment.matched_control_location, treatment.service, *window
        )
        assert abs(pre - control_pre) < 0.15
        assert pre - post > 0.15
        assert (post - pre) - (control_post - control_pre) < -0.15
