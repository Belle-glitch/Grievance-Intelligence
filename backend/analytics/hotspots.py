"""Detect sustained geographic recurrence using district service peers."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from math import ceil, log1p
from statistics import median

_MAD_NORMAL_SCALE = 1.4826
_MIN_RATE_SCALE = 0.025
_MIN_PEER_GAP = 0.15
_MIN_PEER_Z = 2.5
_BASELINE_SAMPLE = 25

Scope = tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class Hotspot:
    id: str
    district: str
    block: str
    service: str
    location_key: str
    start_week: int
    end_week: int
    complaint_count: int
    repeat_count: int
    repeat_rate: float
    reopen_count: int
    reopen_rate: float
    wards_affected: int
    duration_weeks: int
    active_weeks: tuple[int, ...]
    peer_count: int
    peer_repeat_rate: float
    peer_reopen_rate: float
    peer_pressure: float
    peer_gap: float
    peer_z: float
    severity: float
    factors: dict[str, float]


@dataclass(slots=True)
class _Counts:
    complaints: int = 0
    repeats: int = 0
    reopens: int = 0
    escalations: int = 0
    wards: set[str] = field(default_factory=set)

    @property
    def repeat_rate(self) -> float:
        return self.repeats / self.complaints if self.complaints else 0.0

    @property
    def reopen_rate(self) -> float:
        return self.reopens / self.complaints if self.complaints else 0.0

    @property
    def pressure(self) -> float:
        if not self.complaints:
            return 0.0
        return (
            0.50 * self.repeats + 0.35 * self.reopens + 0.15 * self.escalations
        ) / self.complaints

    def add(self, other: "_Counts") -> None:
        self.complaints += other.complaints
        self.repeats += other.repeats
        self.reopens += other.reopens
        self.escalations += other.escalations
        self.wards.update(other.wards)


def _score_window(
    scope: Scope,
    block: str,
    start: int,
    end: int,
    period: dict[int, _Counts],
    own: _Counts,
    peers: list[_Counts],
    min_repeats: int,
    window_weeks: int,
) -> Hotspot | None:
    peer_pressure = median(item.pressure for item in peers)
    mad = median(abs(item.pressure - peer_pressure) for item in peers)
    # Shrink rate differences for low-volume wards before scaling by peer dispersion.
    peer_gap = (own.pressure - peer_pressure) * own.complaints / (own.complaints + _BASELINE_SAMPLE)
    robust_z = peer_gap / max(_MIN_RATE_SCALE, _MAD_NORMAL_SCALE * mad)
    if peer_gap < _MIN_PEER_GAP or robust_z < _MIN_PEER_Z:
        return None

    active = tuple(
        week
        for week in range(start, end + 1)
        if week in period
        and period[week].repeats >= 2
        and period[week].pressure >= peer_pressure + _MIN_PEER_GAP / 2
    )
    if len(active) < min(2, window_weeks):
        return None

    district, service, location = scope
    duration = active[-1] - active[0] + 1
    factors = {
        "repeat_count": 0.23 * min(1.0, log1p(own.repeats) / log1p(min_repeats * 20)),
        "repeat_rate": 0.19 * own.repeat_rate,
        "reopen_rate": 0.15 * own.reopen_rate,
        "wards_affected": 0.05 * min(1.0, len(own.wards) / 3),
        "duration": 0.18 * (duration / window_weeks),
        "peer_gap": 0.20 * min(1.0, peer_gap / 0.45),
    }
    return Hotspot(
        id=f"HS-{service}-{location}",
        district=district,
        block=block,
        service=service,
        location_key=location,
        start_week=start,
        end_week=end,
        complaint_count=own.complaints,
        repeat_count=own.repeats,
        repeat_rate=own.repeat_rate,
        reopen_count=own.reopens,
        reopen_rate=own.reopen_rate,
        wards_affected=len(own.wards),
        duration_weeks=duration,
        active_weeks=active,
        peer_count=len(peers),
        peer_repeat_rate=median(item.repeat_rate for item in peers),
        peer_reopen_rate=median(item.reopen_rate for item in peers),
        peer_pressure=peer_pressure,
        peer_gap=peer_gap,
        peer_z=robust_z,
        severity=sum(factors.values()),
        factors=factors,
    )


def detect_hotspots(
    rows: Iterable[Mapping],
    *,
    min_repeats: int = 5,
    window_days: int = 42,
    weeks: int | None = None,
) -> tuple[Hotspot, ...]:
    """Return the strongest qualifying historical window per service and location.

    Weekly windows round the requested days up to whole weeks. Reopen flags are
    observed by the input snapshot cutoff. These are retrospective windows.
    """
    if min_repeats < 1 or window_days < 1 or (weeks is not None and weeks < 1):
        raise ValueError("Hotspot thresholds and the observation period must be positive.")
    window_weeks = ceil(window_days / 7)
    grouped: dict[Scope, dict[int, _Counts]] = defaultdict(dict)
    district_groups = defaultdict(set)
    service_groups = defaultdict(set)
    blocks = {}
    last_week = 0
    for row in rows:
        week = row["week"]
        if week < 1:
            raise ValueError("Hotspot rows require positive week numbers.")
        if weeks is not None and week > weeks:
            continue
        district, service, location = row["district"], row["service"], row["location_key"]
        scope = district, service, location
        stats = grouped[scope].setdefault(week, _Counts())
        district_groups[district, service].add(scope)
        service_groups[service].add(scope)
        blocks.setdefault(scope, row.get("block") or location)
        last_week = max(last_week, week)

        stats.complaints += 1
        stats.reopens += bool(row.get("reopened_flag"))
        stats.escalations += (row.get("transfer_count") or 0) >= 3
        if row.get("repeated") or row.get("reopened_flag"):
            stats.repeats += 1
            stats.wards.add(row.get("ward_cell") or location)

    best = {}
    for end in range(1, last_week + 1):
        start = max(1, end - window_weeks + 1)
        current = {}
        for scope, history in grouped.items():
            summary = _Counts()
            for week in range(start, end + 1):
                if week in history:
                    summary.add(history[week])
            current[scope] = summary
        for scope, own in current.items():
            if own.repeats < min_repeats:
                continue
            district, service, _ = scope
            peers = [
                current[key]
                for key in district_groups[district, service] - {scope}
                if current[key].complaints >= min_repeats
            ]
            if len(peers) < 3:
                peers = [
                    current[key]
                    for key in service_groups[service] - {scope}
                    if current[key].complaints >= min_repeats
                ]
            if not peers:
                continue
            candidate = _score_window(
                scope,
                blocks[scope],
                start,
                end,
                grouped[scope],
                own,
                peers,
                min_repeats,
                window_weeks,
            )
            previous = best.get(scope)
            if candidate and (previous is None or candidate.severity >= previous.severity):
                best[scope] = candidate

    return tuple(
        sorted(best.values(), key=lambda item: (-item.severity, -item.repeat_count, item.id))
    )
