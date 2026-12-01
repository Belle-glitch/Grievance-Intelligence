"""Detect changes in weekly service complaint counts and report a monthly baseline."""

from calendar import monthrange
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from math import sqrt
from statistics import mean, variance

_LOCAL_TIME = timezone(timedelta(hours=5, minutes=30))
_ALPHA = 0.30
_BASELINE_ALPHA = 0.15
_EWMA_LIMIT = 2.25
_MIN_COUNT_Z = 3.0
_PROVISIONAL_COUNT_Z = 4.0


@dataclass(frozen=True, slots=True)
class TrendAlert:
    id: str
    district: str
    service: str
    location_key: str
    member_locations: tuple[str, ...]
    week: int
    detected_on: str | None
    period_status: str
    exposure_days: int
    count: int
    expected: float
    ewma: float
    ewma_upper: float
    count_z: float
    severity: str


@dataclass(frozen=True, slots=True)
class MonthlyAlert(TrendAlert):
    month: str


@dataclass(frozen=True, slots=True)
class _Period:
    key: int | str
    week: int
    ends_on: date | None
    days: int
    complete: bool = True


@dataclass(frozen=True, slots=True)
class _Observation:
    expected: float
    sigma: float
    smoothed: float
    upper: float
    z: float

    def alert_fields(self, count: int, at: date | None, status: str, exposure: int) -> dict:
        return {
            "count": count,
            "expected": self.expected,
            "ewma": self.smoothed,
            "ewma_upper": self.upper,
            "count_z": self.z,
            "severity": "critical" if self.z >= 8 else "high" if self.z >= 5 else "watch",
            "detected_on": at.isoformat() if at else None,
            "period_status": status,
            "exposure_days": exposure,
        }


def _observe(
    count: int, days: int, expected_rate: float, variance_per_day: float, smoothed_rate: float
) -> _Observation:
    expected = max(0.5, expected_rate * days)
    sigma = sqrt(max(expected, variance_per_day * days))
    upper = expected + _EWMA_LIMIT * sqrt(_ALPHA / (2 - _ALPHA)) * sigma
    return _Observation(expected, sigma, smoothed_rate * days, upper, (count - expected) / sigma)


def _provisional_alert(
    period: _Period,
    daily: Counter,
    min_volume: int,
    expected_rate: float,
    variance_per_day: float,
    prior_rate: float,
) -> dict | None:
    if period.ends_on is None:
        return None
    count = 0
    for days in range(1, min(6, period.days) + 1):
        count += daily[days]
        if days < 2 or count < min_volume:
            continue
        observation = _observe(
            count, days, expected_rate, variance_per_day, prior_rate + _ALPHA * count / days
        )
        if observation.z >= _PROVISIONAL_COUNT_Z and observation.smoothed > observation.upper:
            signal_date = period.ends_on - timedelta(days=period.days - days)
            return observation.alert_fields(count, signal_date, "provisional", days)
    return None


def _alerts(
    counts: Counter,
    periods: list[_Period],
    min_volume: int,
    warmup: int,
    daily_counts: Mapping[int, Counter] | None = None,
) -> Iterator[tuple[_Period, dict]]:
    if len(periods) <= warmup:
        return
    # The monthly calendar buckets vary in length, so maintain the baseline per day.
    rates = [counts[item.key] / item.days for item in periods[:warmup]]
    expected_rate = mean(rates)
    smoothed_rate = expected_rate
    variance_per_day = variance(rates) * mean(item.days for item in periods[:warmup])
    for period in periods[warmup:]:
        prior_rate = (1 - _ALPHA) * smoothed_rate
        provisional = None
        if daily_counts is not None and (daily := daily_counts.get(period.week)):
            provisional = _provisional_alert(
                period, daily, min_volume, expected_rate, variance_per_day, prior_rate
            )
            if provisional:
                yield period, provisional
        if not period.complete:
            break

        count = counts[period.key]
        smoothed_rate = prior_rate + _ALPHA * count / period.days
        observation = _observe(count, period.days, expected_rate, variance_per_day, smoothed_rate)
        if (
            not provisional
            and count >= min_volume
            and observation.z >= _MIN_COUNT_Z
            and observation.smoothed > observation.upper
        ):
            yield period, observation.alert_fields(count, period.ends_on, "complete", period.days)
        # A surge should not set the next period's normal level in one step.
        residual, sigma = count - observation.expected, observation.sigma
        clipped = max(-3 * sigma, min(3 * sigma, residual))
        expected_rate = max(0.0, (observation.expected + _BASELINE_ALPHA * clipped) / period.days)
        variance_per_day = (
            1 - _BASELINE_ALPHA
        ) * variance_per_day + _BASELINE_ALPHA * clipped**2 / period.days


def _scope(row: Mapping) -> tuple[str, str, str]:
    return row["district"], row["service"], row.get("location_cluster") or row["location_key"]


def _date(value: date | str) -> date:
    return date.fromisoformat(value) if isinstance(value, str) else value


def detect_alerts(
    rows: Iterable[Mapping],
    *,
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    min_volume: int = 10,
) -> tuple[TrendAlert, ...]:
    """Report earliest weekly EWMA and count breaches, with dated provisional looks."""
    if min_volume < 1 or (end_date is not None and start_date is None):
        raise ValueError("Trend alerts require positive volume and a start date for date bounds.")
    anchor = _date(start_date) if start_date is not None else None
    end = _date(end_date) if end_date is not None else None
    if anchor and end and end < anchor:
        raise ValueError("The trend period must end on or after its start.")
    available = (end - anchor).days + 1 if anchor and end else None
    last_available = (available + 6) // 7 if available is not None else None
    counts = defaultdict(Counter)
    daily_counts = defaultdict(lambda: defaultdict(Counter))
    first_seen = defaultdict(dict)
    last_week = 0
    for row in rows:
        week = row["week"]
        if week < 1:
            raise ValueError("Trend rows require positive week numbers.")
        if last_available is not None and week > last_available:
            continue
        elapsed = 7
        timestamp = row.get("created_at")
        if anchor and timestamp is not None:
            day = datetime.fromtimestamp(timestamp / 1000, _LOCAL_TIME).date()
            if end and day > end:
                continue
            elapsed = (day - anchor).days - (week - 1) * 7 + 1
            if not 1 <= elapsed <= 7:
                raise ValueError("Trend row timestamps must agree with their reporting week.")
        scope = _scope(row)
        counts[scope][week] += 1
        if anchor and timestamp is not None:
            daily_counts[scope][week][elapsed] += 1
        ward = row["location_key"]
        seen = (week, elapsed)
        first_seen[scope][ward] = min(seen, first_seen[scope].get(ward, seen))
        last_week = max(last_week, week)
    periods = []
    for week in range(1, last_week + 1):
        end_offset = min(week * 7, available) if available is not None else week * 7
        length = end_offset - (week - 1) * 7
        week_end = anchor + timedelta(days=end_offset - 1) if anchor else None
        periods.append(_Period(week, week, week_end, length, complete=length == 7))
    alerts = []
    for scope, history in counts.items():
        district, service, location = scope
        for period, statistics in _alerts(
            history, periods, min_volume, warmup=6, daily_counts=daily_counts.get(scope)
        ):
            cutoff = (period.week, statistics["exposure_days"])
            alerts.append(
                TrendAlert(
                    id=f"ALERT-{service}-{location}-W{period.week:02d}",
                    district=district,
                    service=service,
                    location_key=location,
                    member_locations=tuple(
                        sorted(ward for ward, seen in first_seen[scope].items() if seen <= cutoff)
                    ),
                    week=period.week,
                    **statistics,
                )
            )
    return tuple(sorted(alerts, key=lambda item: (item.week, -item.count_z, item.id)))


def monthly_baseline(
    rows: Iterable[Mapping],
    *,
    start_date: date | str,
    end_date: date | str,
    min_volume: int = 18,
) -> tuple[MonthlyAlert, ...]:
    """Run the count rule on completed calendar months in the project time zone."""
    anchor, end = _date(start_date), _date(end_date)
    if end < anchor or min_volume < 1:
        raise ValueError("The monthly baseline requires a valid period and positive volume.")
    periods = []
    first_day = anchor
    while first_day <= end:
        last_day = first_day.replace(day=monthrange(first_day.year, first_day.month)[1])
        if last_day > end:
            break
        periods.append(
            _Period(
                last_day.strftime("%Y-%m"),
                1 + (last_day - anchor).days // 7,
                last_day,
                1 + (last_day - first_day).days,
            )
        )
        first_day = last_day + timedelta(days=1)

    counts = defaultdict(Counter)
    first_seen = defaultdict(dict)
    for row in rows:
        day = datetime.fromtimestamp(row["created_at"] / 1000, _LOCAL_TIME).date()
        if anchor <= day <= end:
            scope = _scope(row)
            counts[scope][day.strftime("%Y-%m")] += 1
            ward = row["location_key"]
            first_seen[scope][ward] = min(day, first_seen[scope].get(ward, day))

    alerts = []
    for scope, history in counts.items():
        district, service, location = scope
        for period, statistics in _alerts(history, periods, min_volume, warmup=3):
            alerts.append(
                MonthlyAlert(
                    id=f"MONTHLY-{service}-{location}-{period.key}",
                    district=district,
                    service=service,
                    location_key=location,
                    member_locations=tuple(
                        sorted(
                            ward for ward, day in first_seen[scope].items() if day <= period.ends_on
                        )
                    ),
                    week=period.week,
                    month=period.key,
                    **statistics,
                )
            )
    return tuple(sorted(alerts, key=lambda item: (item.week, -item.count_z, item.id)))
