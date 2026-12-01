"""Planted scenario profiles and synthetic complaint lifecycle simulation."""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from random import Random

import yaml

PATTERNS_FILE = Path(__file__).with_name("patterns.yaml")


@dataclass(frozen=True, slots=True)
class Profile:
    repeat_probability: float = 0.10
    duplicate_probability: float = 0.09
    reopen_probability: float = 0.085
    first_response_hours: tuple[float, float] = (2, 48)
    closure_after_response_hours: tuple[float, float] = (8, 72)
    reopen_days: tuple[int, int] = (3, 28)
    repeat_delay_days: tuple[int, int] = (3, 28)
    transfer_probability: float = 0.20
    transfer_range: tuple[int, int] = (1, 2)
    resolution_probability: float = 0.93
    reclose_probability: float = 0.61
    remark_kind: str = "verified"
    evidence_code: str | None = None
    evening_only: bool = False


DEFAULT_PROFILE = Profile()


@dataclass(frozen=True, slots=True)
class Pattern:
    hotspot_id: str
    location: str
    service: str
    start_week: int
    end_week: int
    severity: float
    volume: float
    initial_profile: Profile
    kind: str = "hotspot"
    intervention_applied_week: int | None = None
    matched_control_location: str | None = None
    post_profile: Profile | None = None
    post_volume: float | None = None
    volume_ramp: float = 0

    @property
    def true_cause_code(self) -> str | None:
        return self.initial_profile.evidence_code

    def contains_week(self, week: int) -> bool:
        return self.start_week <= week <= self.end_week

    def _after_intervention(self, week: int) -> bool:
        return self.intervention_applied_week is not None and week >= self.intervention_applied_week

    def profile(self, week: int) -> Profile:
        if not self.contains_week(week):
            return DEFAULT_PROFILE
        if self._after_intervention(week) and self.post_profile is not None:
            return self.post_profile
        return self.initial_profile

    def volume_weight(self, week: int) -> float:
        if not self.contains_week(week):
            return 1.0
        if self._after_intervention(week) and self.post_volume is not None:
            return self.post_volume
        return self.volume + self.volume_ramp * (week - self.start_week)

    def truth_row(self) -> dict[str, str | int | float | None]:
        return {
            "hotspot_id": self.hotspot_id,
            "location": self.location,
            "service": self.service,
            "true_cause_code": self.true_cause_code,
            "start_week": self.start_week,
            "end_week": self.end_week,
            "severity": self.severity,
            "intervention_applied_week": self.intervention_applied_week,
            "kind": self.kind,
            "matched_control_location": self.matched_control_location,
        }


def load_patterns() -> tuple[Pattern, ...]:
    with PATTERNS_FILE.open(encoding="utf-8") as source:
        settings = yaml.safe_load(source)
    profiles = {
        name: Profile(
            **{
                key: tuple(value) if isinstance(value, list) else value
                for key, value in spec.items()
            }
        )
        for name, spec in settings["profiles"].items()
    }
    patterns = []
    for spec in settings["patterns"]:
        spec = dict(spec)
        profile = profiles[spec.pop("profile")]
        post_profile_name = spec.pop("post_profile", None)
        if spec.get("kind") == "control":
            # Match the pre-intervention outcomes without assigning a reviewed cause.
            profile = replace(profile, evidence_code=None, remark_kind="verified")
        patterns.append(
            Pattern(
                initial_profile=profile,
                post_profile=profiles[post_profile_name] if post_profile_name else None,
                **spec,
            )
        )
    return tuple(patterns)


@dataclass(frozen=True, slots=True)
class Transfer:
    transferred_at: datetime
    from_unit: str
    to_unit: str


@dataclass(frozen=True, slots=True)
class Lifecycle:
    status: str
    assigned_at: datetime | None
    first_response_at: datetime | None
    first_closed_at: datetime | None = None
    closed_at: datetime | None = None
    reopened_at: datetime | None = None
    closure_remark: str | None = None
    closure_quality: str | None = None
    transfer_events: tuple[Transfer, ...] = ()

    @property
    def reopen_count(self) -> int:
        return int(self.reopened_at is not None)

    @property
    def reopened_flag(self) -> bool:
        return self.reopened_at is not None

    @property
    def transfer_count(self) -> int:
        return len(self.transfer_events)


# One canonical template per noisy closure kind makes boilerplate clusters measurable.
CLOSURE_REMARKS = {
    "verified": {
        "hi": (
            "स्थल पर जांच की। सुधार के बाद शिकायतकर्ता से पुष्टि ली।",
            "कर्मी ने स्थल की जांच की और सेवा चालू होने की पुष्टि की।",
            "दल ने खराब हिस्सा ठीक किया। मौके पर दोबारा जांच की गई।",
        ),
        "en": (
            "Field team tested service after repair and confirmed restoration with the caller.",
            "Inspected the site, corrected the fault and checked the service again.",
            "Block staff completed the requested work and verified it at the site.",
        ),
        "hinglish": (
            "Site par check kiya, repair ke baad caller ne service confirm ki.",
            "Team ne fault theek karke site par service dobara check ki.",
            "Block staff ne kaam complete karke spot par verify kiya.",
        ),
    },
    "pending_parts": {
        "hi": ("रॉड और सील स्टोर में नहीं थे। पंप फिलहाल चलाया गया।",),
        "en": ("Pump primed temporarily. The replacement rod and seal are out of stock.",),
        "hinglish": ("Rod aur seal stock mein nahin, pump abhi jaise taise chalu kiya.",),
    },
    "no_visit": {
        "hi": ("मिस्त्री का पद खाली है। मौके पर जाना बाकी है, काम हो जाएगा।",),
        "en": ("Mechanic post vacant. No site visit yet. Work will be done.",),
        "hinglish": ("Mistri ki post khali, field visit pending. Ho jayega.",),
    },
    "temporary_fix": {
        "hi": ("लीक पर फिर से क्लैंप लगाया। पाइप का हिस्सा बदला नहीं गया।",),
        "en": ("Clamped the same leaking stretch again. Pipe replacement still pending.",),
        "hinglish": ("Usi leak par phir se clamp laga diya, pipe badalna baki hai.",),
    },
    "work_incomplete": {
        "hi": ("ठेकेदार ने काम शुरू किया लेकिन भुगतान रुका है। काम पूरा नहीं हुआ।",),
        "en": ("Contractor payment pending. Work started, not completed.",),
        "hinglish": ("Thekedar ka payment pending hai. Kaam shuru hua tha, poora nahi hua.",),
    },
    "routing": {
        "hi": ("क्षेत्राधिकार तय करने के लिए फाइल फिर जिला डेस्क को भेजी।",),
        "en": ("Returned to district desk because the maintenance jurisdiction is unclear.",),
        "hinglish": ("Area kis desk ke under hai clear nahi, file district ko wapas bheji.",),
    },
    "unverified": {
        "hi": ("शिकायत का निराकरण किया गया।",),
        "en": ("Complaint resolved.",),
        "hinglish": ("Complaint resolve kar di gayi hai.",),
    },
    "capacity_issue": {
        "hi": ("पुरानी लाइन शाम की मांग नहीं संभाल पा रही है। लगातार दबाव कम है।",),
        "en": ("Old supply line cannot handle evening demand. Pressure drops again at peak.",),
        "hinglish": (
            "Purani line evening demand nahi sambhal rahi, peak mein pressure girta hai.",
        ),
    },
    "communication_gap": {
        "hi": ("टैंकर का समय बदला था। नई सूचना मोहल्ले तक नहीं पहुंची।",),
        "en": ("Tanker route changed. The revised arrival time did not reach the neighbourhood.",),
        "hinglish": ("Tanker route change hua, naya timing ka msg basti tak nahi gaya.",),
    },
}

ROUTING_UNITS = (
    "district_intake",
    "block_maintenance",
    "district_review",
    "block_maintenance",
    "district_review",
    "field_division",
)
STANDARD_UNITS = ("district_intake", "block_maintenance", "field_division")


def _transfer_events(
    rng: Random,
    profile: Profile,
    assigned: datetime,
    response: datetime,
    cutoff: datetime,
) -> tuple[Transfer, ...]:
    if rng.random() >= profile.transfer_probability:
        return ()
    count = rng.randint(*profile.transfer_range)
    units = ROUTING_UNITS if profile.remark_kind == "routing" else STANDARD_UNITS
    step = (response - assigned) / (count + 1)
    return tuple(
        Transfer(assigned + step * (index + 1), units[index], units[index + 1])
        for index in range(count)
        if assigned + step * (index + 1) <= cutoff
    )


def simulate_lifecycle(
    rng: Random, created_at: datetime, profile: Profile, lang_style: str, cutoff: datetime
) -> Lifecycle:
    """Generate a timestamp-ordered history observed through the supplied cutoff."""
    if cutoff - created_at <= timedelta(days=7) and rng.random() < 0.12:
        # Some recent intake is still waiting for assignment at the snapshot.
        return Lifecycle(status="open", assigned_at=None, first_response_at=None)

    response_hours = rng.uniform(*profile.first_response_hours)
    planned_response = created_at + timedelta(hours=response_hours)
    assigned = created_at + timedelta(hours=min(response_hours / 3, 1.5))
    if assigned > cutoff:
        return Lifecycle(status="open", assigned_at=None, first_response_at=None)

    transfers = _transfer_events(rng, profile, assigned, planned_response, cutoff)
    first_response = planned_response if planned_response <= cutoff else None
    first_closed = planned_response + timedelta(
        hours=rng.uniform(*profile.closure_after_response_hours)
    )
    if first_closed > cutoff or rng.random() >= profile.resolution_probability:
        return Lifecycle(
            status="transferred" if transfers else "assigned",
            assigned_at=assigned,
            first_response_at=first_response,
            transfer_events=transfers,
        )

    closure_quality = profile.remark_kind
    if closure_quality == "verified" and rng.random() < 0.12:
        closure_quality = "unverified"
    remark = rng.choice(CLOSURE_REMARKS[closure_quality][lang_style])
    closed = first_closed
    reopened = None
    if rng.random() < profile.reopen_probability:
        planned_reopen = first_closed + timedelta(days=rng.uniform(*profile.reopen_days))
        if planned_reopen <= cutoff:
            reopened = planned_reopen
            reclose = reopened + timedelta(hours=rng.uniform(16, 180))
            closed = (
                reclose
                if reclose <= cutoff and rng.random() < profile.reclose_probability
                else None
            )

    return Lifecycle(
        status="closed" if closed else "reopened",
        assigned_at=assigned,
        first_response_at=first_response,
        first_closed_at=first_closed,
        closed_at=closed,
        reopened_at=reopened,
        closure_remark=remark,
        closure_quality=closure_quality,
        transfer_events=transfers,
    )
