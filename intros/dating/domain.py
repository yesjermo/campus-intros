"""Dating domain vocabulary and data shapes (all institutions are fictional)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

# ---- vocabulary -----------------------------------------------------------

ACTIVITIES: dict[str, dict] = {
    "coffee": {"label": "Coffee", "cost": "low"},
    "food": {"label": "Food spot", "cost": "medium"},
    "outdoors": {"label": "Walk or hike", "cost": "free"},
    "arts": {"label": "Museum or gallery", "cost": "low"},
    "games": {"label": "Board games or arcade", "cost": "low"},
    "music": {"label": "Live music", "cost": "medium"},
    "workout": {"label": "Climbing or a run", "cost": "free"},
    "drinks": {"label": "Drinks at a bar", "cost": "medium", "alcohol": True},
}
BUDGETS = ("free", "low", "medium")  # $0 / under $15 / under $40
BUDGET_LABEL = {"free": "Free", "low": "Under $15", "medium": "Under $40"}
WINDOWS: dict[str, str] = {
    "weekday_eve": "a weekday evening",
    "fri_eve": "Friday evening",
    "sat_aft": "Saturday afternoon",
    "sat_eve": "Saturday evening",
    "sun_aft": "Sunday afternoon",
    "sun_eve": "Sunday evening",
}
PACES = ("chat_first", "plan_first")
STAGES: dict[str, str] = {
    "undergrad_first_year": "First-year undergrad",
    "undergrad": "Undergrad",
    "associate": "Associate degree",
    "masters": "Master's",
    "doctoral": "Doctoral",
    "professional": "Professional (law/med)",
}
SCOPES = ("own_campus", "nearby", "citywide")
INTERESTS = (
    "climbing", "film", "cooking", "indie music", "hiking", "board games", "museums", "running",
    "anime", "jazz", "photography", "baking", "basketball", "poetry", "coding", "thrifting",
    "boba runs", "badminton", "k-pop dance", "night markets", "hot pot", "k-dramas", "volleyball", "karaoke",
)
# Fields a user can choose to share in introduction explanations
SHAREABLE = ("activity", "availability", "area", "budget", "pace")


def budget_rank(b: str) -> int:
    return BUDGETS.index(b)


# ---- geography ------------------------------------------------------------

@dataclass(frozen=True)
class Area:
    id: str
    city: str
    name: str
    x: float
    y: float


# Real neighbourhoods; one map unit is about 7 minutes of travel.
AREAS: dict[str, Area] = {a.id: a for a in [
    Area("berkeley", "Bay Area", "Downtown Berkeley", 0, 0),
    Area("oakland", "Bay Area", "Lake Merritt, Oakland", 1, -1.5),
    Area("sf_richmond", "Bay Area", "Inner Richmond, SF", -3.2, -1.2),
    Area("sf_mission_bay", "Bay Area", "Mission Bay, SF", -2.4, -2.2),
    Area("milpitas", "Bay Area", "Milpitas", 2.5, -6.5),
    Area("sj_japantown", "Bay Area", "Japantown, San Jose", 1.8, -7.6),
    Area("westwood", "Southern California", "Westwood", 0, 0),
    Area("koreatown", "Southern California", "Koreatown, LA", 2.2, 0.4),
    Area("university_park", "Southern California", "University Park, LA", 2.6, -0.6),
    Area("sgv", "Southern California", "San Gabriel Valley", 5.2, 1.0),
    Area("irvine", "Southern California", "Irvine", 6.5, -5.5),
    Area("convoy", "Southern California", "Convoy District, San Diego", 9.0, -12.5),
    Area("la_jolla", "Southern California", "La Jolla", 8.2, -12.0),
]}


@lru_cache(maxsize=None)
def travel_minutes(a: str, b: str) -> float:
    pa, pb = AREAS[a], AREAS[b]
    if pa.city != pb.city:
        return 999.0
    return round(5 + 7 * math.hypot(pa.x - pb.x, pa.y - pb.y), 1)


# ---- entities -------------------------------------------------------------

@dataclass(frozen=True)
class Institution:
    id: int
    name: str
    short: str
    city: str
    kind: str
    size: str  # small | medium | large
    area: str
    stages: tuple[str, ...]
    nearby: tuple[int, ...] = ()


# Fictional schools in real Bay Area and Southern California neighbourhoods,
# sized like the big public and private universities there. Not real schools.
INSTITUTIONS: tuple[Institution, ...] = (
    Institution(1, "Golden Bay University", "Golden Bay", "Bay Area", "public university", "large",
                "berkeley", ("undergrad_first_year", "undergrad", "masters", "doctoral"), (3, 4)),
    Institution(2, "Richmond District Community College", "Richmond CC", "Bay Area", "community college", "small",
                "sf_richmond", ("associate",), (3,)),
    Institution(3, "Mission Bay Health Sciences University", "Mission Bay Health", "Bay Area", "professional school",
                "small", "sf_mission_bay", ("professional", "doctoral"), (1, 2)),
    Institution(4, "Lake Merritt College", "Lake Merritt", "Bay Area", "liberal arts college", "small",
                "oakland", ("undergrad_first_year", "undergrad"), (1,)),
    Institution(5, "Westwood University", "Westwood U", "Southern California", "public university", "large",
                "westwood", ("undergrad_first_year", "undergrad", "masters", "doctoral"), (6, 10)),
    Institution(6, "University Park Institute", "UPI", "Southern California", "private university", "medium",
                "university_park", ("undergrad_first_year", "undergrad", "masters"), (5,)),
    Institution(7, "South Bay State University", "South Bay State", "Bay Area", "public university", "large",
                "sj_japantown", ("undergrad_first_year", "undergrad", "masters"), ()),
    Institution(8, "Mesa Verde University", "Mesa Verde", "Southern California", "public university", "medium",
                "irvine", ("undergrad_first_year", "undergrad", "masters", "doctoral"), (9,)),
    Institution(9, "Torrey Pines University", "Torrey Pines", "Southern California", "public university", "large",
                "la_jolla", ("undergrad_first_year", "undergrad", "masters", "doctoral"), (8,)),
    Institution(10, "San Gabriel Valley College", "SGV College", "Southern California", "community college", "small",
                "sgv", ("associate",), (5,)),
)
INST_BY_ID = {i.id: i for i in INSTITUTIONS}


@dataclass
class Student:
    id: int
    name: str
    age: int
    institution_id: int
    stage: str
    gender: str
    interested_in: frozenset[str]
    age_min: int = 18
    age_max: int = 99
    discovery_scope: str = "own_campus"
    preferred_stages: frozenset[str] = frozenset()  # empty = no preference
    stage_dealbreaker: bool = False
    interests: frozenset[str] = frozenset()
    home_area: str = ""
    plans_opt_in: bool = True
    share_fields: frozenset[str] = frozenset(SHAREABLE)
    verified_student: bool = True
    paused: bool = False
    # profile prompts: ({"prompt_id", "text", "topics", "voice"}, ...)
    prompts: tuple = ()
    # self-described, optional: {"religion", "politics", "family", "ethnicity"}; never inferred
    about: dict = field(default_factory=dict)
    # stated preferences: {"religion": {"values": [...], "dealbreaker": bool}, ...}
    prefs: dict = field(default_factory=dict)

    @property
    def institution(self) -> Institution:
        return INST_BY_ID[self.institution_id]

    @property
    def city(self) -> str:
        return self.institution.city

    def __post_init__(self):
        if not self.home_area:
            self.home_area = self.institution.area


@dataclass(frozen=True)
class Plan:
    activity: str
    area: str
    window: str

    @property
    def key(self) -> str:
        return f"{self.activity}@{self.area}/{self.window}"

    @property
    def cost(self) -> str:
        return ACTIVITIES[self.activity]["cost"]

    @property
    def alcohol(self) -> bool:
        return bool(ACTIVITIES[self.activity].get("alcohol"))

    def describe(self) -> str:
        return f"{ACTIVITIES[self.activity]['label']} in {AREAS[self.area].name}, {WINDOWS[self.window]}"

    def as_dict(self) -> dict:
        return {
            "key": self.key,
            "activity": self.activity,
            "area": self.area,
            "area_name": AREAS[self.area].name,
            "window": self.window,
            "window_label": WINDOWS[self.window],
            "budget": self.cost,
            "alcohol_free": not self.alcohol,
            "text": self.describe(),
        }


def plan_from_key(key: str) -> Plan:
    act, rest = key.split("@")
    area, window = rest.split("/")
    return Plan(act, area, window)


@dataclass
class Blocks:
    pairs: set[frozenset[int]] = field(default_factory=set)

    def add(self, a: int, b: int) -> None:
        self.pairs.add(frozenset((a, b)))

    def blocked(self, a: int, b: int) -> bool:
        return frozenset((a, b)) in self.pairs
