"""Hard filters applied before an edge enters the introduction graph."""
from __future__ import annotations

from .domain import Blocks, Student


def scope_allows(viewer: Student, other: Student) -> bool:
    """Does the viewer's discovery setting include the other person's school?"""
    if viewer.institution_id == other.institution_id:
        return True
    if viewer.discovery_scope == "own_campus":
        return False
    if viewer.discovery_scope == "nearby":
        return other.institution_id in viewer.institution.nearby
    return viewer.city == other.city  # citywide


def stage_fit(viewer: Student, other: Student) -> float:
    """Academic stage is a soft preference: 1 if it fits or there is none."""
    if not viewer.preferred_stages:
        return 1.0
    return 1.0 if other.stage in viewer.preferred_stages else 0.0


def check_pair(a: Student, b: Student, blocks: Blocks | None = None) -> tuple[bool, str]:
    if a.id == b.id:
        return False, "same person"
    for s in (a, b):
        if s.age < 18:
            return False, f"{s.name} is under 18"
        if not s.verified_student:
            return False, f"{s.name} is not a verified student"
        if s.paused:
            return False, f"{s.name} has paused introductions"
    if blocks and blocks.blocked(a.id, b.id):
        return False, "blocked"
    if b.gender not in a.interested_in or a.gender not in b.interested_in:
        return False, "not mutually interested by gender"
    if not (a.age_min <= b.age <= a.age_max and b.age_min <= a.age <= b.age_max):
        return False, "outside an age range setting"
    if not scope_allows(a, b):
        return False, f"{a.name}'s discovery setting ({a.discovery_scope}) excludes {b.institution.short}"
    if not scope_allows(b, a):
        return False, f"{b.name}'s discovery setting ({b.discovery_scope}) excludes {a.institution.short}"
    # Stage is a preference unless the user explicitly made it a dealbreaker
    if a.stage_dealbreaker and stage_fit(a, b) == 0:
        return False, f"{a.name} made academic stage a dealbreaker"
    if b.stage_dealbreaker and stage_fit(b, a) == 0:
        return False, f"{b.name} made academic stage a dealbreaker"
    from .profile import dealbreaker_conflict
    for x, y in ((a, b), (b, a)):
        f = dealbreaker_conflict(x, y)
        if f:
            return False, f"{x.name} made {f} a dealbreaker"
    return True, "eligible"


def eligible(a: Student, b: Student, blocks: Blocks | None = None) -> bool:
    return check_pair(a, b, blocks)[0]
