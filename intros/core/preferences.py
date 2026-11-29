"""Preference capture shared by every domain.

Permanent preferences (profile) are kept apart from expiring answers
(check-ins). Ranking only ever sees `confirmed()` values: proposed values from
extraction stay out until the user confirms them, and expired values drop out.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Mapping


@dataclass(frozen=True)
class FieldValue:
    value: Any
    confirmed: bool
    source: str  # "tap" | "text" | "voice" | "followup" | "profile"
    set_at: datetime
    expires_at: datetime | None = None

    def active(self, now: datetime) -> bool:
        return self.confirmed and (self.expires_at is None or self.expires_at > now)


@dataclass(frozen=True)
class PreferenceState:
    now: datetime
    expiring: Mapping[str, FieldValue] = field(default_factory=dict)

    def confirmed(self) -> dict[str, Any]:
        return {k: v.value for k, v in self.expiring.items() if v.active(self.now)}

    def get(self, name: str, default: Any = None) -> Any:
        return self.confirmed().get(name, default)

    def with_updates(self, updates: Mapping[str, Any], source: str, expires_at: datetime | None) -> "PreferenceState":
        new = dict(self.expiring)
        for k, v in updates.items():
            old = new.get(k)
            if isinstance(v, dict) and old is not None and old.active(self.now) and isinstance(old.value, dict):
                v = {**old.value, **v}  # e.g. availability windows merge
            new[k] = FieldValue(v, True, source, self.now, expires_at)
        return replace(self, expiring=new)
