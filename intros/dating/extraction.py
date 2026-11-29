"""Turn free-form check-in answers into PROPOSED fields.

Nothing here is used for ranking until the user confirms it. Ambiguous phrases
("this weekend", "Sunday" without a time) are reported and left unset rather
than guessed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .domain import AREAS

ACTIVITY_WORDS: dict[str, tuple[str, ...]] = {
    "coffee": ("coffee", "cafe", "café", "latte", "tea", "boba", "espresso"),
    "food": ("food", "dinner", "lunch", "brunch", "tacos", "ramen", "pizza", "eat", "dumplings", "sushi", "food truck",
             "hot pot", "dim sum", "pho", "night market", "korean bbq", "kbbq"),
    "outdoors": ("walk", "hike", "hiking", "park", "outdoors", "outdoorsy", "outside", "beach", "picnic", "sunset"),
    "arts": ("museum", "gallery", "art show", "exhibit", "exhibition", "art"),
    "games": ("board game", "board games", "games", "arcade", "bowling", "trivia", "pool", "mini golf"),
    "music": ("concert", "live music", "gig", "jazz", "karaoke", "ktv", "noraebang", "open mic", "show"),
    "workout": ("climb", "climbing", "bouldering", "run", "running", "gym", "yoga", "workout", "swim"),
    "drinks": ("drinks", "a drink", "cocktail", "cocktails", "beer", "wine", "happy hour", "a bar"),
}
DAYS = {"friday": "fri", "fri": "fri", "saturday": "sat", "sat": "sat", "sunday": "sun", "sun": "sun"}
PARTS = {
    "afternoon": "aft", "arvo": "aft", "midday": "aft", "lunchtime": "aft",
    "evening": "eve", "night": "eve", "tonight": "eve",
}
NEG = r"(?:not|no|never|anything but|can't do|cannot do|cant do|busy|can't|cannot|cant)"
AREA_ALIASES = {
    "downtown": {"Bay Area": "oakland", "Southern California": "koreatown"},
    "sf": {"Bay Area": "sf_mission_bay"}, "san jose": {"Bay Area": "sj_japantown"},
    "ktown": {"Southern California": "koreatown"}, "san diego": {"Southern California": "convoy"},
}


@dataclass
class Extraction:
    text: str
    fields: dict = field(default_factory=dict)
    ambiguous: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"text": self.text, "fields": self.fields, "ambiguous": self.ambiguous, "evidence": self.evidence}


def _has(text: str, word: str) -> re.Match | None:
    return re.search(rf"(?<![a-z]){re.escape(word)}(?![a-z])", text)


def _negated(text: str, start: int) -> bool:
    window = text[max(0, start - 22):start]
    window = window.replace("anything but", "anything_but")
    window = re.split(r"[,.;!?]|\bbut\b|\band\b", window)[-1].replace("anything_but", "anything but")  # negation stays inside its clause
    return re.search(rf"{NEG}\W+(?:\w+\W+)?$", window) is not None


def extract(text: str, city: str = "Bay Area") -> Extraction:
    raw = text or ""
    t = " " + raw.lower().replace("’", "'") + " "
    out = Extraction(raw)

    # --- activity ---
    acts, neg_acts = [], []
    for act, words in ACTIVITY_WORDS.items():
        for w in words:
            m = _has(t, w)
            if m:
                (neg_acts if _negated(t, m.start()) else acts).append(act)
                out.evidence.setdefault("activity", []).append(w)
                break
    acts = [a for a in dict.fromkeys(acts) if a not in neg_acts]
    if "show" in out.evidence.get("activity", []) and "music" in acts and not re.search(r"(concert|music|gig|band)", t):
        acts.remove("music")  # "show" alone is too vague
        out.ambiguous.append("'show' could mean several things; activity left unset")
    if acts:
        out.fields["activity"] = acts[:2]

    # --- availability ---
    avail: dict[str, bool] = {}
    for m in re.finditer(r"(friday|fri|saturday|sat|sunday|sun)(?:day)?\W+(afternoon|arvo|midday|evening|night)", t):
        w = f"{DAYS[m.group(1)]}_{PARTS[m.group(2)]}"
        if w == "fri_aft":
            continue
        avail[w] = not _negated(t, m.start())
    if re.search(r"(friday|fri) ?night|tonight", t) and "fri_eve" not in avail:
        m = re.search(r"(friday|fri) ?night|tonight", t)
        avail["fri_eve"] = not _negated(t, m.start())
    for m in re.finditer(r"(weeknight|weekday evening|after class|weekday night)s?", t):
        avail["weekday_eve"] = not _negated(t, m.start())
    for day in ("saturday", "sunday"):
        for m in re.finditer(rf"(?<![a-z]){day}(?![a-z])", t):
            after = t[m.end():m.end() + 14]
            if re.match(r"\W+(afternoon|arvo|midday|evening|night)", after):
                continue
            short = DAYS[day]
            if _negated(t, m.start()):
                avail[f"{short}_aft"] = False
                avail[f"{short}_eve"] = False
            elif f"{short}_aft" not in avail and f"{short}_eve" not in avail:
                out.ambiguous.append(f"'{day}' without a time: afternoon or evening? (left unset)")
    if re.search(r"this weekend|weekend", t) and not avail:
        out.ambiguous.append("'weekend' is too broad to pick a time window (left unset)")
    if avail:
        out.fields["availability"] = avail

    # --- budget ---
    money = re.search(r"(?:under|less than|max|up to|around|about)?\s*\$\s?(\d+)", t)
    free_money = re.search(r"(?<!i'm )(?<!im )(?<!am )(?<!be )\bfree\b(?!\s+(on\s+)?(mon|tue|wed|thu|fri|sat|sun|this|after|tonight|tomorrow|any|most|in the|at))", t)
    if free_money or re.search(r"no money|costs? (no )?money|broke|zero dollars|\$0\b|no spending|without spending", t):
        out.fields["budget"] = "free"
    elif money:
        amt = int(money.group(1))
        out.fields["budget"] = "free" if amt == 0 else "low" if amt <= 15 else "medium"
    elif re.search(r"cheap|inexpensive|not too pricey|nothing too pricey|nothing pricey|budget|low[- ]key on money", t):
        out.fields["budget"] = "low"
    elif re.search(r"splurge|fancy|treat (myself|ourselves)|nice dinner", t):
        out.fields["budget"] = "medium"

    # --- planning pace ---
    if re.search(r"(chat|talk|text|message|get to know)\w*\s+(a bit\s+)?first|chat before|talk before", t):
        out.fields["pace"] = "chat_first"
    elif re.search(r"date idea|just (pick|plan)|suggest (something|a plan)|show me (a|the) (plan|idea)|plan first|see a plan", t):
        out.fields["pace"] = "plan_first"

    # --- broad meeting area ---
    if re.search(r"near (my |our )?campus|on campus|close to campus|walking distance", t):
        out.fields["area"] = "near_campus"
    elif re.search(r"anywhere|wherever|don't mind travel", t):
        out.fields["area"] = "anywhere"
    else:
        for a in AREAS.values():
            if a.city == city and _has(t, a.name.lower()):
                out.fields["area"] = a.id
                break
        else:
            for alias, by_city in AREA_ALIASES.items():
                if _has(t, alias) and city in by_city:
                    out.fields["area"] = by_city[city]
    return out
