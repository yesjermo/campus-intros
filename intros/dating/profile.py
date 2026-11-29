"""Profile prompts and stated-preference demographics.

Guardrails (deliberate product policy, enforced in code):

* Every demographic field is optional and SELF-DESCRIBED. Nothing is inferred
  from photos, names, voice or behaviour.
* Religion, politics and family plans may be used as stated preferences. They
  are soft (a ranking feature) unless the student marks one a dealbreaker.
  A dealbreaker only excludes people who stated a different value; people
  who left the field blank are not excluded.
* Ethnicity can be shown on a profile if the student chooses, but it is never
  a filter and never a ranking feature.
* Voice prompts are transcribed, reviewed by the student, then used as text.
  Topics come from the words, never from how the voice sounds. Raw audio is
  deleted after transcription.
"""
from __future__ import annotations

import re
from typing import Iterable

RELIGION = {"christian": "Christian", "catholic": "Catholic", "muslim": "Muslim", "jewish": "Jewish",
            "hindu": "Hindu", "buddhist": "Buddhist", "sikh": "Sikh", "spiritual": "Spiritual",
            "agnostic": "Agnostic", "atheist": "Atheist", "other": "Other"}
POLITICS = {"liberal": "Liberal", "moderate": "Moderate", "conservative": "Conservative",
            "not_political": "Not political", "other": "Other"}
FAMILY = {"wants_kids": "Wants children", "open": "Open to children", "doesnt_want": "Doesn't want children",
          "unsure": "Not sure yet"}
PREF_FIELDS = {"religion": RELIGION, "politics": POLITICS, "family": FAMILY}
DRINKING = {"no": "Doesn't drink", "sometimes": "Drinks sometimes", "yes": "Drinks"}
DISPLAY_ONLY = ("ethnicity",)  # shown if the student chooses; never used for matching

TOPICS = {
    "outdoors": ("hike", "hiking", "trail", "camping", "beach", "park", "outside", "sunset", "nature", "walk"),
    "food": ("food", "cook", "cooking", "bake", "baking", "ramen", "tacos", "dumplings", "restaurant", "brunch", "eat",
             "hot pot", "dim sum", "pho", "boba", "night market", "kbbq"),
    "music": ("music", "concert", "band", "guitar", "piano", "sing", "playlist", "jazz", "vinyl", "karaoke", "noraebang", "k-pop"),
    "arts": ("art", "museum", "gallery", "paint", "draw", "photography", "film", "movie", "theater", "poetry"),
    "games": ("game", "games", "board game", "chess", "arcade", "trivia", "puzzle", "anime", "video game", "mahjong"),
    "fitness": ("gym", "run", "running", "climb", "climbing", "yoga", "lift", "soccer", "basketball", "swim", "badminton", "volleyball"),
    "study": ("study", "library", "thesis", "lab", "research", "exam", "class", "coding", "code", "book"),
    "travel": ("travel", "trip", "abroad", "flight", "road trip", "passport", "explore", "city"),
    "pets": ("dog", "cat", "pet", "puppy", "kitten"),
    "service": ("volunteer", "community", "activism", "organize", "mentor", "nonprofit"),
}

PROMPTS = {
    "p_sunday": "A perfect Sunday looks like",
    "p_spot": "My go-to spot near campus",
    "p_learning": "Something I'm learning right now",
    "p_debate": "I'll happily debate you on",
    "p_green": "A green flag I look for",
    "p_weekend": "This weekend I'd rather",
}


def extract_topics(text: str) -> list[str]:
    t = " " + (text or "").lower() + " "
    found = []
    for topic, words in TOPICS.items():
        if any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", t) for w in words):
            found.append(topic)
    return found[:3]


def prompt_topics(prompts: Iterable[dict]) -> set[str]:
    return {t for p in prompts for t in p.get("topics", [])}


def _fits(pref: dict | None, value: str | None) -> float | None:
    """1 fits, 0 doesn't, None when either side is unstated (unknown is not a mismatch)."""
    if not pref or not pref.get("values") or not value:
        return None
    return 1.0 if value in pref["values"] else 0.0


def values_fit(a, b) -> tuple[float, float]:
    """(fit, coverage): average fit over every stated preference that the other
    person answered, in both directions; coverage = share of the 6 comparisons known."""
    scores = []
    for x, y in ((a, b), (b, a)):
        for f in PREF_FIELDS:
            s = _fits(x.prefs.get(f), y.about.get(f))
            if s is not None:
                scores.append(s)
    if not scores:
        return 0.5, 0.0
    return sum(scores) / len(scores), len(scores) / (2 * len(PREF_FIELDS))


def dealbreaker_conflict(x, y) -> str | None:
    for f in PREF_FIELDS:
        pref = x.prefs.get(f) or {}
        if pref.get("dealbreaker") and _fits(pref, y.about.get(f)) == 0.0:
            return {"religion": "religion", "politics": "politics", "family": "family plans"}[f]
    return None


def validate_about(about: dict) -> dict:
    out = {}
    for k, v in (about or {}).items():
        if v in (None, ""):
            continue
        if k in PREF_FIELDS:
            if v not in PREF_FIELDS[k]:
                raise ValueError(f"unknown {k}")
            out[k] = v
        elif k == "ethnicity":
            out[k] = str(v)[:60]
        elif k == "drinking":
            if v not in DRINKING:
                raise ValueError("unknown drinking value")
            out[k] = v
        elif k == "group_ok":
            out[k] = bool(v)
        else:
            raise ValueError(f"unknown field {k}")
    return out


def validate_prefs(prefs: dict) -> dict:
    out = {}
    for k, v in (prefs or {}).items():
        if k not in PREF_FIELDS:
            raise ValueError("preferences are allowed only for religion, politics and family plans")
        vals = [x for x in (v or {}).get("values", []) if x in PREF_FIELDS[k]]
        if vals:
            out[k] = {"values": vals, "dealbreaker": bool((v or {}).get("dealbreaker"))}
    return out


def make_prompt(prompt_id: str, text: str, voice: bool = False) -> dict:
    if prompt_id not in PROMPTS:
        raise ValueError("unknown prompt")
    text = (text or "").strip()[:300]
    return {"prompt_id": prompt_id, "question": PROMPTS[prompt_id], "text": text,
            "topics": extract_topics(text), "voice": voice}


STARTERS = {
    "outdoors": "You both write about getting outside. Best trail or view near campus?",
    "food": "You're both into food. What's the one dish near campus you'd defend to anyone?",
    "music": "You both mentioned music. Last show you went to, or one you're waiting for?",
    "arts": "You both like art and film. What's something you saw recently that stuck with you?",
    "games": "You both like games. Which one would you teach someone on a first hangout?",
    "fitness": "You're both active. Early workout or late one?",
    "study": "You both live in the library apparently. Best study spot that nobody knows about?",
    "travel": "You both like to travel. Next trip, real or imaginary?",
    "pets": "You both mentioned animals. Photos are required, so who goes first?",
    "service": "You both care about community. What's something you volunteer for or want to?",
}


def conversation_starter(viewer_prompts, other_prompts, other_name: str = "them") -> str:
    """A low-pressure opener built only from what both people wrote (Gen Z daters
    report wanting deeper conversations but hesitating to start them)."""
    shared = prompt_topics(viewer_prompts) & prompt_topics(other_prompts)
    for t in TOPICS:
        if t in shared:
            return STARTERS[t]
    if other_prompts:
        p = other_prompts[0]
        return f'Ask about their answer to "{p.get("question", "")}": "{p.get("text", "")}"'
    return "Ask what a good week looks like for them right now."
