"""API tests against the seeded PostgreSQL database (skipped if it is not reachable).

Run `python -m intros.cli seed && python -m intros.cli train` first.
"""
import pytest
from fastapi.testclient import TestClient

from intros import db

try:
    with db.engine.connect() as c:
        c.exec_driver_sql("select 1 from dating_students limit 1")
    DB_OK = True
except Exception:  # pragma: no cover
    DB_OK = False

pytestmark = pytest.mark.skipif(not DB_OK, reason="PostgreSQL not seeded")


@pytest.fixture(scope="module")
def client():
    from intros.api.main import app
    c = TestClient(app)
    c.post("/api/demo/reset")
    yield c
    c.post("/api/demo/reset")


def test_checkin_review_followup_and_intro(client):
    sid = 1
    ex = client.post(f"/api/students/{sid}/checkin/extract", json={"text": "a hike this weekend, nothing pricey"}).json()
    assert ex["saved"] is False and "availability" not in ex["fields"]
    assert client.get(f"/api/students/{sid}").json()["checkin"]["active"] == {}  # nothing saved yet
    r = client.post(f"/api/students/{sid}/checkin/confirm",
                    json={"question_id": "checkin_fun", "fields": {"activity": ["outdoors"], "budget": None}, "source": "text"})
    assert r.json()["saved"] == {"activity": ["outdoors"]}
    client.post(f"/api/students/{sid}/checkin/confirm", json={"question_id": "checkin_pace", "fields": {"pace": "plan_first"}})
    d = client.get(f"/api/students/{sid}/next-question").json()
    assert d["breakdown"] and all("scenarios" in q for q in d["breakdown"])
    if d["ask"]:
        f = client.post(f"/api/students/{sid}/followup", json={"question_id": d["ask"], "answer": "no"})
        assert f.status_code == 200
        # at most one follow-up per check-in
        again = client.get(f"/api/students/{sid}/next-question?dry_run=true").json()
        assert again["ask"] is None
        assert client.post(f"/api/students/{sid}/followup", json={"question_id": d["ask"], "answer": "yes"}).status_code == 409
    intro = client.post(f"/api/students/{sid}/introductions").json()["introduction"]
    assert intro and intro["explanation"]
    if intro["plan"]:
        old = intro["plan"]
        r = client.post(f"/api/introductions/{intro['id']}/respond",
                        json={"student_id": sid, "action": "yes_different_plan", "avoid_window": old["window"]}).json()
        assert r["responses"][r["viewer_is"]] == "yes"  # interest in the person kept
        assert r["plan"]["window"] != old["window"]
        assert any(e["kind"] == "plan_change_request" for e in r["events"])


def test_blocked_pair_is_ineligible(client):
    assert client.get("/api/pairs/1/3").json() == {"eligible": False, "reason": "blocked", "p_mutual": None}


def test_voice_deletes_audio(client):
    r = client.post("/api/students/2/checkin/voice", files={"audio": ("a.webm", b"fake", "audio/webm")}).json()
    assert r["audio_deleted"] is True and r["transcript"]


def test_batch_global_beats_or_ties_greedy(client):
    r = client.post("/api/batches", json={"method": "global"}).json()
    assert r["same_edges_totals"]["global"] >= r["same_edges_totals"]["greedy"] - 1e-9


def test_validation_rejects_unknown_fields(client):
    r = client.post("/api/students/1/checkin/confirm", json={"question_id": "checkin_fun", "fields": {"salary": 1}})
    assert r.status_code == 422


def test_beliefs_browse_and_something_different(client):
    b = client.get("/api/students/1/beliefs").json()
    assert set(b["windows"]) and set(b["activities"]) and "sources" in b
    b2 = client.post("/api/students/1/beliefs/override", json={"dim": "window", "key": "fri_eve", "value": 0.05}).json()
    assert b2["windows"]["fri_eve"]["p"] < 0.2
    reset = client.post("/api/students/1/beliefs/reset").json()
    assert reset["overrides"] == {}
    cards = client.get("/api/students/1/browse").json()
    assert len(cards) <= 4
    if cards:
        assert client.post("/api/students/1/browse", json={"candidate_id": cards[0]["id"], "action": "like"}).status_code == 200
    r = client.post("/api/students/2/introductions?slot=different").json()
    if r["introduction"]:
        assert r["introduction"]["slot"] == "something_different"
        assert r["introduction"]["novelty"]["reasons"]
    assert client.get("/api/eval/learning").status_code == 200


def test_profile_values_and_prompts(client):
    r = client.put("/api/students/1/profile", json={
        "about": {"religion": "agnostic", "ethnicity": "Korean"},
        "prefs": {"politics": {"values": ["liberal"], "dealbreaker": False}},
        "prompts": [{"prompt_id": "p_sunday", "text": "A hike and dumplings", "voice": False}]}).json()
    assert r["prompts"][0]["topics"] == ["outdoors", "food"] and "Korean" in r["about"]
    bad = client.put("/api/students/1/profile", json={"prefs": {"ethnicity": {"values": ["x"]}}})
    assert bad.status_code == 422
    v = client.post("/api/students/1/prompts/p_spot/voice", files={"audio": ("a.webm", b"x", "audio/webm")}).json()
    assert v["audio_deleted"] and v["topics"]


def test_prompt_like_updates_taste_now(client):
    r = client.post("/api/students/1/browse", json={"candidate_id": 2, "action": "like", "prompt_id": "p_spot"}).json()
    assert r["prompt_id"] == "p_spot" and r["taste_updated_now"] is True
    b = client.get("/api/students/1/beliefs").json()
    assert "topics" in b


def test_most_compatible_is_cached_per_day(client):
    a = client.get("/api/students/2/most-compatible").json()
    b = client.get("/api/students/2/most-compatible").json()
    if a["pick"]:
        assert a["pick"]["id"] == b["pick"]["id"] and a["pick"]["slot"] == "most_compatible"


def test_we_met_requires_accepted_plan(client):
    intro = client.post("/api/students/2/introductions").json()["introduction"]
    early = client.post(f"/api/introductions/{intro['id']}/met", json={"student_id": 2, "met": True, "see_again": "yes"})
    assert early.status_code == 409
    if intro["plan"]:
        for sid in (2, intro["other_id"]):
            client.post(f"/api/introductions/{intro['id']}/respond", json={"student_id": sid, "action": "yes"})
            client.post(f"/api/introductions/{intro['id']}/plan", json={"student_id": sid, "action": "accept"})
        r = client.post(f"/api/introductions/{intro['id']}/met", json={"student_id": 2, "met": True, "see_again": "yes"}).json()
        assert any(e["kind"] == "met" for e in r["events"])
