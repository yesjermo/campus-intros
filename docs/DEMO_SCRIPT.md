# Campus Intros: backend demo script

A 5–6 minute walkthrough that shows the engine, with the frontends used as windows into it. Say the parts in quotes in your own words; the numbers are what you should see on screen.

All students are fictional and all outcomes are simulated. Say that once at the start and once at the end.

---

## Before you start (about 2 minutes)

Run these in the project folder (`~/Documents/campus-intros`).

```bash
scripts/db.sh start
```

```bash
.venv/bin/uvicorn intros.api.main:app --port 8070
```

In a second terminal:

```bash
.venv/bin/python -m intros.cli reset-demo
```

Then open five browser tabs, in this order:

1. `http://localhost:8070/app` (narrow the window to phone width, or use the browser's device toolbar)
2. `http://localhost:8070/lab`
3. `http://localhost:8070/docs`
4. `http://localhost:8070/dashboard`
5. A terminal in the project folder

Checklist:
- [ ] `http://localhost:8070/api/health` shows `"students": 682`
- [ ] The app's persona picker shows **Mia · Golden Bay**
- [ ] The Lab shows a student and a week slider
- [ ] Have the roadmap deck open in another window in case someone asks "what's next?"

`reset-demo` puts the 12 named personas back to a clean state. Run it again before every demo. (Running `pytest` also resets them.)

---

## The architecture, in one picture (keep it on screen or a slide)

```mermaid
flowchart LR
  App["Student app<br/>/app"] --> API
  Lab["Learning Lab<br/>/lab"] --> API
  Dash["Dashboard<br/>/dashboard"] --> API
  API["FastAPI<br/>one API for every screen"] --> Engine
  subgraph Engine["Engine (Python)"]
    Q["Question choice<br/>expected value of information"]
    M["Outcome models<br/>logistic regression + rules"]
    H["Habits + taste<br/>Beta beliefs, vibe vectors"]
    A["Allocation<br/>max-weight matching / ILP"]
  end
  Engine --> DB[("PostgreSQL<br/>events, feature snapshots,<br/>model registry")]
  CLI["CLI: seed · train · evaluate · learning"] --> DB
```

"Every screen calls the same API. The engine is plain Python, so the API, the simulator and the tests all run the same code. Every introduction stores the features the model saw at that moment, so training never uses information from the future."

---

## 1. The student's view (60 seconds) · tab 1 `/app`

1. Persona: **Mia · Golden Bay**. Click **Start check-in**.
2. Tap **Walk or hike**. The review card opens. Click **Save check-in**.
   - "Anything typed or spoken becomes editable fields first. Nothing reaches ranking until the student confirms it."
3. Question 2: tap **Show me a date idea**.
4. The follow-up appears: **"Would Sunday afternoon work?"** **Stop here; don't answer yet.**
   - "It asks at most one follow-up, and only if the answer could change what we suggest. Why this question? Let's look at the backend."

---

## 2. Why that question (90 seconds) · tab 3 `/docs`

1. Open **GET /api/students/{sid}/next-question**, click **Try it out**.
2. `sid` = `1`, `dry_run` = `true`. Click **Execute**.
3. Point at these fields in the reply (your numbers may differ a little):

| Field | About | Say |
|---|---|---|
| `current_item` | `outdoors@berkeley/sun_aft` | "Right now the best plan is a walk in Downtown Berkeley on Sunday afternoon." |
| scenario `yes` | P ≈ 0.46, plan stays, acceptance ≈ 0.86 | "If she says yes, we keep the plan and it gets more likely to be accepted." |
| scenario `no` | P ≈ 0.39, best becomes a Saturday-evening plan; current plan drops to 0 | "If she says no, the current plan is dead, and we'd switch." |
| `expected_best` − `expected_keep` − `cost` | 0.74 − 0.49 − 0.01 ≈ **0.23** | "That's the value of asking. It's well above the 0.01 threshold, so we ask." |
| `probability_source` | `logged (n=1737)` | "Answer probabilities come from logged answers, and from her own habits once we have them." |
| second question | `q_sat_eve` ≈ 0.07 | "The next-best question is worth far less, so it loses." |

4. Optional contrast: run it again with `sid` = `9` (Joy). The `reason` says **"skipping: best net value −0.010 is below threshold"**.
   - "Joy already told us enough. No question would change her suggestion, so the engine doesn't bother her."

Back to tab 1: answer **No**. The toast shows the plan moving to Saturday evening.

---

## 3. The introduction (45 seconds) · tab 1 `/app`

1. The introduction card shows a person, a short reason list, and an optional plan.
   - "The explanation only uses things both people chose to share."
2. Click **Show me something different**.
   - "A second pick that's new for her (a different school, activity or stage) but still has at least a 25% predicted chance of interest. It's chosen by Thompson sampling: we sample from the model's uncertainty, so we explore where we're unsure instead of at random. Blocks, dealbreakers and discovery settings are applied first and never bent."
3. Optional: **Interested, but a different time** → "Interest in the person is kept; only the plan changes, and that feedback is stored separately."

4. Optional, 30 seconds: **See today's pick** on the home screen. "Most Compatible: one global matching across the city on predicted *mutual* interest, once a day, so the pick is likely to pick her back."
5. Optional, 30 seconds: **Quick look**. "Likes land on a specific answer, like Hinge, and update her taste profile immediately, not overnight." Then, on an introduction with an accepted plan, **We met** → **Would you see them again?** "The strongest signal there is. It counts double."

---

## 4. It learns (90 seconds) · tab 2 `/lab`

1. Pick any student and press **Play**.
   - "This replays 16 simulated weeks. The dot is what the engine believes; the band is how unsure it is; the line is the true habit, which only the simulator knows. Watch the dots move toward the lines and the bands shrink."
2. Point at **This week**: the question asked, the best match, the "Something different" pick, and the "what changed its mind" log.
3. Scroll to **Learning curves** and **Summary**:
   - "Against the best possible matching, the static engine lost 191 expected mutual matches over 16 weeks. Learning with taste refit nightly lost 165; with live taste updates, 161. That's 16% fewer."
   - "Dates that actually happened went from 9.8 to 11.2 per 100 introductions."
   - "Behaviour beats self-description: taste vectors learned from likes and passes add 0.068 AUC; stated values add 0.021; prompt topics add almost nothing."
   - "'Something different' got fewer mutual yeses than the safe pick in this run. Variety has a cost, and I'm reporting it."

4. Optional, 60 seconds: scroll to **Weekly policy: a Markov decision process**.
   - "Matching decides who meets whom. A per-student MDP decides what kind of help each student gets each week: ask a question or not, and which second introduction. Reward is dates that happen, not time in the app."
   -    - Point at the table: "Five learning methods across all four RL families, against today\'s rules and a simple fixed rule. In this simulator the fixed rule wins, because asking questions has a cost. That\'s the result I\'d test first in a pilot."
   - Point at **Judging policies before using them**: "Off-policy evaluation from the logged data ranked them wrong, with an effective sample size of about 5. That's why a real pilot would log action probabilities and test new policies on a small randomized share first."

---

## 5. Allocation (45 seconds) · tab 4 `/dashboard`

1. Scroll to **Allocation**. Point at the benchmark graph: greedy **0.47**, global **0.77**.
   - "Greedy grabs the single best pair first and strands everyone else. Global matching optimizes the whole batch."
2. Click **Compare greedy and global** (1 slot, Bay Area).
   - About 315 students with check-ins and 1,500 eligible pairs in the Bay Area. Greedy ≈ **47**, global ≈ **52**, coverage ≈ 70%.
   - Point at **Blocking pairs**: greedy 0, global about 70. "Greedy is stable, global makes more good matches. That's a real tradeoff, and the engine shows it instead of hiding it."
   - "These totals are sums of predicted probabilities, so they're optimization scores, not promised dates."
3. Optional: switch to **2 slots**. "With more than one slot per person it becomes an integer program."

---

## 6. It's real engineering (30 seconds) · tab 5 terminal

```bash
.venv/bin/python -m pytest -q
```

Expect all tests to pass in about 20 seconds.

"There are tests for the math (the 0.47 vs 0.77 benchmark, the question-value formula), the eligibility rules, extraction, the learning layer, and the API. The whole dataset, the models and both reports rebuild from one seed with `seed`, `train`, `evaluate` and `learning`."

(Don't run `train` or `evaluate` live: `evaluate` takes about 2 minutes.)

---

## Close (15 seconds)

"Everything you saw is simulated with fictional students. The simulation shows the engine works as designed. Whether it helps real students is what the pilot in the roadmap is for."

---

## Short version (2 minutes)

1. App: check in, see the follow-up (30 s)
2. `/docs`: `next-question` for student 1, read the value calculation (45 s)
3. Lab: press Play (30 s)
4. Close with the simulated-results line (15 s)

---

## If something goes wrong

| Problem | Fix |
|---|---|
| Pages load but show errors, or `/api/health` fails | Postgres isn't running: `scripts/db.sh start`, then reload |
| Mia gets no follow-up ("already answered this week's follow-up") | Run `.venv/bin/python -m intros.cli reset-demo` and start the check-in again |
| A page is slow (about half a second per click) | Expected: learned beliefs are rebuilt from the database on each request |
| The introduction is a different person than in rehearsal | Normal: rankings depend on the current check-ins of the 670 simulated students |
| Lab says there is no learning report | Run `.venv/bin/python -m intros.cli learning` (about 2 minutes) before the demo |

---

## Questions you'll probably get

**"Isn't the simulation just confirming your own assumptions?"**
Partly, yes. I built the simulated students, so the results show the machinery works, not that it helps people. That's why the next step is a small real pilot with the analysis plan written down before launch.

**"Why logistic regression and not a neural network?"**
There are a few thousand labeled introductions. A small, calibrated model I can inspect beats a big one I can't, and I can explain every coefficient. The engine is model-agnostic: anything that outputs a probability plugs in.

**"How do you handle cold start?"**
New students and campuses start on hand-set rules and population base rates. Habits and taste vectors take over as behaviour comes in. "Something different" deliberately gives newcomers more exploration.

**"What about privacy and safety?"**
Only in-app actions are used. Students can see, correct and reset what the app learned. Raw voice recordings are deleted after transcription. Blocks, age, and both people's discovery settings are hard filters applied before scoring.

**"What didn't work?"**
Adaptive vs fixed questions is within the margin of error. The learned interest model doesn't beat the hand-set rules on the latest holdout. Thompson sampling hasn't beaten a simpler pick in 16 weeks. All three are in the report.

**"Could this power something other than dating?"**
Yes. Question selection, event logging, model training and evaluation are domain-independent. `FEED.md` shows the same engine choosing questions and ranking posts for a campus feed, with fully separate data.
