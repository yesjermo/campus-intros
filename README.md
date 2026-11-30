# Campus Intros

[![tests](https://github.com/yesjermo/campus-intros/actions/workflows/ci.yml/badge.svg)](https://github.com/yesjermo/campus-intros/actions/workflows/ci.yml)
[![Learning Lab](https://github.com/yesjermo/campus-intros/actions/workflows/pages.yml/badge.svg)](https://yesjermo.github.io/campus-intros/)
![Python 3.12](https://img.shields.io/badge/python-3.12-0e0f12)
![FastAPI · PostgreSQL · scikit-learn](https://img.shields.io/badge/FastAPI%20%C2%B7%20PostgreSQL%20%C2%B7%20scikit--learn-0e0f12)

**[Live Learning Lab](https://yesjermo.github.io/campus-intros/)** · [Roadmap slides](https://yesjermo.github.io/campus-intros/roadmap.html) · [Algorithms walkthrough](#the-math)

An introduction engine for Gen Z college students in the Bay Area and Southern California. Each week it decides **what to ask** (one follow-up, only if it's worth it), **who to introduce** (exact matching over everyone at once), and **when to try something different**, then learns from what students do. Every choice is measured.

The schools are real Bay Area and SoCal campuses (UC Berkeley, Stanford, UCSF, San José State, CCSF, UCLA, USC, UC Irvine, UC San Diego, Pasadena City College); every student is fictional and every result is simulated. The project is not affiliated with or endorsed by any of these universities. A real pilot is the next step.

<table>
<tr>
<td width="32%" valign="top"><img src="docs/img/app.png" alt="Student app on a phone: Hi Mia, a weekly check-in card and glass buttons"></td>
<td valign="top"><img src="docs/img/lab.png" alt="Learning Lab: what the engine believes about one simulated student versus the hidden truth"></td>
</tr>
<tr>
<td valign="top"><sub><b>Student app</b> (<code>/app</code>): one check-in a week, editable answers, Hinge-style prompts.</sub></td>
<td valign="top"><sub><b>Learning Lab</b> (<code>/lab</code>): watch the engine learn one simulated student, week by week.</sub></td>
</tr>
</table>

<!-- auto:headline -->
**Headline results (simulated):**

- **Matching:** global matching gives 108.22 true expected mutual matches per batch vs 100.14 for greedy, and reaches 90.9% of eligible students vs 80.0%.
- **Learning from behaviour:** taste vectors lift prediction accuracy from AUC 0.6802 to 0.7152 (ceiling 0.7999).
- **Reinforcement learning, honestly:** four RL families were compared on a weekly MDP. Winner: fixed rule: never ask a follow-up, give a next-best 2nd intro (no RL). The fixed rule scored 1.132, above every learned policy (best: neural fitted Q (DQN-style) at 1.076) and current rules (0.993). It wins only because of the simulator's assumed question fatigue; the pilot has to measure that cost.

<!-- /auto:headline -->

## How it fits together

```mermaid
flowchart LR
  App["Student app"] --> API
  Lab["Learning Lab"] --> API
  API["FastAPI"] --> Engine
  subgraph Engine["Engine (Python)"]
    Q["Which question?<br/>expected value of information"]
    M["Will they both say yes?<br/>logistic regression + taste vectors"]
    A["Who meets whom?<br/>max-weight matching"]
    X["Something different<br/>Thompson sampling"]
    P["What help this week?<br/>MDP: Q-learning, REINFORCE, actor-critic, model-based"]
  end
  Engine --> DB[("PostgreSQL")]
```

| Algorithm | What it decides | Code |
|---|---|---|
| Expected value of information | whether a follow-up question is worth asking, and which | `intros/core/evoi.py` |
| Logistic regression (vs gradient boosting, neural net) | probability both say yes; probability both accept a plan | `intros/core/models.py`, `intros/dating/methods.py` |
| Matrix factorization ("vibe" vectors) | taste learned from likes, skips, yes and pass, updated live | `intros/core/embeddings.py` |
| Beta / Dirichlet beliefs | each student's habits (free times, activities, budget, prompt topics) | `intros/core/habits.py` |
| Maximum-weight matching / integer program | the weekly introductions across everyone | `intros/core/matching.py` |
| Thompson sampling | "Something different": novel but still likely | `intros/dating/recommender.py` |
| MDP with value-based, policy-based, actor-critic and model-based RL | what help each student gets each week | `intros/core/rl.py`, `intros/dating/policy_sim.py` |

**Pages:** `/app` (student app), `/lab` (Learning Lab), `/dashboard` (evaluation), `/docs` (API). **Docs:** [design system](DESIGN.md), [demo script](docs/DEMO_SCRIPT.md), [Gen Z pilot data plan](docs/GENZ_DATA_PLAN.md), [roadmap slides](docs/roadmap.html), [feed reuse](FEED.md).

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # Python 3.12
```

```bash
scripts/db.sh init                       # local PostgreSQL 16 on port 5433 (or set DATABASE_URL)
```

```bash
.venv/bin/alembic upgrade head           # migrations
```

```bash
.venv/bin/python -m intros.cli seed      # 10 campuses, ~750 simulated students, 12 personas, 12 weeks of learning-engine history
```

```bash
.venv/bin/python -m intros.cli train     # taste vectors + logistic models (chronological holdout) → model_registry
```

```bash
.venv/bin/python -m intros.cli evaluate  # simulated experiments → reports/evaluation.json (about 2 minutes)
```

```bash
.venv/bin/python -m intros.cli learning  # 16-week learning simulation → reports/learning.json (about 2 minutes)
```

```bash
.venv/bin/python -m intros.cli policy    # weekly MDP, all four RL families → reports/policy.json (about 3 minutes)
```

```bash
.venv/bin/python -m intros.cli methods   # compare models, matching, RL; deploy the winners → reports/methods.json
```

```bash
.venv/bin/uvicorn intros.api.main:app --port 8070
```

Other commands: `python -m intros.cli benchmark`, `python -m intros.cli scenarios`, `python -m intros.cli reset-demo`, and `pytest` (the API tests need the seeded database).

Everything is reproducible from `--seed` (default 7). Draws use common random numbers keyed by (seed, week, person or pair, purpose).

## Layout

```
intros/core/        reusable: evoi.py, matching.py, models.py, preferences.py, events.py, transcription.py
intros/dating/      domain, eligibility, extraction, questions, scoring, recommender, simulate, experiment, personas
intros/feed/        sketch of the same question selection on a feed (see FEED.md)
intros/api/main.py  FastAPI
intros/db.py        SQLAlchemy schema; migrations/ holds Alembic
web/                app.html (student app), lab.html (Learning Lab), dashboard.html (evaluation),
                    base.css (shared design system), glass.js (pointer light on glass panes)
reports/            simulated results the Lab and dashboard read; scripts/ rebuilds the README blocks and the Pages site
docs/               demo script, Gen Z pilot data plan, roadmap slides, screenshots
tests/              engine, feed, API tests + a hand-labeled extraction set
```

## Design

The interface is minimal and glassy, in three colours: **white** (the page and its panels), **clear glass** (secondary buttons, chips, toggles) and **black glass** (primary actions and selected states). Both glasses are glossy: a specular highlight across the top, a bright rim and a soft lower reflection. Dark mode swaps them. Headlines and prompt answers are set in Newsreader, the interface in DM Sans, a Hinge-style pairing. Every control is at least 44px tall and responds to hover, press and keyboard focus. Tokens, components and motion rules are in [DESIGN.md](DESIGN.md).

## Product flow

- **Eligibility** (`dating/eligibility.py`), applied before an edge exists: age 18+ (also a DB check constraint), verified student, not paused, no block in either direction, mutual gender interest, both age ranges, and **both** discovery settings (own campus / nearby schools / citywide). Academic stage is stored separately from age. It is a soft preference unless a user makes it a dealbreaker.
- **Check-in**: two questions ("What sounds fun this week?", "Would you rather chat first or see a date idea?"). Each takes a one-tap answer, a short typed answer, or a voice note through a configurable adapter (`TRANSCRIBER=mock|openai|none`). Raw audio is deleted after transcription unless `KEEP_RAW_AUDIO=true`. Typed and voice answers become **proposed** fields on an editable review card. Only confirmed fields reach ranking. Ambiguous phrases ("this weekend", "Sunday" with no time) stay unset. Check-in answers expire after 7 days; profile preferences don't.
- **One follow-up at most**, and only when its value clears the threshold.
- **Introduction**: a person, plus a plan (activity, broad area, time window) when both opted in, and an explanation built only from fields both people chose to share.
- **"Interested, different plan"** records `yes` for the person and a separate `plan_change_request`, then re-plans without the rejected window.

## The math

### Expected value of information (`core/evoi.py`)

For each open question with answers *a* (including skip) and probabilities *p(a)*:

```
question_value = Σ_a p(a)·max_i f(i | s_a)  −  Σ_a p(a)·f(r0 | s_a)  −  cost
```

*r0* is the current best item, scored under the same answer scenarios, so the gross gain is never negative. Plan questions compare plans on plan-acceptance probability; person questions compare candidates on mutual-interest probability. Cost (`QUESTION_COST`, default 0.01) and threshold (`QUESTION_MIN_GAIN`, 0.01) are configurable. Answer probabilities start from configured priors (overridable in `config/question_priors.json`) and switch to a Dirichlet-smoothed logged rate after `MIN_LOGGED_ANSWERS` (30). The dashboard shows each question's answers, gains and the selected question.

### Outcome models (`dating/scoring.py`, `core/models.py`)

- Rules baselines for cold start (new users and campuses).
- **Mutual interest**: P(both say yes within the 72-hour window | both viewed). Views, passes and timeouts are recorded separately.
- **Plan acceptance**: P(both accept plan p | mutual interest, both saw p), with per-person availability, activity preference, budget, travel and area features (aggregated as min/max across the pair).
- Plan display is fixed by policy for the initial experiment: a plan is shown when both opted in and neither asked to chat first. The interest model conditions only on `plan_shown`. Allocation uses mutual interest; plan choice uses plan acceptance. A planning introduction is scored with the product of the two conditionals.
- Training uses scikit-learn on **feature snapshots stored at recommendation time**, with a chronological split by week. Only introductions whose window has closed count.

### Allocation (`core/matching.py`)

Eligible pairs form an undirected graph weighted by mutual interest. One slot uses exact maximum-weight matching (NetworkX); several slots use a binary integer program (PuLP/CBC) with per-user capacity and one introduction per pair per batch. Edges below `MIN_EDGE_SCORE` are dropped, so users can stay unmatched.

**Benchmark** (`python -m intros.cli benchmark`): A–B 0.42, A–C 0.39, B–D 0.38, C–D 0.05. Greedy takes A–B and then C–D for **0.47**. Global matching takes A–C and B–D for **0.77**. These totals are illustrative optimization scores.

## Simulated results

<!-- auto:evaluation -->
**All numbers below are simulated** (seed 7, 756 fictional students, evaluation 13-20, common random numbers across arms). Rates are per 100 assigned introductions with 95% Wilson intervals.

| Arm | Assigned | Mutual yes /100 | Accepted plans /100 | View rate % | Eligible coverage % | Follow-ups per check-in |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive follow-up, plan-aware, global (base) | 1699 | 28.9 (26.8–31.1) | 10.7 (9.3–12.3) | 76.7 | 78.3 | 0.52 |
| Fixed follow-up, same budget (always q_sun_aft) | 1701 | 27.7 (25.6–29.9) | 10.7 (9.3–12.3) | 76.9 | 78.3 | 0.91 |
| Check-in only, no follow-up | 1702 | 28.2 (26.1–30.4) | 9.2 (7.9–10.7) | 77.3 | 78.3 | 0.00 |
| Profile-only ranking | 1774 | 22.6 (20.7–24.6) | 7.0 (5.9–8.3) | 75.8 | 83.7 | 0.51 |
| Greedy allocation | 1485 | 31.4 (29.1–33.9) | 11.7 (10.2–13.5) | 76.6 | 66.2 | 0.54 |

Models on a chronological holdout: mutual interest AUC 0.6402 (rules 0.6419); plan acceptance AUC 0.7357 (rules 0.6891). The learned models are better calibrated (lower log loss) in both.

<!-- /auto:evaluation -->

## Learning engine: habits, taste and "Something different"

The engine learns from what each student does in the app and uses it two ways:

- **More accurate:** a better best match.
- **More varied:** a labeled "Something different" introduction that is new for the student but still likely to interest them.

| Piece | Code | What it does |
|---|---|---|
| **Habits** | `core/habits.py`, `dating/learning.py` | Per-student Beta beliefs for each time slot and activity, plus a Dirichlet belief for budget. They start at population rates and update from check-ins, follow-up answers, and plans accepted, moved or declined. Evidence fades with a 90-day half-life. Beliefs replace population base rates wherever nothing is confirmed, and they personalise the follow-up's answer probabilities: a confident habit makes its question nearly worthless. |
| **Taste vectors** | `core/embeddings.py` | `logit P(u likes v) = μ + pickiness_u + appeal_v + vibe_u·vibe_v`, fit by L-BFGS with L2 on browse likes/skips and introduction yes/pass. The vibe dot product is a mutual-interest feature that captures chemistry no profile field describes. A shared (symmetric) vibe vector learned far better from a few dozen signals per student than separate liker/liked vectors (AUC ~0.62 vs ~0.55 in our check). |
| **Posterior + Thompson sampling** | `core/models.py` | Logistic models store a Laplace posterior covariance. `predict_sample` draws each pair's logit from the posterior predictive, with extra variance for students the taste model has seen little of. |
| **Something different** | `Engine.something_different` | The candidate must be novel (a new activity, school, stage, or interests unlike past introductions) and have predicted interest ≥ 0.25. The pick is the highest Thompson draw. Blocks, dealbreakers and discovery settings are applied first and never bent. |
| **Transparency** | `/api/students/{id}/beliefs` | Students see each belief with its uncertainty band and a "what changed our mind" log. They can correct a belief ("Usually free / Usually busy / Let it learn") or wipe learned habits. Only in-app actions are used. |

<!-- auto:learning -->
**Learning Lab** (`/lab`, `python -m intros.cli learning`): five policies replay 16 weeks from a cold start on 505 students, two introductions per student per week. Pick a tracked student and press Play.

What the simulation shows (simulated, seed 7):

- **Regret** against the best possible matching: static 294.62, learning with nightly taste refits 229.94, learning with live taste updates 235.93.
- **Dates that happened** ("We met"): 8.3 per 100 introductions (static) vs 8.7 (learning).
- **What adds accuracy** (held-out AUC): 0.646 → +habits 0.639 → +stated values 0.6568 → +prompt-topic likes 0.6802 → +taste vectors 0.7152; ceiling 0.7999.
- **"Something different"**: 139 novel mutual matches; its picks got 26.7 mutual yeses per 100 vs 25.4 for the safe next-best pick.

<!-- /auto:learning -->

### Hinge-style features

| Feature | Where | What it does |
|---|---|---|
| **"We met"** | `POST /api/introductions/{id}/met` | After both accept a plan, each person says whether they met and would see the other again (private). It's the strongest signal: a double-weight taste update, and the plan's time and activity become habits. |
| **Likes on a specific prompt** | `POST /api/students/{id}/browse` with `prompt_id` | A like lands on one answer, so the engine learns which *topics* a student is drawn to (`topic` habits → `topic_affinity` feature). |
| **Live taste updates** | `core/embeddings.py` `online_update`, `dating_taste_live` | Every like, skip, yes and pass moves that student's vibe vector immediately. The nightly `train` refits everything and clears the live table. |
| **Daily Most Compatible** | `GET /api/students/{id}/most-compatible` | One global matching on predicted *mutual* interest across the city, computed once a day (about 2 s) and cached, so the pick is likely to pick you back. |
| **Stated values** | `PUT /api/students/{id}/profile` | Religion, politics and family plans: self-described, optional, soft unless marked a dealbreaker. Unstated is never a mismatch. Ethnicity can be shown but is never a filter or a feature. Nothing is inferred. |
| **Voice prompts** | `POST /api/students/{id}/prompts/{prompt_id}/voice` | Transcribed and returned for review, not saved. Topics come from the words only. Audio is deleted after transcription. |

## Weekly policy: a Markov decision process (`dating/policy_sim.py`, `core/rl.py`)

Global matching decides **who** meets whom. A per-student weekly MDP decides **what kind of help** each student gets:

- **Actions (6):** ask a follow-up or not, crossed with the second introduction: none, the next best, or "Something different".
- **State:** how much the engine knows about the student's schedule, how many taste signals it has, weeks since a mutual yes, pass streak, and questions asked in the last 3 weeks.
- **Reward:** +1 per date that happened, +0.3 per mutual yes, −0.05 per question. Time in the app is deliberately not rewarded.
- **Dynamics** (simulator assumptions, labelled as such): questions lower next week's check-in chance, and students give up more often after streaks of passes and extra questions.

**How it's learned, the way a pilot would do it:**
1. Log weeks under a uniformly random policy with known action probabilities (uniformly random actions over 6 simulated populations (7830 transitions)).
2. Learn offline: **tabular Q-learning** (an interpretable table of state → best action) and **neural fitted Q**, the batch form of DQN (a network estimates Q, trained against a frozen previous copy of itself over the whole log).
3. Estimate each new policy's value from the log alone with **weighted importance sampling**.
4. Run every policy on unseen simulated populations.

`python -m intros.cli policy` (about 2 minutes) writes `reports/policy.json`, stores the tabular policy in `model_registry` (role `policy`), and powers the Policy section of `/lab`. `GET /api/students/{id}/policy` returns what the learned policy would do for a student now.

<!-- auto:policy -->
**Results (simulated, 3 unseen simulated populations x 12 weeks, the same ones for every policy):**

| Policy | Family | Return per student (per population) | Questions per check-in | Still active at end % |
|---|---|---|---:|---:|
| random | baseline | 0.769 (0.837, 0.694, 0.777) | 0.329 | 48.1 |
| current rules | baseline | 0.993 (0.935, 0.901, 1.142) | 0.368 | 52.6 |
| current rules + something different | baseline | 0.711 (0.649, 0.649, 0.835) | 0.415 | 46.4 |
| fixed: never ask, next-best 2nd | baseline | 1.132 (1.172, 1.036, 1.187) | 0.0 | 49.4 |
| tabular Q-learning | value-based | 1.06 (1.122, 1.012, 1.045) | 0.079 | 49.3 |
| neural fitted Q (DQN-style) | value-based (deep) | 1.076 (1.144, 0.994, 1.091) | 0.057 | 49.6 |
| off-policy REINFORCE | policy-based | 0.895 (0.899, 0.902, 0.884) | 0.0 | 44.0 |
| advantage-weighted actor-critic | actor-critic | 0.831 (0.856, 0.763, 0.874) | 0.173 | 46.2 |
| pessimistic model-based planning | model-based | 0.844 (0.833, 0.79, 0.91) | 0.439 | 51.0 |

Deployed: **fixed: never ask, next-best 2nd** (fixed rule (no learning)). Rule: highest mean return among learned policies and the fixed rule, counting only those that beat current rules on every unseen population.

<!-- /auto:policy -->

## Which method wins where (`dating/methods.py`, `python -m intros.cli methods`)

<!-- auto:methods -->
Every method family was compared on the same simulated data; the winner for each outcome is deployed automatically. **All simulated.**

| Outcome | Deployed choice | Why |
|---|---|---|
| Accuracy: mutual interest | **logistic regression** | lowest log loss (0.6657, AUC 0.6418), calibration error 0.0581 |
| Accuracy: plan acceptance | **logistic regression** | lowest log loss (0.5259, AUC 0.7985), calibration error 0.1033 |
| Matchmaking: who meets whom | **global maximum-weight matching** | 108.22 vs 100.14 TRUE expected mutual matches per batch, coverage 90.9% vs 80.0%, 491.7 ms per batch. Greedy is stable (0.0 blocking pairs vs 92.8). |
| Unique features: variety without losing matches | **Thompson sampling above a 25% interest floor, used only when the weekly policy chooses it** | always-on novel picks got 27.0 mutual/100 vs 25.4 for the safe pick, so novelty needs a policy deciding when |
| Sequential decisions: weekly policy | **fixed rule: never ask a follow-up, give a next-best 2nd intro (no RL)** | the fixed rule scored 1.132, above every learned policy (best: neural fitted Q (DQN-style) at 1.076) and current rules (0.993). It wins only because of the simulator's assumed question fatigue; the pilot has to measure that cost. |

**Accuracy: mutual interest** (train n=1968, holdout n=406; lower log loss is better):

| Model | Log loss | AUC | Brier | Calibration error | Fit s |
|---|---:|---:|---:|---:|---:|
| rules (hand-set) | 0.7539 | 0.6307 | 0.2658 | 0.1655 | 0.0 |
| logistic regression | 0.6657 | 0.6418 | 0.2363 | 0.0581 | 0.099 |
| gradient boosting | 0.6883 | 0.6437 | 0.2425 | 0.0726 | 0.532 |
| neural network | 0.6702 | 0.6265 | 0.2389 | 0.0523 | 0.064 |

**Accuracy: plan acceptance** (train n=775, holdout n=164; lower log loss is better):

| Model | Log loss | AUC | Brier | Calibration error | Fit s |
|---|---:|---:|---:|---:|---:|
| rules (hand-set) | 0.8955 | 0.7481 | 0.2924 | 0.2842 | 0.0 |
| logistic regression | 0.5259 | 0.7985 | 0.1756 | 0.1033 | 0.003 |
| gradient boosting | 0.6028 | 0.7254 | 0.2039 | 0.0974 | 0.357 |
| neural network | 0.553 | 0.8154 | 0.184 | 0.1399 | 0.026 |

**Matchmaking** (same edges, scored against the simulator's true preferences): global 108.22 vs greedy 100.14 true expected mutual matches per batch; coverage 90.9% vs 80.0%; greedy is stable (0.0 blocking pairs vs 92.8).

<!-- /auto:methods -->

### Gen Z features

| Feature | Evidence | Where |
|---|---|---|
| Alcohol-free plans by default; a bar is never suggested to someone who said they don't drink | Hinge 2025 Gen Z report: 67% want connections that don't rely on alcohol; only 21% of younger Gen Z want to drink on a first date | `drinking` (self-described), `alcohol_fit` plan feature, feasibility rule; simulated students: 67% prefer sober first dates |
| Conversation starters on a mutual match, from both people's prompts | Hinge 2025: 84% want deeper connection; many hesitate to start | `profile.conversation_starter`, shown on mutual matches |
| Voice answers on prompts | Hinge 2025: 35% of Gen Z users want more voice notes | voice prompts (built earlier) |
| Group hangout for a first meet | weak, unsourced statistics only | opt-in toggle; **a hypothesis for the pilot**, not a claim |

## API examples

```bash
curl -s localhost:8070/api/students/1/checkin/extract -H 'content-type: application/json' \
  -d '{"text":"not coffee, maybe a hike sunday afternoon under $10"}'
# → proposed fields, NOT saved: {"activity":["outdoors"],"availability":{"sun_aft":true},"budget":"low"}
```

```bash
curl -s localhost:8070/api/students/1/checkin/confirm -H 'content-type: application/json' \
  -d '{"question_id":"checkin_fun","fields":{"activity":["outdoors"]},"source":"text"}'
```

```bash
curl -s "localhost:8070/api/students/1/next-question?dry_run=true"     # EVOI breakdown and decision
```

```bash
curl -s localhost:8070/api/students/1/followup -H 'content-type: application/json' -d '{"question_id":"q_sun_aft","answer":"no"}'
```

```bash
curl -s -X POST localhost:8070/api/students/1/introductions
```

```bash
curl -s localhost:8070/api/introductions/ID/respond -H 'content-type: application/json' \
  -d '{"student_id":1,"action":"yes_different_plan","avoid_window":"sun_aft"}'
```

```bash
curl -s localhost:8070/api/batches -H 'content-type: application/json' -d '{"method":"global","slots":2,"city":"Bay Area"}'
```

Learning: `GET /api/students/{id}/beliefs`, `POST .../beliefs/override` `{dim, key, value}`, `POST .../beliefs/reset`, `GET|POST /api/students/{id}/browse`, `POST /api/students/{id}/introductions?slot=different`, `GET /api/eval/learning`.

Also available: `/api/pairs/{a}/{b}` (eligibility and reason), `/api/students/{id}/blocks`, `/api/students/{id}/settings`, `/api/students/{id}/checkin/voice` (multipart), `/api/introductions/{id}/plan`, `/api/eval/report`, `/api/eval/benchmark`, `/api/eval/scenarios`, `/api/models`, `/api/metrics/live`.

## Demonstrations (`/api/eval/scenarios`, `tests/test_engine.py`)

Personas are fictional (Mia at UC Berkeley in Berkeley, Ethan at Stanford University in Palo Alto, and others). Each scenario runs through the real engine:

1. A text check-in is extracted, edited on the review card, then saved. Nothing ranks before confirmation, and "this weekend" stays unset.
2. An adaptive follow-up ("Would Sunday afternoon work?") changes the plan when the answer is no.
3. Joy has availability and activity confirmed, so every open question is worth less than its cost and the engine skips it.
4. A cross-campus introduction (Berkeley and Stanford) is allowed by both "nearby" settings. Leo (City College of San Francisco, own campus only) is excluded.
5. "Interested, different plan" keeps the person and moves the plan to another window.
6. A block, a stage dealbreaker, a stage *preference* that is not a dealbreaker, expired availability (Ryan), and fully skipped check-ins (Sam) are all handled.

## Data model (PostgreSQL)

`dating_institutions`, `dating_students` (permanent preferences, academic stage apart from age), `dating_checkin_fields` (expiring, confirmed, superseded), `dating_transcripts` (review status, `audio_deleted`), `dating_blocks`, `dating_batches`, `dating_introductions` (feature snapshots, outcomes, re-plans), `dating_intro_events` (view / yes / pass / timeout / plan_accept / plan_decline / plan_change_request), `dating_browse_events` (like / skip), habit corrections and reset time on `dating_students`, `slot` and `novelty` on introductions, and domain-keyed engine tables `question_events`, `model_registry`, `eval_reports`.

## Reuse for a social feed

See [FEED.md](FEED.md). The feed keeps separate data and models, and never trains on dating answers or recordings.

## Limits

- The simulator encodes assumptions; its results show the machinery works, not that it helps people. Measure outcomes with a real pilot, with the same metrics and a pre-registered analysis.
- Extraction is rule-based. The hand-labeled set was used while writing the rules, so treat it as a development set.
- The demo has no authentication; `student_id` is passed in requests.
- Learned beliefs are rebuilt from the database on each request (about 0.5 s). A real service would cache them and update them incrementally.
- Learned habits go beyond the original rule "use only confirmed fields in ranking": they are probabilities the student can see, correct and reset, and confirmed fields always override them.
