# Campus Intros

[![tests](https://github.com/yesjermo/campus-intros/actions/workflows/ci.yml/badge.svg)](https://github.com/yesjermo/campus-intros/actions/workflows/ci.yml)
**[Live Learning Lab](https://yesjermo.github.io/campus-intros/)** · [Roadmap slides](https://yesjermo.github.io/campus-intros/roadmap.html) · [Algorithms walkthrough](#the-math)

An introduction engine for Gen Z college students in the Bay Area and Southern California. Each week it decides **what to ask** (one follow-up, only if it's worth it), **who to introduce** (exact matching over everyone at once), and **when to try something different**, then learns from what students do. Every choice is measured.

All schools and students are fictional (the schools are modeled on big Bay Area and SoCal campuses, in real neighbourhoods), and every result is simulated. A real pilot is the next step.

![Learning Lab: beliefs about one simulated student moving toward their true routine](docs/img/lab.png)

<!-- auto:headline -->
**Headline results (simulated):**

- **Matching:** global matching gives 95.75 true expected mutual matches per batch vs 89.21 for greedy, and reaches 89.7% of eligible students vs 80.7%.
- **Learning from behaviour:** taste vectors lift prediction accuracy from AUC 0.6599 to 0.7293 (ceiling 0.7911).
- **Reinforcement learning, honestly:** four RL families were compared on a weekly MDP. Winner: fixed rule: never ask a follow-up, give a next-best 2nd intro (no RL). the fixed rule scored 1.054, above every learned policy (best: neural fitted Q (DQN-style) at 0.953) and current rules (0.883). It wins only because of the simulator's assumed question fatigue; the pilot has to measure that cost.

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
.venv/bin/python -m intros.cli seed      # 6 institutions, 670 simulated students, 12 personas, 12 weeks of learning-engine history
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
web/                app.html, dashboard.html, base.css
tests/              engine, feed, API tests + a hand-labeled extraction set
```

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
**All numbers below are simulated** (seed 7, 688 fictional students, evaluation 13-20, common random numbers across arms). Rates are per 100 assigned introductions with 95% Wilson intervals.

| Arm | Assigned | Mutual yes /100 | Accepted plans /100 | View rate % | Eligible coverage % | Follow-ups per check-in |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive follow-up, plan-aware, global (base) | 1370 | 26.9 (24.7–29.3) | 8.4 (7.0–10.0) | 75.3 | 74.5 | 0.51 |
| Fixed follow-up, same budget (always q_sun_aft) | 1370 | 25.3 (23.0–27.6) | 7.7 (6.4–9.2) | 74.7 | 74.6 | 0.91 |
| Check-in only, no follow-up | 1372 | 26.7 (24.5–29.2) | 7.2 (6.0–8.7) | 75.7 | 74.7 | 0.00 |
| Profile-only ranking | 1415 | 24.0 (21.8–26.3) | 6.7 (5.5–8.1) | 73.7 | 79.8 | 0.49 |
| Greedy allocation | 1209 | 27.8 (25.3–30.4) | 8.9 (7.5–10.7) | 76.1 | 63.0 | 0.54 |

Models on a chronological holdout: mutual interest AUC 0.6762 (rules 0.6782); plan acceptance AUC 0.712 (rules 0.6892). The learned models are better calibrated (lower log loss) in both.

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
**Learning Lab** (`/lab`, `python -m intros.cli learning`): five policies replay 16 weeks from a cold start on 460 students, two introductions per student per week. Pick a tracked student and press Play.

What the simulation shows (simulated, seed 7):

- **Regret** against the best possible matching: static 203.82, learning with nightly taste refits 182.95, learning with live taste updates 166.6.
- **Dates that happened** ("We met"): 8.0 per 100 introductions (static) vs 9.0 (learning).
- **What adds accuracy** (held-out AUC): 0.5718 → +habits 0.5688 → +stated values 0.5987 → +prompt-topic likes 0.6599 → +taste vectors 0.7293; ceiling 0.7911.
- **"Something different"**: 100 novel mutual matches; its picks got 24.0 mutual yeses per 100 vs 24.6 for the safe next-best pick.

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
| random | baseline | 0.772 (0.616, 0.796, 0.904) | 0.303 | 50.2 |
| current rules | baseline | 0.883 (0.847, 0.871, 0.93) | 0.345 | 51.3 |
| current rules + something different | baseline | 0.69 (0.61, 0.743, 0.717) | 0.392 | 48.8 |
| fixed: never ask, next-best 2nd | baseline | 1.054 (1.064, 1.0, 1.098) | 0.0 | 51.6 |
| tabular Q-learning | value-based | 0.896 (0.821, 0.856, 1.012) | 0.145 | 51.7 |
| neural fitted Q (DQN-style) | value-based (deep) | 0.953 (0.898, 0.937, 1.025) | 0.189 | 51.8 |
| off-policy REINFORCE | policy-based | 0.868 (0.802, 0.804, 0.997) | 0.0 | 49.0 |
| advantage-weighted actor-critic | actor-critic | 0.92 (0.853, 0.838, 1.07) | 0.005 | 48.3 |
| pessimistic model-based planning | model-based | 0.872 (0.827, 0.834, 0.954) | 0.152 | 50.2 |

Deployed: **fixed: never ask, next-best 2nd** (fixed rule (no learning)). Rule: highest mean return among learned policies and the fixed rule, counting only those that beat current rules on every unseen population.

<!-- /auto:policy -->

## Which method wins where (`dating/methods.py`, `python -m intros.cli methods`)

<!-- auto:methods -->
Every method family was compared on the same simulated data; the winner for each outcome is deployed automatically. **All simulated.**

| Outcome | Deployed choice | Why |
|---|---|---|
| Accuracy: mutual interest | **logistic regression** | lowest log loss (0.6468, AUC 0.6762), calibration error 0.0406 |
| Accuracy: plan acceptance | **logistic regression** | lowest log loss (0.6101, AUC 0.712), calibration error 0.0437 |
| Matchmaking: who meets whom | **global maximum-weight matching** | 95.75 vs 89.21 TRUE expected mutual matches per batch, coverage 89.7% vs 80.7%, 346.9 ms per batch. Greedy is stable (0.0 blocking pairs vs 67.0). |
| Unique features: variety without losing matches | **Thompson sampling above a 25% interest floor, used only when the weekly policy chooses it** | always-on novel picks got 25.1 mutual/100 vs 24.6 for the safe pick, so novelty needs a policy deciding when |
| Sequential decisions: weekly policy | **fixed rule: never ask a follow-up, give a next-best 2nd intro (no RL)** | the fixed rule scored 1.054, above every learned policy (best: neural fitted Q (DQN-style) at 0.953) and current rules (0.883). It wins only because of the simulator's assumed question fatigue; the pilot has to measure that cost. |

**Accuracy: mutual interest** (train n=1674, holdout n=345; lower log loss is better):

| Model | Log loss | AUC | Brier | Calibration error | Fit s |
|---|---:|---:|---:|---:|---:|
| rules (hand-set) | 0.688 | 0.6782 | 0.243 | 0.1276 | 0.0 |
| logistic regression | 0.6468 | 0.6762 | 0.2265 | 0.0406 | 0.107 |
| gradient boosting | 0.6974 | 0.6272 | 0.2473 | 0.0921 | 0.545 |
| neural network | 0.6566 | 0.6645 | 0.2309 | 0.059 | 0.078 |

**Accuracy: plan acceptance** (train n=590, holdout n=147; lower log loss is better):

| Model | Log loss | AUC | Brier | Calibration error | Fit s |
|---|---:|---:|---:|---:|---:|
| rules (hand-set) | 0.9991 | 0.6892 | 0.3197 | 0.3071 | 0.0 |
| logistic regression | 0.6101 | 0.712 | 0.2107 | 0.0437 | 0.003 |
| gradient boosting | 0.7508 | 0.6387 | 0.2455 | 0.1658 | 0.378 |
| neural network | 0.6215 | 0.6878 | 0.2165 | 0.062 | 0.023 |

**Matchmaking** (same edges, scored against the simulator's true preferences): global 95.75 vs greedy 89.21 true expected mutual matches per batch; coverage 89.7% vs 80.7%; greedy is stable (0.0 blocking pairs vs 67.0).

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

Personas are fictional (Mia at Golden Bay University in Berkeley, Ethan at Lake Merritt College in Oakland, and others). Each scenario runs through the real engine:

1. A text check-in is extracted, edited on the review card, then saved. Nothing ranks before confirmation, and "this weekend" stays unset.
2. An adaptive follow-up ("Would Sunday afternoon work?") changes the plan when the answer is no.
3. Joy has availability and activity confirmed, so every open question is worth less than its cost and the engine skips it.
4. A cross-campus introduction (Golden Bay and Lake Merritt) is allowed by both "nearby" settings. Leo (Richmond District Community College, own campus only) is excluded.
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
