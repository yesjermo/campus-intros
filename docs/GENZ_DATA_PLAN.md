# Gen Z pilot: what to collect, and how

Campus Intros is designed for Gen Z college students (18+). Today every number comes from a simulator. This plan covers how to collect the real data that would replace it: what to log so every model in the repo can be trained and judged, what never to collect, and which Gen Z design choices the pilot should test.

## Who and how

- **Participants:** students 18 or older at one campus, verified by student email. 50–150 for a first pilot (see sample sizes below). Recruit through clubs and orientation channels, not through ads targeting demographics.
- **Consent:** a plain-language consent screen before the first check-in. Say what is logged, why, how long it is kept, and how to delete it. Participation is optional and can stop any time with one tap.
- **Ethics approval:** ask your school's research ethics office (often called the IRB) whether the pilot counts as research with human subjects. It very likely does if results will be published or presented. Get approval before recruiting.
- **Age:** 18+ is a hard database constraint (`dating_students.age >= 18`). Keep it.

## What to log (the schema already exists)

| Data | Table | Why the models need it |
|---|---|---|
| Every introduction **with the features the model saw at that moment** | `dating_introductions.x_interest`, `x_plan` | Chronological training without leaking the future |
| Views, yes, pass, timeout, separately | `dating_intro_events` | Mutual-interest labels, defined "given both viewed" |
| Plan accept, decline, "different time" | `dating_intro_events` | Plan-acceptance model and habit learning |
| "We met" and "would see again" | `met_a/b`, `again_a/b` | The outcome that matters most |
| Likes and skips, including **which prompt** | `dating_browse_events` | Taste vectors and topic affinity |
| Follow-up questions asked, answered or skipped | `question_events` | Answer-probability estimates for question selection |
| **The probability of every logged action** | add `propensity` to introductions and question events | Required to judge a new policy (Q-learning, actor-critic, any of them) from logged data before students see it. Without this, off-policy evaluation is impossible. |
| Weekly active / gave up | derived from check-ins | Retention, and the churn the weekly policy optimizes against |

**Randomize a small share on purpose.** Keep about 10% of weekly decisions random, logged with their probability. That makes the data usable for the reinforcement-learning methods and for honest A/B comparisons. Our simulation found off-policy estimates unreliable when they rest on only 4–6 effective trajectories, so the randomized share has to be planned, not hoped for.

## What never to collect

- No inferred demographics: nothing guessed from photos, names, voice or behaviour.
- No raw audio: voice is transcribed, reviewed by the student, then deleted (`KEEP_RAW_AUDIO=false`).
- No precise location: broad area only.
- No activity outside the app: no contacts, no other apps, no device tracking.
- Ethnicity is display-only and never used for matching (enforced in code).
- No message content in training data unless a separate, explicit opt-in is added later.

## Gen Z design choices to test in the pilot

| Choice | Evidence | Status in the app |
|---|---|---|
| Alcohol-free first dates by default; never suggest a bar to someone who said they don't drink | Hinge's 2025 Gen Z report: 67% want connections that don't rely on alcohol; only 21% of younger Gen Z prefer to drink on a first date | Built: `drinking` self-description, `alcohol_fit` plan feature, bars infeasible for "doesn't drink" |
| Voice answers on prompts | Hinge 2025: 35% of Gen Z users want more voice notes from matches | Built: voice prompts, transcript reviewed, audio deleted |
| Conversation starters on a mutual match, built from both people's prompts | Hinge 2025: 84% want deeper connection, but many hesitate to start deep conversations | Built: `conversation_starter` shown on mutual matches |
| Budget-aware plans | Surveys report Gen Z daters are cost-conscious | Built: budget field and plan feasibility |
| Group hangout for a first meet | Only weak, unsourced statistics exist | **Hypothesis**: opt-in toggle built; measure uptake and outcomes before claiming anything |

## Pilot measures and sample size

The roadmap's pilot metrics apply: mutual yes rate, plans accepted, "we met", view rate, questions per check-in, week-4 retention, safety reports.

Rough sample sizes for comparing two policies on the mutual yes rate (two-sided, 5% significance, 80% power):

| Difference to detect | Introductions per arm |
|---|---|
| 30% → 40% | about 360 |
| 30% → 35% | about 1,380 |

With 100 students and 2 introductions a week, 6 weeks gives about 600 introductions per arm. That's enough to detect a large effect, not a small one. Say this in any pitch.

## Retention and deletion

- Delete check-in answers after 7 days of expiry plus the analysis window. Keep feature snapshots only, linked by a random study ID.
- One-tap "delete everything" removes the student's rows and their taste vector, and triggers a refit.
- Keep the analysis dataset for the length of the approved study only.

## Sources

- Hinge, 2025 Gen Z D.A.T.E. Report: https://hinge.co/newsroom/2025-GenZ-Report
- Hinge, Dry January / alcohol-free dating: https://hinge.co/newsroom/dry-january
- Match Group, Gen Z dating trends: https://mtch.com/news/gen-z-dating-trends-what-match-groups-research-reveals-about-the-future-of-connection/
