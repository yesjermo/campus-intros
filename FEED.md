# Reusing the engine for a social feed

The dating app and a future campus social feed share **infrastructure**, not **data or models**.

## What is shared (`intros/core/`)

| Module | Dating uses it for | Feed would use it for |
|---|---|---|
| `preferences.py` | expiring check-in answers vs permanent profile | session interests ("events this week") vs followed topics |
| `evoi.py` | choosing the one follow-up worth asking | choosing a one-tap preference prompt ("More events or more study tips?") |
| `events.py` | views, yes/pass/timeout, plan feedback | impressions, saves, hides, dwell |
| `models.py` | logistic mutual-interest and plan-acceptance models | logistic P(save) and P(hide) |
| `matching.py` | allocating introductions | not needed (a feed ranks, it doesn't pair) |
| `transcription.py` | voice check-ins | voice search, if ever wanted |

`intros/feed/questions.py` is a working sketch: it runs `core.evoi` unchanged over posts instead of people (`tests/test_feed.py`).

## Question selection on the feed

Same formula, a different item set and outcome scale:

```
value(q) = E_answer[ max_post score(post | state + answer) ]
         - E_answer[ score(current top post | state + answer) ]
         - cost(q)
score(post) = P(save | shown) - λ · P(hide | shown)
```

- **Items** are the candidate posts for the next slot. The current recommendation is the post the feed would show now.
- **Questions** learn topics ("events or study tips?") and formats ("videos or photos?"). A question is asked only when an answer would change what is shown by more than the cost of interrupting. Most sessions should see no question at all.
- **Answer probabilities** start from configured priors and move to logged rates, exactly as in dating.

## Prediction and reranking

1. Two logistic models on feed events only: `P(save | impression)` and `P(hide | impression)`. Features are topic/format match with confirmed preferences, creator follow, post age, and the user's recent save rate, snapshotted at impression time. Chronological holdout, as in dating.
2. Score = `P(save) − λ·P(hide)`, multiplied by a freshness decay `exp(−age/τ)`.
3. Rerank for creator variety: at most *k* posts per creator in any window of *n* (`rerank()` in the sketch), then a light topic-diversity pass.

## Separation rules (enforced, not just intended)

- Every event and model row carries a `domain` (`dating` or `feed`). `core.events.Event` rejects unknown domains, and `guard_domain()` raises if a training set mixes domains.
- Feed tables would be `feed_*`, next to the `dating_*` tables. Registry rows for feed models use `domain='feed'`.
- **Excluded from feed training, always:** dating check-in answers, follow-up answers, introduction outcomes, blocks, transcripts, and audio. Audio is deleted after transcription by default, and transcripts stay in `dating_transcripts`, which no feed job reads.
- A student's dating activity must never be inferable from their feed (no "people you were introduced to" signals).
