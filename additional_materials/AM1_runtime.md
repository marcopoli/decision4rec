# AM1. The event-sourced runtime

The modules of Decision4Rec are written as behaviors of the event-sourced runtime ActiveGraph (Nakajima, 2026). The source of truth is an event log that only grows; the working graph is computed from it, and small functions called behaviors react to events and produce new ones.

| Event | What the behaviors do before the next event |
|---|---|
| `interaction.added` | update the counts, the transitions (sequential rules) and the co-occurrences of the items it touches |
| `logs.updated` | the agents propose their lists; the pool keeps 30 candidates |
| `candidates.proposed` | the decision model answers; the Luce fit and the fusion give a ranking |
| `ranking.estimated` | calibration and risk control |
| `slate.emitted` | the recommendation is shown |

A counterfactual forks the log without one interaction and runs the same behaviors again; the difference between the two lists is the effect of that interaction. Because a decision model does not sample, replaying the log gives the same recommendation.

**Status.** Decision4Rec-Full runs on the runtime, with each module as a behavior. On the first 1,000 development test users of each of the four main domains, it gives the same top 10 as the batch pipeline for 3,994 of 3,995 users (AM9). The main tables of the paper use the batch pipeline, which has the same contracts and is faster for offline evaluation; every result is computed from the stored answers of the decision models. The stream replay of the paper runs on the runtime. Code of the runtime version: `decision4rec/agents/full_runtime.py`. Check against the batch pipeline: `scripts/c1_equivalence.py`. Stream replay: `scripts/c2_stream.py`.
