# Wide-Pool Ranker V2 Design

## Goal

Build a second-generation offline selector for text form candidates that works on an expanded candidate pool and materially improves final form selection quality over the current narrow-pool heuristic and narrow-pool ML ranker.

The project does not change the production text form pipeline yet. It remains an offline experiment until it proves that the expanded generator plus a new selector produce meaningfully better final results on the full historical corpus.

## Problem Statement

The latest wide-pool experiment established two separate facts:

1. Candidate coverage is a real bottleneck.
   The expanded internal candidate pool raised oracle exact coverage from `0.5315` to `0.7037` on the full corpus, and improved same-line-count coverage from `0.7025` to `0.9213`.

2. The current selectors do not exploit that coverage.
   On the wide pool, the current heuristic selector and the current ML ranker both degrade badly, which means the main path cannot simply be switched from narrow pool to wide pool.

This means the project has moved from “does a wider generator help?” to “can we build a selector that is actually compatible with a wider candidate distribution?”

## Success Criteria

The experiment is successful only if all of the following are true on the historical corpus:

- Final exact break match improves over the current narrow-pool selector baseline.
- Final exact line count improves over the current narrow-pool selector baseline.
- Regressions in `square`, `background`, and `system` are controlled rather than hidden by global averages.
- The selector remains stable under the wider candidate distribution and does not collapse toward visually absurd layouts.

The project should also produce class-level reporting, failure examples, and enough diagnostics to explain both wins and remaining errors.

## Non-Goals

- No production integration yet.
- No new direct-generative model for complete layout prediction in this phase.
- No contour-segmentation model training.
- No large refactor of the current production `text_form_service`.

## Recommended Approach

Use a wide candidate pool as the source distribution, but replace the current selector with a new offline selector stack that is explicitly trained and constrained for that wider pool.

This selector stack should be treated as a new experiment rather than a small patch over the old ML ranker, because the old model was trained on a fundamentally narrower candidate distribution and is therefore distribution-locked.

## Approaches Considered

### 1. Retrain the existing ML ranker directly on the wide pool

Pros:

- Fastest to try.
- Reuses the current feature schema and training script structure.

Cons:

- High risk of reproducing the same failure mode on a bigger search space.
- Does not explicitly protect fragile classes like `square`, `background`, and `system`.
- Harder to explain if failures persist, because the ranking policy remains implicit.

### 2. Wide-pool ranker v2 with class-gated constraints

Pros:

- Best balance of practicality and control.
- Makes the selector compatible with the wider pool while preserving class-specific logic where needed.
- Easier to debug because hard constraints and learned scoring are separated conceptually.

Cons:

- More work than a naive retrain.
- Requires a new training dataset from the wide candidate distribution.

### 3. Two-stage selector with strong pruning then ML reranking

Pros:

- Potentially the strongest long-term architecture.
- Can reduce selector confusion by removing visually absurd candidates early.

Cons:

- More moving parts.
- Harder to know whether failures come from pruning or ranking.

## Decision

Choose approach 2 for the next experiment:

- keep the expanded generator idea,
- build a new training and evaluation dataset from the wide pool,
- add class-gated constraints before or alongside learned ranking,
- compare against all current baselines on the same corpus.

If approach 2 performs well but still shows noise, approach 3 can be introduced later as a refinement rather than as the first iteration.

## Architecture

The experiment should have four distinct layers.

### 1. Wide Candidate Generator

Reuse the existing offline wide-pool generator concept:

- multiple internal shape candidates per font size,
- neutral and preferred-line-count proportional modes,
- generic DP fallback candidate,
- candidate deduplication by final formatted text.

This layer is responsible only for generating a large but still structured candidate set.

### 2. Candidate Normalization and Diagnostics

Each candidate should expose:

- formatted text,
- font size,
- line count,
- line width profile,
- hyphen pattern,
- class name,
- source mode,
- existing heuristic rank,
- candidate feature vector,
- explicit flags for suspicious geometry and suspicious text structure.

This layer exists so ranking can be studied rather than treated as a black box.

### 3. Wide-Pool Selector V2

The new selector should combine:

- learned score from a model trained on wide-pool candidates,
- class-gated penalties or hard guards for known bad patterns,
- final tie-breaking that still prefers visually stable candidates over marginal score wins.

The selector should be able to work differently by class where necessary.

### 4. Evaluation Harness

The harness should compare:

- current narrow heuristic,
- current narrow ML,
- wide heuristic,
- wide ML v2,
- oracle coverage on the wide pool.

It should emit both overall and class-level metrics, plus failure examples.

## Class-Specific Guardrails

These rules are not meant to encode the final answer by hand. They exist to stop obviously bad regions of the search space from dominating the model.

### `square`

The selector must strongly resist:

- very long first line with a weak tail,
- near-linear “fill line 1, then line 2, then leftover line 3” layouts,
- large width jumps across adjacent rows,
- bottom line that looks like leftover residue.

### `background` and `system`

The selector must strongly resist:

- unnatural line-count inflation,
- weak bbox fill,
- layouts that technically fit but waste large amounts of width or height,
- regressions where the wide pool invents needless multi-line variants.

### `speech` and `thought`

The selector must strongly resist:

- inner single-word rows,
- staircase profiles with abrupt jumps,
- unnecessary internal hyphenation,
- very long first line in an otherwise multi-line oval.

### `screams`

The selector should allow more aggressive shape-filling than normal speech, but still penalize:

- hourglass collapse,
- visually empty upper or lower regions,
- needless flattening into only one or two rows when a stronger punchy shape exists.

## Training Data Design

The training dataset should be generated from the wide candidate pool and must differ from the old narrow-pool dataset.

For each bubble, the dataset should include:

- all deduplicated wide-pool candidates,
- target formatted text from the corpus,
- target font size if available,
- candidate features,
- candidate loss to target,
- candidate class and generation mode.

The training objective should still prioritize break accuracy and line-count correctness, but it must also discourage:

- absurd geometry,
- tiny-font safe but visually wrong selections,
- class-specific anti-patterns known from manual review.

## Evaluation Plan

The main report should include:

- overall exact break match,
- overall exact line count,
- within-one-line rate,
- width-profile error,
- per-class metrics,
- comparison against narrow heuristic and narrow ML baselines,
- oracle gap remaining after ranking,
- examples where wide-pool ranker v2 wins,
- examples where it still fails,
- examples where the correct candidate exists but is still not selected.

## Deliverables

The sub-project should produce:

- an offline wide-pool training script for ranker v2,
- an offline evaluation script,
- a machine-readable report,
- a short human-readable summary report,
- enough artifacts to decide whether production integration is justified.

## Risks

### Risk: model overfits to a noisier search space

Mitigation:

- class-level validation,
- keep guardrails explicit,
- inspect worst regressions rather than only averages.

### Risk: large candidate pools create more false attractors than useful candidates

Mitigation:

- preserve candidate provenance,
- measure oracle coverage separately from final selection,
- inspect whether additional candidates are genuinely useful or only noisy.

### Risk: the selector improves speech but breaks box-like classes

Mitigation:

- class-gated ranking behavior,
- report class deltas separately,
- do not average away class collapses.

## Why This Is The Right Next Step

The wide-pool experiment already proved that the target form exists much more often when the candidate pool is broadened. That means further work on generation alone would be premature. The next rational move is to make selection compatible with that wider pool.

This keeps the project incremental:

- first prove broader generation helps,
- then prove better selection can exploit it,
- only after that consider production integration.
