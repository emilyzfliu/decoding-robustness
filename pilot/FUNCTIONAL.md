# Functional source-routing test

This protocol tests whether a head can transmit token identity in synthetic IOI contexts
when its attention is forced to a particular source. It does not measure whether that
head naturally attends to the source, is necessary for the task, or provides robustness.
The protocol is committed before the functional runs.

Completed results, controls and limitations are in the
[functional test report](reports/2026-12-11-functional/README.md).

For each head, cache the actual value-projection outputs, including biases, at the first
mention of the correct name and the first mention of the distractor. Replace that head's
final-position pre-output-projection vector with one source value at a time. Other heads
are unchanged and subsequent layers run normally. This is equivalent to one-hot attention
to that source for the selected head; it leaves Q/K computation and other attention rows
alone. Qwen query heads use their correct shared KV group.

Let M be the final correct-name minus distractor-name logit margin. The identity contrast is
`M(force correct source) - M(force distractor source)`. Positive values indicate that the
intervention moves the answer preference in the direction of the selected source identity.

## Data and controls

- New discovery: 16 scenarios, each in both source orders, generated with seed 43.
- Confirmation: 64 paired scenarios with seed 44; replication: 64 more with seed 45.
  Confirmation and replication use the two templates excluded from discovery. These are
  fresh examples from a previously studied task family, not a new task-family holdout.
- Correct and distractor names exchange their first-mention order within each scenario.
  The giving subject and correct answer remain unchanged. Results retain both orders.
- Reject every query token sequence seen in the original pilot or another split of this
  test. Prefix changes alone do not make an example count as fresh.
- Permute donor scenarios within each split using a fixed one-to-one assignment. Donors
  must have names disjoint from the recipient and preserve source order. Force the donor's
  correct/distractor values into the recipient as a generic-disruption control. The
  specificity contrast is the identity contrast minus this shuffled-donor contrast.
- Reinsert the natural head output as a no-op for every discovery head, and for each
  confirmation intervention in the first batch of both held-out draws. Require zero
  margin change up to 1e-5. Unit tests check padding, source indices, value biases, GQA,
  donor separation, and the equal-replacement zero-contrast control.

## Selection and interpretation

Scan every head. Select the top three by the discovery identity contrast, without using
confirmation or the shuffled contrast for selection. Compare with three seeded random
heads from the same layers and with the top three raw 4,096-token copying-score heads.
Test groups jointly and every selected head individually.

For GPT-2 Small, additionally test published positive name movers (9.6, 9.9, 10.0) and
negative heads (10.7, 11.10) as reference controls from
[Interpretability in the Wild](https://arxiv.org/abs/2211.00593). Their behavior in this
different prompt distribution is a check, not an assumption or a numerical replication.

Report identity, shuffled and specificity contrasts, both source orders, original/forced
accuracy, and the two prompt draws separately. Bootstrap source-order-pair means, not
individual orders or heads, with 4,000 paired resamples. The 95% intervals are exploratory,
conditional on the fixed donor assignment and selected heads, and are not adjusted for
multiple comparisons or donor uncertainty. Both held-out draws and both source orders
must support a positive identity contrast before describing a functional signal as
replicated. Check specificity and individual heads, not only a large joint-group effect.

Joint interventions reuse source values from the unmodified prompt. In groups spanning
layers, those cached values can differ from values recomputed after an earlier intervention.
Single-head results therefore matter for interpreting the group result. Synthetic prompts,
limited discovery size, checkpoint precision and model-family differences remain limitations.

## Run and preserve

```bash
bash scripts/pilot/run.sh --functional --reference-run gpt2-pilot-001 \
  --calibration-run gpt2-calibration-001 --run-id gpt2-functional-001
bash scripts/pilot/run.sh --functional --reference-run qwen15-pilot-001 \
  --calibration-run qwen15-calibration-001 --run-id qwen15-functional-001
bash scripts/pilot/run.sh --functional --reference-run qwen7-pilot-001 \
  --calibration-run qwen7-calibration-001 --run-id qwen7-functional-001
```

The launcher uses the existing isolated environment, storage and cooperative GPU lock.
Each head/set is saved atomically. Add `--resume` with the same source and references after
interruption. Export with `scripts/pilot/archive.sh`; retain the original pilot and
calibration reference runs when moving servers. Manifests hash the source, generated
inputs and all reference files, and the run archive includes those source/reference copies.
