# Attention routing and value content under prefix noise

This exploratory protocol is fixed before these runs. It follows the functional
copying experiment, whose strong forced-routing effects did not establish a
positive monotonic relationship with recovery in the original discovery data.

The question is whether restoring clean attention weights, clean value vectors,
or both improves noisy-input performance in the previously selected heads.
Head choices are copied unchanged from each completed functional run: its three
functional heads, same-layer random group, raw-copying group, and published GPT-2
positive/negative controls. Test each functional head individually as well.
There is no new head search in this experiment.

Use the same pinned GPT-2, Qwen2.5-1.5B and Qwen2.5-7B checkpoints. All forward
passes and contractions use FP32, eager attention, evaluation mode and TF32 off.
The earlier Qwen head selection used BF16; do not describe it as a new FP32 search.

Generate two draws of 64 base scenarios, seeds 46 and 47, templates 2 and 3.
Each scenario has two first-mention orders, giving 256 clean prompts per model.
Reject query token sequences seen in the original pilot, functional experiment,
or any other draw here. Apply 30% random-token and shuffle noise to the irrelevant
prefix, preserving query tokens, token count and target positions. Both source
orders receive the same corrupted prefix. Total: 512 noisy prompts per model.

For each selected head at the final query position, capture attention probabilities
A, every source position's projected V (including bias), and the pre-output-
projection head vector z. Respect left padding and Qwen's shared KV groups.
Use the following replacements in an otherwise noisy forward pass:

| Condition | Replacement |
| --- | --- |
| Numerical no-op | A_noisy V_noisy |
| Restore routing | A_clean V_noisy |
| Restore values | A_noisy V_clean |
| Restore both | A_clean V_clean |
| Direct patch control | Captured z_clean |

Cache components from separate unmodified clean/noisy passes. Subsequent layers
recompute, except that a multi-layer group overwrites its later selected heads
with the cached combination too. These groups are simultaneous interventions,
not sequentially recomputed causal mediation. Also measure zero ablation in
clean and noisy inputs as a limited diagnostic of natural contribution.

Require A V to match captured z within 3e-5 + 1e-5 times max absolute z, and require
noisy reconstruction versus baseline and combined restoration versus direct
patching to agree within 2e-4 margin units on every evaluated batch. Report actual
maximum errors. Effects within ten times the largest observed margin-control
error are numerically unresolved for interpretation, even if a bootstrap interval
excludes zero. These tolerances are validation gates, not statistical corrections.

Primary estimates are raw correct-minus-distractor logit-margin changes relative
to noisy baseline for routing, values and both. Report the clean-minus-noisy gap,
full-vocabulary top-1 accuracy, routing-minus-values, and the interaction
both_gain - routing_gain - values_gain. Do not divide by a near-zero noise gap
or describe the interaction as a uniquely identified mechanism. A/V hybrids can
be off-distribution, and downstream computation is nonlinear.

Average source-order pairs before 4,000 bootstrap draws (seed 46). Report each
draw and noise type separately, with paired functional-minus-random and
functional-minus-static group contrasts. Intervals are exploratory, conditional
on fixed corruptions, and unadjusted for multiple comparisons. A reproducible
positive effect requires both independent draws to agree beyond the numerical
floor; this pilot alone does not establish publication-level evidence.

```bash
bash scripts/pilot/run.sh --factorize --functional-run gpt2-functional-001 --run-id gpt2-factorization-001
bash scripts/pilot/run.sh --factorize --functional-run qwen15-functional-001 --run-id qwen15-factorization-001
bash scripts/pilot/run.sh --factorize --functional-run qwen7-functional-001 --run-id qwen7-factorization-001
```

Use `--resume` after interruption. Resume requires unchanged source, protocol,
config, dataset and reference hashes. Run archives contain source, protocol and
reference snapshots; restore the recorded source commit before resuming elsewhere.
