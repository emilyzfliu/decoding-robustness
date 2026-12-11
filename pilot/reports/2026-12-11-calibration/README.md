# Copying-score calibration results

The calibration did not produce a reliable copying-score predictor of recovery in
this pilot. Larger samples improve resolution, but neither the tested representation
variants nor continuous readouts produce a strong positive association. Do not scale
the current score-based hypothesis into a full study on this evidence.

This is a diagnostic decision about this protocol, not evidence that copying heads
do not exist or that they cannot contribute to robustness.

The subsequently completed [functional source-routing test](../2026-12-11-functional/README.md)
is reported separately. It finds replicated transfer effects; this calibration report
describes the earlier weight-score diagnostics only.

## What was tested

The [protocol](../../CALIBRATION.md) was committed before these runs. All three models
used the same pinned revisions as the original pilot, 4,096 sampled token identities,
and a fixed 256-token representation panel. All 1,264 heads were evaluated. Analysis
read the original discovery measurements only; confirmation outcomes were not used
to select or evaluate a replacement score.

All runs used source commit `73aaef0b5560a9500140406da79bf987b362484c` and completed on
one H100. The subsequent projection cross-check passed with the full 21-test suite
at `6ef1dd3`. The original first-512-token copying scores were reproduced exactly in
all three models. Actual single-token attention validated the value-head mapping,
including grouped-query attention and biases, within the declared precision tolerance.
FP32/FP64 comparisons found zero top-five disagreements in 48 fixed token/head pairs
per model; this was a spot check, not an exhaustive precision proof.

## Measurements

| Model | Heads | Zero scores, 512 tokens | Zero scores, 4,096 tokens | Copying/recovery rho, 4,096 tokens | Half-sample top-five rank stability |
|---|---:|---:|---:|---:|---:|
| GPT-2 | 144 | 65 | 39 | 0.151 | 0.959 |
| Qwen2.5-1.5B | 336 | 175 | 137 | 0.001 | 0.958 |
| Qwen2.5-7B | 784 | 726 | 616 | -0.046 | 0.609 |

Rho is the descriptive Spearman correlation across heads with discovery patching
recovery. Half-sample stability compares scores from two disjoint 2,048-token halves.
It measures score repeatability, not whether the score measures the intended mechanism.
The discovery experiment has only 32 prompts, and head dependencies preclude treating
this table as independent observations across models or a definitive null result.

![Zero-scoring head fractions under sample and representation changes](calibration.png)

The two panels have different sample sizes. The right panel holds its 256 token
identities fixed across all representations. A lower zero fraction alone would not
establish a better causal measure.

On the 256-token panel, normalization leaves 728 of 784 Qwen 7B heads at zero.
Actual single-token layer inputs leave 778 at zero, compared with 751 for raw inputs.
Only six heads have any contextual top-five identity hit, while five have a hit under
the permuted-label control. Reject this single-token variant as a validated replacement
for the raw score on the present evidence. It is not the literature's MLP-only
effective-embedding construction, and its failure does not invalidate that construction.

Continuous raw readouts distinguish all 784 Qwen 7B heads, but their recovery
correlations remain small: 0.061 for rank percentile, 0.036 for standardized diagonal
logits, and 0.029 for diagonal-minus-permuted standardized logits. Removing exact
zero ties therefore did not uncover a strong association in these measurements.

Direct raw-embedding-to-unembedding top-five identity accuracy is 99.88% for GPT-2,
97.75% for Qwen 1.5B and 0% for Qwen 7B. The first two share their input/output weights;
7B does not. This demonstrates different readout geometry, but does not establish
embedding tying as the cause of the copying-score difference. Model size, training,
architecture and representational geometry are not independently controlled here.

## Decision and next discriminating test

Keep the raw score as a historical baseline, and require an independent functional
copying check before using any replacement to support a mechanistic claim. A useful
next control is to take source-token value vectors from real task contexts and force
a selected head to read the correct source versus a matched distractor. Measure the
end-to-end change in answer preference, including downstream processing. Such a test
would measure an intervention's ability to transmit token identity; natural head use
and robustness would still require separate ablations and perturbation tests.

That functional control has **not** been run here. Any selection or protocol change
based on this calibration needs fresh confirmation prompts and repeat seeds. The
raw-score result alone is not a sufficient main-track contribution: representation
concerns already appear in [Copy Suppression, Appendix H](https://aclanthology.org/2024.blackboxnlp-1.22.pdf),
and OV analyses have explicit model and interpretation limits in the
[transformer-circuits framework](https://transformer-circuits.pub/2021/framework/index.html).

## Reproduce and audit

Exact summaries are retained unchanged as `*.summary.json`. [validation.json](validation.json)
records source/model revisions, numerical checks, timings and archive checksums.
[head_scores.jsonl](head_scores.jsonl) contains every head used in the plot. Public
artifacts omit hostnames, IP addresses and process IDs. Full archives were backed up
off-cloud and their source and reference hashes verified.

Recorded run times were 16.8 seconds for GPT-2, 65.4 seconds for Qwen 1.5B and 303.1
seconds for Qwen 7B. Peak PyTorch allocations were 0.89, 6.02 and 22.02 GB, respectively;
the last includes the FP64 audit. Installation and backup time are excluded.

To rebuild the public summaries, evidence and figures from the completed archives,
use Python with `matplotlib==3.10.3` in a separate reporting environment:

```bash
python scripts/pilot/render_calibration.py --archives /path/to/archives \
  --output pilot/reports/2026-12-11-calibration
```

The GPU jobs do not require Matplotlib. Instructions to rerun them are in the
calibration protocol linked above.
