# First bounded autoresearch cycle

The cycle completed on Qwen2.5-1.5B and 7B, using indirect-object identification
(IOI) and registry lookup. Validation retained clean-only head selection in all
four model/task cases, including ties. Neither noise-only nor balanced selection
showed a replicated improvement over clean-only selection on the final tests.
These results do not establish the proposed failure of clean-to-noisy transfer.

We downloaded an unchanged [Karpathy autoresearch](https://github.com/karpathy/autoresearch)
checkout at `228791fb499afffb54b46200aca536f79142f117` and adapted its fixed
evaluator, editable experiment and logged decision workflow. The experiment uses
pretrained models and this repository's locked environment. Upstream training
code was not executed. This was one completed, bounded cycle; no background
experiment loop remains running.

## Results

![Noise-only selection compared with clean-only selection](token-transfer.png)

Causal cost is the reduction in correct-answer log probability caused by ablating
the selected three-head group. The figure shows noise-selected cost minus
clean-selected cost on noisy inputs, in nats. Positive values would indicate
greater measured contribution from the noise-selected group under that intervention;
they would not indicate improved model accuracy. Circles and squares are separate
final prompt draws (seeds 62 and 63); colors distinguish resample and zero ablation.
Each interval is a 95% paired bootstrap interval over 32 scenarios, with the two
source orders averaged first. Intervals are not corrected for multiple comparisons.
Panels have independent vertical scales. Exact zeros arise from identical head
sets, rather than evidence that every head or circuit is stable.

| Model / task | Noise-only overlap with clean | Balanced overlap with clean | Validation decision |
|---|---:|---:|---|
| 1.5B / IOI | 2 of 3 | 2 of 3 | Clean; both alternatives weaker and fail the clean-cost gate |
| 1.5B / lookup | 3 of 3 | 3 of 3 | Clean by tie-break; identical sets |
| 7B / IOI | 3 of 3 | 3 of 3 | Clean by tie-break; identical sets |
| 7B / lookup | 2 of 3 | 3 of 3 | Clean ties balanced; noise-only weaker and fails the gate |

On 1.5B IOI, noise-only selection has lower measured contribution on noisy inputs
under both ablation methods, both noise types and both final draws. For token
noise with resample ablation, its advantage is **-0.600 nats**
(95% CI [-0.725, -0.476]) and **-0.634** ([-0.852, -0.378]).

There is nevertheless a positive *change* in that group's advantage relative to
clean inputs: +0.282 ([+0.181, +0.388]) and +0.195 ([+0.117, +0.280]). This is a
smaller deficit under noise, not an outright advantage. The
[interaction figure](token-transfer-interaction.png) reports this secondary
difference-of-differences explicitly. A regression test checks that the analysis
keeps these quantities separate.

On 7B lookup, noise-only selection is weaker under resample ablation, although
one token-noise interval crosses zero. Zero-ablation comparisons are inconclusive.
The [balanced-selection figure](balanced-transfer.png) shows negative differences
on 1.5B IOI and identical sets in the other three cases. Complete measurements,
including same-layer random controls, answer probability, accuracy and distractor
margin, are in the summary JSON files. All 12 declared policy decisions remain
in [trial_log.tsv](trial_log.tsv); "discard" means the rule was not selected,
not that its measurements were deleted.

Baseline full-vocabulary accuracy is mostly stable across conditions:

| Model / task / seed | Clean | Token noise | Shuffle noise |
|---|---:|---:|---:|
| 1.5B / IOI / 62 | 93.75% | 93.75% | 93.75% |
| 1.5B / IOI / 63 | 98.44% | 100.00% | 98.44% |
| 1.5B / lookup / 62 | 89.06% | 89.06% | 89.06% |
| 1.5B / lookup / 63 | 89.06% | 89.06% | 89.06% |
| 7B / IOI / 62 | 100.00% | 100.00% | 100.00% |
| 7B / IOI / 63 | 100.00% | 100.00% | 100.00% |
| 7B / lookup / 62 | 98.44% | 98.44% | 98.44% |
| 7B / lookup / 63 | 98.44% | 96.88% | 96.88% |

Each row has 64 prompts. Equal aggregate accuracy can conceal changes in which
prompts are correct. The summaries also report complete pairs that remain correct
and pairs containing a clean-correct answer that becomes incorrect. The latter
contain only zero to two pairs per condition and support no reliable subgroup claim.

## Protocol and scope

The [protocol](../../autoresearch/program.md) and executable source were frozen at
[`de843781`](https://github.com/emilyzfliu/decoding-robustness/commit/de8437815eca4b67eb56346a568b86ed301c601d)
before these runs. Calibration chose the largest declared registry size, 32 records,
using a 75% clean-accuracy gate on both models. It did not optimize a transfer gap.

Per task, selection uses 16 discovery pairs and 16 validation pairs, followed by
two fresh final draws of 32 pairs. There are 384 clean prompts per model before
expansion into conditions. Queries are disjoint from previous experiments,
calibration and other splits. Discovery scans all 336 heads in 1.5B and all 784
heads in 7B, separately for each task: 2,240 model/task/head combinations in total.
The three rules select the largest clean cost, token-noise cost, or minimum of
both. Each selects three heads. Validation maximizes token-noise resample cost
subject to retaining at least 80% of the positive clean-only cost; ties favor clean.

Noise changes 30% of an irrelevant prefix while protecting all evidence and query
tokens. Shuffle noise is unseen during selection. Resample donors come only from
discovery, match task and source order, and have disjoint target names. Final
evaluation includes both resample and zero ablation. All declared groups are
evaluated; no candidates were added after viewing final results.

The bootstrap conditions on one donor assignment and one discovered head set;
it does not capture donor or discovery-sample uncertainty. Small discovery samples,
three-head groups, shared heads, one model family, behavioral ceilings and mild
prefix-only noise limit generalization. These interventions measure group
contribution, not full-circuit faithfulness. A null comparison here does not show
robustness to broader changes in task wording, evidence or formatting.

Related work already establishes methodological sensitivity:
[Zhang and Nanda, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/06a52a54c8ee03cd86771136bc91eb1f-Abstract-Conference.html)
study metric and corruption choices;
[Miller et al., COLM 2024](https://openreview.net/pdf?id=zSf8PJyQb2)
study dependence on ablation methodology.
[Certified Circuits, ICML 2026](https://proceedings.mlr.press/v306/anani26a.html)
addresses stability under changes to the circuit-discovery dataset. Our changed
evaluation inputs are a different scope, but that distinction alone is not a
novel contribution. This is a targeted comparison, not an exhaustive literature review.

## Reproduction and verification

Use the commands in the [protocol](../../autoresearch/program.md) with the isolated
environment in the [pilot setup](../../README.md). Model revisions, 47 dependency
hashes, source, protocol, reference runs and upstream snapshots are recorded in
the archives. Public summaries omit host identifiers and model weights.

| Run | Recorded execution time | Peak allocated GPU memory |
|---|---:|---:|
| 1.5B calibration | 8.9 s | 6.59 GB |
| 7B calibration | 34.4 s | 31.47 GB |
| 1.5B transfer | 248.5 s | 13.66 GB |
| 7B transfer, including interrupted attempt | 711.9 s | 45.67 GB |

These are H100 80 GB measurements in FP32 with TF32 disabled. Total recorded
execution is about 16.7 minutes, excluding development, setup, backups and idle
time between attempts. The current 7B configuration exceeds 40 GB; it has not
been validated on an A100 40 GB.

All 35 CPU tests pass. Cached-prefix evaluation is checked against dense forwards
on baseline batches, representative heads in every layer and selected groups.
Maximum score discrepancies were 9.06e-5 for 1.5B and 4.48e-5 for 7B, below the
2e-4 tolerance; interpretation floors are ten times those observed maxima.
A deliberate SIGTERM and strict resume of the 7B run preserved all 33 completed
head checkpoints byte for byte. All four new run archives and checksum sidecars
were copied off-cloud and verified. The GPU lock was released after completion.

[validation.json](validation.json) records sanitized provenance, overlap,
archive and summary hashes, control errors, timings and resume evidence.
The [report builder](../../../scripts/pilot/render_autoresearch.py) verifies
archives, references, source hashes, query separation, donor isolation and
checkpoint coverage before writing the figures and copying exact summaries:

```bash
python scripts/pilot/render_autoresearch.py \
  --archives /path/to/off-cloud/archives \
  --output pilot/reports/2026-12-11-autoresearch
```

Rendering used Python 3.13, NumPy 2.3.5 and Matplotlib 3.10.3; it uses the recorded
statistics without recomputing experiment outcomes. PNG and SVG files are included.

The next research decision is to test a sharper, answer-preserving perturbation
of task wording or evidence presentation with a new protocol and fresh final
examples. Scaling this prefix-only setup to more models is not yet justified as
a route to the proposed transfer-failure result.
