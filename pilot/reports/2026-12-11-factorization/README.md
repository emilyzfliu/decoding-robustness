# Attention routing and value restoration under prefix noise

FP32 interventions recover some correct-versus-distractor logit margin on fresh
noisy prompts. The previously selected functional groups show positive combined
restoration effects under token noise in all three models and both prompt draws.
The result does not establish a general copying-based robustness mechanism:
shuffle results differ, group ablation does not show a replicated positive
noise-specific margin contribution, and margin gains do not consistently improve
full-vocabulary accuracy.

![Routing and value restoration, with paired 95% bootstrap intervals](factorization.png)

Each panel has its own vertical scale. The first category is the clean-minus-noisy
margin gap; the other categories are changes relative to noisy baseline. These
are raw logit differences, not fractions of a recoverable total. Intervals resample
64 source-order pairs per draw, with 4,000 bootstrap resamples. They are exploratory
and unadjusted for multiple comparisons.

## Protocol and scope

The [protocol](../../FACTORIZATION.md) and executable source were committed at
`61f70a621d715ae4429a92de98246d5e94c56276` before running these experiments.
Use the same pinned GPT-2, Qwen2.5-1.5B and Qwen2.5-7B checkpoints as the earlier
pilot, with FP32 forward passes, eager attention and TF32 disabled.

Head sets were frozen from the [functional experiment](../2026-12-11-functional/README.md):
three functionally selected heads, a same-layer random group, a raw-copying-score
group, and published GPT-2 controls. The three functional heads were also tested
individually. Earlier Qwen selection used BF16; this experiment measures their
interventions in FP32 without selecting new heads.

Each model uses 256 fresh clean prompts: two draws of 64 base scenarios, each in
two first-mention orders. Seeds are 46 and 47. No query token sequence appears in
the original pilot, functional experiment or another draw here. Each prompt gets
30% random-token and shuffle prefix noise, giving 512 noisy inputs per model.
The query and token positions stay unchanged; paired source orders receive the
same corrupted prefix.

At the final query position, capture actual attention probabilities A, all source
value vectors V including bias, and the pre-output-projection head vector z.
Compare clean A with noisy V, noisy A with clean V, and clean A with clean V.
Check noisy A × noisy V against the unmodified forward pass, and clean A × clean V
against a direct clean-z patch. Left padding and shared Qwen KV heads are respected.
All measurements also include clean/noisy zero ablation.

## Token-noise results

Mean margin differences for the frozen functional groups:

| Model | Prompt seed | Clean–noisy gap | Restore routing | Restore values | Restore both |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-2 | 46 | 0.129 | 0.070 | 0.011 | 0.062 |
| GPT-2 | 47 | 0.265 | 0.088 | 0.027 | 0.091 |
| Qwen 1.5B | 46 | 1.500 | 0.092 | 0.080 | 0.168 |
| Qwen 1.5B | 47 | 1.389 | 0.089 | 0.083 | 0.161 |
| Qwen 7B | 46 | 0.453 | 0.166 | 0.017 | 0.123 |
| Qwen 7B | 47 | 0.440 | 0.108 | 0.053 | 0.118 |

GPT-2 and Qwen 7B have positive routing-only gains in both draws. Qwen 1.5B has
positive value-only gains in both. This does **not** prove a routing-versus-values
scaling transition: the direct paired routing-minus-values contrast excludes zero
in both draws only for GPT-2. Different significance patterns are not themselves
evidence of a difference between components or models.

Combined restoration beats the same-layer random group in both draws for all
three models. It beats the raw-copying group in both draws for both Qwen models;
GPT-2's functional-minus-raw intervals include zero. Individual results vary:
only three of the nine functional heads show positive combined-restoration gains
in both token-noise draws. A successful copying-capacity test therefore does not
guarantee this recovery effect for every selected head.

Under shuffle noise, combined restoration replicates for Qwen 1.5B, but not GPT-2
or Qwen 7B. Value-only restoration has positive intervals in both Qwen models;
the second 7B draw is borderline, with a lower bound of 0.000124 logits against
the prespecified numerical interpretation floor of 0.0000763. Treat it cautiously.
No functional group shows positive routing-only shuffle gains in both draws.

## Accuracy and natural contribution

Token-noise full-vocabulary top-1 accuracy:

| Model | Prompt seed | Clean | Noisy | Restore both |
| --- | ---: | ---: | ---: | ---: |
| GPT-2 | 46 | 39.84% | 45.31% | 44.53% |
| GPT-2 | 47 | 55.47% | 64.06% | 63.28% |
| Qwen 1.5B | 46 | 96.88% | 92.97% | 92.97% |
| Qwen 1.5B | 47 | 94.53% | 91.41% | 93.75% |
| Qwen 7B | 46 | 100% | 100% | 100% |
| Qwen 7B | 47 | 100% | 98.44% | 98.44% |

The 7B model also has 100% clean/noisy shuffle accuracy in both draws. This task
has little room to show an accuracy recovery at that scale. GPT-2 illustrates a
different limitation: noise reduces its average margin but increases accuracy.

Metric disagreement also appears under ablation. On clean Qwen 1.5B prompts,
zeroing the functional group raises the mean correct-versus-distractor margin
from 7.84 to 9.10 in seed 46 and 7.58 to 8.44 in seed 47. Yet accuracy falls from
96.88% to 60.94% and from 94.53% to 47.66%. A margin against one distractor can
improve while the correct answer loses probability relative to the whole vocabulary.

A separately labeled [post-hoc descriptive check](metric_diagnostics.posthoc.json)
confirms that mean correct-answer log probability falls too: −0.367 to −1.495 and
−0.430 to −1.788. This check was added after observing the margin/accuracy disagreement;
it does not replace the primary outcomes or supply a new confirmatory test.

None of the functional groups has a replicated positive noise-specific ablation
effect in margin units. One individual, Qwen 1.5B L25H0 (zero-indexed), does under
token noise. That isolated, unadjusted result warrants inspection rather than a
claim that the functional ranking generally predicts natural robustness.

## Interpretation and next decision

This supports further investigation of intervention transfer across perturbations,
but is not enough for an ICML main-track claim. Before spending compute on more
model sizes, establish a task/noise setting with reliable behavioral degradation,
then test whether head sets selected on clean data predict recovery and necessity
on fresh perturbations. Keep accuracy, correct-answer probability and distractor
margin separate, with primary outcomes fixed before looking at the next results.

The present A/V hybrids can be off-distribution. For multi-layer groups, later heads
are overwritten with cached combinations even after earlier interventions change
their inputs. The interaction includes downstream nonlinear effects; it is not a
unique decomposition of the natural mechanism. Two synthetic templates, four
prefixes and these checkpoints do not establish generalization or a scaling law.

## Validation and portability

All 29 CPU tests passed, including eager attention/value reconstruction with
padding, GQA, identical-input controls, paired inference and fresh-query exclusion.
Every real measurement batch passed the numerical controls.

| Model | Largest margin-control error | Interpretation floor (10× error) | Runtime | Peak PyTorch allocation |
| --- | ---: | ---: | ---: | ---: |
| GPT-2 | 0.0000458 | 0.000458 | 38.0 s | 0.65 GB |
| Qwen 1.5B | 0.0000267 | 0.000267 | 85.3 s | 6.32 GB |
| Qwen 7B | 0.00000763 | 0.0000763 | 298.5 s | 30.81 GB |

The 7B runtime sums the intentionally interrupted and resumed attempts; downtime
between attempts, installation and backup transfer are excluded. Both completed
pre-interruption result files remained byte-for-byte identical. The job released
its GPU reservation after completion.

All three archives are backed up off-cloud with SHA256 sidecars. The report builder
verifies archive, source, protocol, reference and dataset hashes; frozen head sets;
query exclusion; record IDs; and numerical controls recomputed from saved records.
Exact run summaries are copied without modification. [validation.json](validation.json)
records provenance, timings, numerical limits and resume evidence. Public reports
omit hostnames, IP addresses and process IDs.

Rebuild with NumPy 2.3.5 and Matplotlib 3.10.3 in a separate reporting environment:

```bash
python scripts/pilot/render_factorization.py --archives /path/to/archives \
  --output pilot/reports/2026-12-11-factorization
```

The GPU experiment environment remains hash-locked, with NumPy 2.2.6. Figure intervals
come directly from its stored summaries. See the protocol for run and resume commands.
