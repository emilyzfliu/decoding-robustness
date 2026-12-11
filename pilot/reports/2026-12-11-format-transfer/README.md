# Wording and evidence-format transfer

Both models selected the same three heads under canonical-only, variant-aware
and balanced rules. Validation retained canonical-only selection by tie-break.
The alternative-versus-canonical comparisons are exactly zero because the sets
are identical. This cycle found no selection advantage and does not establish
the proposed failure of clean-to-changed-format transfer.

This cycle follows the prefix-only autoresearch experiment. It changes task
wording and evidence presentation while retaining the intended answer and final
prediction token. The [frozen protocol](../../autoresearch/format_program.md)
and executable source are at
[`fc8dcf98`](https://github.com/emilyzfliu/decoding-robustness/commit/fc8dcf988aaabc4cbc2f2409b1c0b799cfe426b8).

## Completed causal results

![Contribution of the canonical-selected heads across formats](canonical-cost.png)

Each point is the mean correct-answer log-probability loss after ablating the
canonical-selected three-head group. Positive cost means the intervention harms
the answer's probability. Circles and squares are final draws 82 and 83; blue
and orange distinguish resample and zero ablation. Bars are 95% paired bootstrap
intervals over 64 scenarios. Panels have independent vertical scales. The
canonical-selected group remains positively contributing in each model across
the formats; contribution size can change without a different group being selected.

| Model | Canonical, variant-aware and balanced head sets | Validation choice |
|---|---|---|
| Qwen2.5-1.5B | (27, 1), (27, 4), (24, 10) | Canonical, by tie-break |
| Qwen2.5-7B | (27, 5), (27, 3), (23, 11) | Canonical, by tie-break |

Indices are zero-based (layer, head). The
[variant-aware comparison](paraphrase-transfer.png) and
[balanced comparison](balanced-transfer.png) show exact zero differences for
both methods, both changed formats and both final draws. Zero-width intervals
here are a consequence of applying the identical intervention, not precise
evidence that every component or circuit is invariant. Exact sets, random
controls and all six policy decisions are retained in the JSON summaries and
[trial log](trial_log.tsv).

Baseline full-vocabulary accuracy on 128 prompts per final draw was:

| Model / seed | Canonical | Passive wording | Labeled layout |
|---|---:|---:|---:|
| 1.5B / 82 | 94.53% | 100.00% | 97.66% |
| 1.5B / 83 | 96.88% | 99.22% | 99.22% |
| 7B / 82 | 100.00% | 98.44% | 100.00% |
| 7B / 83 | 100.00% | 100.00% | 100.00% |

The selected groups contribute under both ablation methods despite these modest
behavioral differences. This does not identify the entire computation, prove a
mechanism, or exclude changes in other heads or MLPs. Small conditional strata
remain descriptive; the complete measurements are retained even when aggregate
accuracy is unchanged.
There are 60–64 unchanged-correct pairs and zero or one degraded pair per model,
format and final draw; the latter cannot support reliable subgroup inference.

## Calibration

![Calibration accuracy across task formats and models](calibration.png)

Calibration evaluates 16 paired scenarios, or 32 prompts, per task/size. Every
format must reach 75% full-vocabulary next-token accuracy on both models. IOI
passes. Registry lookup is excluded because no size passes on 1.5B in the
name-first layout. No templates were revised after seeing these results.

| Model / task | Canonical | Discovery variant | Name-first or labeled layout |
|---|---:|---:|---:|
| 1.5B / IOI | 100.00% | 100.00% | 100.00% |
| 1.5B / lookup 4 | 96.88% | 87.50% | 43.75% |
| 1.5B / lookup 16 | 78.12% | 68.75% | 53.12% |
| 1.5B / lookup 32 | 90.62% | 84.38% | 34.38% |
| 7B / IOI | 100.00% | 100.00% | 100.00% |
| 7B / lookup 4 | 100.00% | 100.00% | 87.50% |
| 7B / lookup 16 | 96.88% | 87.50% | 81.25% |
| 7B / lookup 32 | 100.00% | 96.88% | 90.62% |

These are descriptive calibration scores, not an independent replication or a
general scaling result. Equal information does not guarantee equal task
competence. The registry failure establishes a limitation of this particular
format/model combination; it cannot diagnose circuit instability. The label
`paraphrase` means passive voice in IOI and alternate serialization in lookup.
The drop could involve the expected continuation or output convention as well
as retrieval of the association. This next-token evaluation does not distinguish
those explanations.

## What changes

An IOI event such as `Bob gave a book to` becomes `a book was given by Bob to`
in the discovery variant. The layout condition lists `People at the store:
Alice and Bob.` followed by `Event: Bob gave a book to`. Paired prompts reverse
first mention of the two people. The intended recipient follows the standard
two-person IOI convention, rather than unrestricted logical entailment.

Registry lookup starts with records such as `ID 123: Alice`. The discovery
variant uses `ID 123 = Alice; ID 456 = Bob` on one line; the layout condition
uses `Name: Alice | ID: 123` per line. Every association and the final `ID 123:`
query are retained. Each ID is unique; names can repeat. Paired prompts reverse
record order. The irrelevant prefix remains identical across all conditions.

Layout is held out from head ranking and policy selection. It is visible to
calibration for the competence gate. Length, position and wording can change
together; this cycle does not isolate their individual effects.

## Causal evaluation

For the eligible IOI task, each model uses 32 discovery pairs, 32 validation
pairs and two final draws of 64 pairs: 384 canonical prompts before expansion
into formats. The two orders form one inference unit. Final prompts, calibration
and earlier experiments share neither tokenized queries nor semantic scenarios,
defined by recipient, giver, place, object and event verb. Discovery templates
and final templates differ.

Discovery scans all 336 heads in 1.5B and 784 heads in 7B on canonical and passive
prompts. Three rules select three heads using canonical cost, passive cost or
their minimum. A seeded same-layer random group serves as a control. Validation
selects the largest passive resample-ablation cost while retaining at least 80%
of the positive canonical-selected canonical cost. Ties favor canonical selection.
All six declared policy trials and random controls are retained.

Final evaluation uses resample and zero ablation on canonical, passive and layout
conditions. Resample donors come only from discovery, match source order and
have disjoint target names. The donor assignment stays fixed. Prefix caches are
independent for each forward; final draws and conditions are processed separately
to bound memory.

Causal cost is baseline minus ablated correct-answer log probability, in nats.
The direct advantage compares variant-aware with canonical-selected groups on
changed inputs. The format-specific interaction subtracts the same group
difference on canonical inputs. A positive interaction can coexist with a
negative direct advantage. Answer probability, full-vocabulary accuracy and
distractor margin remain separate secondary measures.

Intervals use 4,000 paired bootstrap draws over 64 scenarios per final draw,
averaging the two orders first. They condition on one discovered set and one
donor assignment, and are not corrected for multiple comparisons. Complete
unchanged-correct and degraded pairs are reported descriptively. Three-head
contribution is not full-circuit faithfulness.

## Reproduction

All 39 CPU tests passed. The numerical controls passed on both full runs:
maximum score errors were 6.39e-5 for 1.5B and 3.24e-5 for 7B, below 2e-4.
The interpretation floor is ten times the observed maximum. A controlled stop
and strict resume preserved 78 completed 7B head checkpoints byte for byte.

| Run | Recorded execution | Peak allocated GPU memory |
|---|---:|---:|
| 1.5B calibration | 8.6 s | 6.73 GB |
| 7B calibration | 35.3 s | 31.75 GB |
| 1.5B IOI transfer | 197.7 s | 6.52 GB |
| 7B IOI transfer, including interrupted attempt | 473.2 s | 31.29 GB |

Execution totals about 11.9 minutes on the H100 80 GB, excluding development,
data preparation, backups and idle time between attempts. The transfer figures
are for IOI only; the failed registry task was not run through causal evaluation.
These memory measurements do not establish compatibility on another GPU.

Use the commands in the [protocol](../../autoresearch/format_program.md) and the
project-local environment in the [pilot setup](../../README.md). Models and
dependencies remain pinned. Resume checks source, protocol, references, dataset
and configuration hashes. Restore archived source and references before resuming
on another cloud machine; changes require a new run ID and protocol.

For a transfer run on a fresh workspace, verify and extract that run archive and
**both format-calibration archives**. The calibration archives supply their
completion status as well as scores. Then use the current repository's
[reference restoration helper](../../../scripts/pilot/restore_references.py)
before checking out the recorded experiment commit:

```bash
python scripts/pilot/restore_references.py \
  --workspace "$DR_WORKSPACE" --run-id qwen7-format-transfer-001
git switch --detach fc8dcf988aaabc4cbc2f2409b1c0b799cfe426b8
bash scripts/pilot/bootstrap.sh
bash scripts/pilot/fetch_autoresearch.sh
bash scripts/pilot/run.sh --format-transfer --model qwen7 --phase transfer \
  --run-id qwen7-format-transfer-001 \
  --calibration-runs qwen15-format-calibration-001 qwen7-format-calibration-001 --resume
```

The helper verifies every archived reference hash and restores missing files
without overwriting a conflicting existing reference. Its fresh-workspace,
repeat-invocation and conflict-preservation checks passed against the actual
1.5B archive. Model weights can be downloaded again at their pinned revisions;
virtual environments should be rebuilt on the new host. Run archives remain
outside Git and must be retained before deleting a cloud instance.

The [report builder](../../../scripts/pilot/render_format_transfer.py) checks
archive hashes, source/reference snapshots, scenario separation, preserved
associations, donor isolation and full head coverage. It independently checks
reported direct and interaction means against the raw final records, and copies
summary JSON files byte for byte. Rendering uses Python 3.13, NumPy 2.3.5 and
Matplotlib 3.10.3:

```bash
python scripts/pilot/render_format_transfer.py \
  --archives /path/to/off-cloud/archives \
  --output pilot/reports/2026-12-11-format-transfer
```

All four completed run archives and SHA256 sidecars are backed up off-cloud.
[validation.json](validation.json) records sanitized provenance, verification
results, numerical controls, timing, exact summary hashes and restart evidence.
The run is complete; there is no background experiment loop.

The current evidence does not justify expanding the same three-head IOI
selection experiment as a proposed improvement method. The registry calibration
result merits an independent behavioral replication with explicit output-format
controls before it could motivate another causal study. It is not yet evidence
of a general scaling law or an ICML-ready contribution.
