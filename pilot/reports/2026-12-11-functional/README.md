# Functional source-routing results

The functional test finds a replicated directional effect in all three models, including
Qwen 7B. Each of the nine individually selected heads also passes the held-out identity
and shuffled-control checks in both prompt draws and both source orders. This gives us
a behavioral check of source-dependent transfer capacity. Its role in natural robustness
remains unproven.

## Held-out result

The [protocol](../../FUNCTIONAL.md) was committed before the runs. It scans all heads on
16 paired discovery scenarios, then fixes the selected heads before two held-out draws
of 64 paired scenarios each. Each scenario appears in both source orders. None of the
288 queries per model overlaps the original full pilot or another split of this test.
They remain synthetic IOI prompts from a previously studied task family.

The table reports the joint three-head **specificity contrast**:

`[margin(force correct source) - margin(force distractor source)]`
`- [margin(force shuffled correct donor) - margin(force shuffled distractor donor)]`.

Margins are correct-name minus distractor-name logits. These values are neither accuracy
improvements nor recovery percentages.

| Model | Functionally selected heads (layer.head, zero-indexed) | Seed 44 mean [95% interval] | Seed 45 mean [95% interval] |
|---|---|---:|---:|
| GPT-2 | 11.2, 11.1, 10.0 | 15.85 [14.86, 16.88] | 15.73 [14.90, 16.61] |
| Qwen2.5-1.5B | 25.0, 24.10, 27.1 | 15.09 [14.16, 16.02] | 14.75 [13.82, 15.74] |
| Qwen2.5-7B | 25.24, 27.5, 27.16 | 5.84 [5.23, 6.47] | 5.52 [4.97, 6.06] |

The raw identity contrasts are positive in both source orders, not just after averaging
them. All nine individual heads have positive identity and specificity intervals in
both draws, so the group signal is not solely a joint-intervention artifact.

![Held-out functional, raw-score and same-layer control comparisons](functional.png)

Panels have different vertical scales. Error bars resample scenario-pair means, conditional
on selected heads and a fixed donor assignment. They do not include donor-assignment
uncertainty or multiple-comparison adjustment. These are exploratory intervals; there
is no population-level inference across model families.

Functional selection outperforms the raw-score group and same-layer random group on
both held-out draws in all three models. Paired difference intervals are in
[validation.json](validation.json). The raw-score group is not uniformly ineffective:
it has a positive 7B specificity effect of 2.55 and 2.42 logits. Its GPT-2 effect is
negative (-2.13, -2.31), while its Qwen 1.5B intervals include zero (means 0.097, 0.104).
This is evidence against treating the raw score as a sufficient selector for positive
functional transfer in this setting, not a universal rejection of OV analysis.

As reference checks, GPT-2's published name-mover group (9.6, 9.9, 10.0) has positive
identity contrasts of 8.48 and 8.56. The negative-head group (10.7, 11.10) has contrasts
of -8.29 and -8.48. Those directions agree with the roles described in
[Interpretability in the Wild](https://arxiv.org/abs/2211.00593); this different prompt
distribution is not a numerical replication of that paper.

## Capacity is not an intervention benefit

Full-vocabulary accuracy makes this distinction concrete:

| Model | Unmodified accuracy, seeds 44 / 45 | Force correct source | Force distractor source |
|---|---:|---:|---:|
| GPT-2 | 48.4% / 41.4% | 99.2% / 99.2% | 0.0% / 0.0% |
| Qwen2.5-1.5B | 95.3% / 94.5% | 99.2% / 98.4% | 14.1% / 16.4% |
| Qwen2.5-7B | 100.0% / 100.0% | 93.8% / 96.1% | 87.5% / 93.0% |

For 7B, even forcing the correct source reduces accuracy relative to its unmodified
behavior. The contrast establishes a direction of influence when routing is imposed;
it does not show that imposing this routing improves the model. Contextual value vectors
also contain information beyond token identity. First mentions, source-order reversal
and shuffled donors constrain the explanation but do not identify a complete copying
algorithm. Group interventions use cached unmodified source values across layers;
individual-head results are retained to make that limitation assessable.

## Exploratory link to the earlier robustness pilot

After viewing the GPT-2 and Qwen 1.5B functional results, a separate post-hoc analysis
compared the new discovery scores with the original pilot's discovery measurements.
No confirmation outcome was used in this analysis. The pooled Spearman correlations
below are descriptive, with head/layer dependencies and only 32 original discovery prompts.

| Model | Functional score vs patching recovery | Functional score vs corruption-specific ablation effect |
|---|---:|---:|
| GPT-2 | 0.146 | 0.069 |
| Qwen2.5-1.5B | -0.108 | -0.118 |
| Qwen2.5-7B | -0.017 | -0.056 |

These checks do not show a strong positive relationship between signed copying capacity
and recovery or robustness. They do not rule out role-specific, nonlinear or more
precisely measured effects. Qwen recovery estimates came from BF16 forward passes;
small logit changes can be quantized. Every within-layer correlation, all input hashes
and the analysis source hash are retained in the `*-functional-discovery-link.json` files.

The next justified step is a precision-checked test of these heads under noise, separating
changes in attention routing from changes in value content. The functional test can be
used as a control for that study. Neither improved robustness nor an ICML-ready contribution
has been established by the current results. That next experiment has not been run here.

## Verification and reproduction

- All 25 CPU tests passed at experiment commit `590e248`.
- No-op head reinsertion had maximum margin error 0 in all three models.
- Every full discovery scan completed: 144, 336 and 784 heads.
- The 7B run was stopped with SIGTERM and resumed; all 65 recorded pre-interruption
  head files remained byte-for-byte identical after completion.
- The three functional archives were backed up off-cloud. Archive checksums, datasets,
  source snapshots and reference hashes were verified. Post-hoc input hashes were checked
  against both the original and functional archives.

Exact summaries are unchanged copies of the run outputs. [validation.json](validation.json)
records provenance, group comparisons, individual checks, timings and archive hashes.
[discovery_heads.jsonl](discovery_heads.jsonl) records every discovery score. Public
artifacts omit hostnames, IP addresses and process IDs.

Execution took 46.5 seconds for GPT-2, 204.6 seconds for Qwen 1.5B and 452.8 seconds for
Qwen 7B, summing both 7B attempts. Peak PyTorch allocations were 0.62, 3.23 and 15.58 GB.
Installation, downtime between attempts and backup transfer are excluded.

Rebuild the public evidence and figure with NumPy 2.3.5 and Matplotlib 3.10.3 in a
separate reporting environment:

```bash
python scripts/pilot/render_functional.py --archives /path/to/archives \
  --output pilot/reports/2026-12-11-functional
```

The post-hoc analysis uses the locked experiment environment. From the repo root:

```bash
source scripts/pilot/env.sh
"$DR_WORKSPACE/venv/bin/python" -m scripts.pilot.link_functional \
  --workspace "$DR_WORKSPACE" --functional-run qwen7-functional-001 \
  --pilot-run qwen7-pilot-001 --output /path/to/new/qwen7-functional-discovery-link.json
```

Repeat with the corresponding run IDs for GPT-2 and Qwen 1.5B. The output path must
not already exist. See the protocol for fresh-run, checkpoint and export commands.
