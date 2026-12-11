# Bounded autoresearch cycle for causal transfer

This adapts the fixed-evaluation / editable-experiment / logged-decision workflow
from [karpathy/autoresearch](https://github.com/karpathy/autoresearch), pinned at
`228791fb499afffb54b46200aca536f79142f117`. The unchanged upstream checkout lives in
`$DR_WORKSPACE/tools/autoresearch-upstream`. Its default nanochat training objective,
dependency installation and indefinite loop do not apply to this pretrained-model
study. Do not execute upstream `prepare.py` or `train.py` as part of this protocol.

## Question

Do head sets selected for their clean-input causal contribution transfer to
answer-preserving prefix perturbations? Does selection using perturbed discovery
examples identify a different set that contributes more on fresh perturbed inputs?
Keep the possibility of unchanged answers with changed computation separate from
behavioral failure. A difference does not by itself prove that an explanation is wrong.

## Fixed evaluator

For this first cycle, freeze `data.py`, `cache.py`, `evaluate.py`, `run.py`, this
protocol, model revisions and dependencies before any real experiment. Model
weights are never trained. Use FP32, eager attention, TF32 off, batch size eight,
and the previously pinned Qwen2.5-1.5B and 7B checkpoints. No global packages,
GPU partitioning or other project directories are changed.

Calibrate IOI and explicit registry lookup with 4, 16 and 32 records. Each lookup
key appears exactly once; the answer is its recorded single-token name. Reverse
the registry in the paired prompt to change evidence position without changing
the answer. IOI pairs reverse first-mention order. Calibration uses seed 50 and
16 pairs per task/size. Use the largest registry with at least 75% clean accuracy
on both models; if none passes, stop and report the failed task calibration.
Do not select difficulty to maximize a causal transfer gap.

The registry prefix concatenates the four existing irrelevant sentences. IOI uses
one prefix sentence. Corrupt 30% of prefix positions with random vocabulary tokens
or shuffle noise, excluding special and name tokens for substitution. Preserve all
task evidence, query tokens and sequence positions. Maximum lookup length is 512;
never truncate. These are controlled prefix perturbations, not broad naturalistic noise.

Generate per task: 16 discovery pairs (seed 60), 16 validation pairs (61), and two
final draws of 32 pairs each (62, 63). Exclude queries from the original, functional,
factorization and calibration runs, and from every other split. Discovery and
validation use clean/token conditions. Shuffle is evaluated only after freezing
the selection. All final prompts are fixed in advance but their outputs are not
used to choose head sets, policies or task difficulty.

Intervene at the final prediction position before each head's output projection.
Discovery scans every head with resample ablation. Each recipient uses one fixed
donor from discovery of the same task and source order, with disjoint answer and
distractor names. Donors are matched by condition and reused across methods/rules;
validation/test donors also come only from discovery. Donor uncertainty is not
included in the bootstrap. This resampling scheme is a diagnostic intervention,
not a guarantee of an on-distribution counterfactual.

Cache the prefix before the final query token. Every ablation recomputes the final
token through all layers with an independent cache container. Check cached versus
full forward scores on every baseline batch, representative single-head resampling
in each layer, and every selected group/method/condition on its first batch. Require
margin and log-probability errors at most 2e-4 and identical top-1 correctness.
Check no-op reinsertion for every scanned head. Report the actual maximum and
treat effects within ten times that maximum as numerically unresolved.

## Editable selection and first-cycle trials

`selector.py` is the experiment surface for future cycles. In this cycle test exactly
three declared rules, each choosing three heads by discovery resample cost:

1. `clean`: greatest mean correct-answer log-probability loss on clean inputs.
2. `token`: greatest mean loss on token-noise inputs.
3. `balanced`: greatest minimum of the two mean losses.

Also evaluate a seeded same-layer random control matched to the clean-selected
group. The rules can select overlapping heads; record overlap and exact identities.
Do not artificially force them to differ.

Evaluate all groups on validation with resample and zero ablation. The policy
selection metric is token-noise resample log-probability loss, larger meaning more
causal contribution under this intervention. Eligibility requires nonnegative clean
cost and at least 80% of the positive clean-only baseline cost. Ties favor the simpler
earlier rule. If none qualifies, retain clean as a failed baseline, not a success.
Write all three scores and keep/discard decisions to `results.tsv`; discard refers
to policy selection, never deletion or concealment of an experimental outcome.

Freeze the validation choice before final evaluation. Evaluate all predeclared
groups on clean, token and previously unseen shuffle conditions, with resample and
zero ablation. Do not change the harness or add candidates after viewing final results.
Further changes require a new protocol/run and fresh final examples.

## Outcomes and decision

Primary causal cost is baseline minus ablated correct-answer log probability.
Report answer-probability change, full-vocabulary accuracy change and distractor
margin separately as secondary measures. Average both source orders within each
scenario before 4,000 bootstrap draws, seed 60. Report each final draw separately;
intervals are exploratory and not multiplicity-corrected.

For each alternative group, report its cost advantage over clean selection under
noise, and the noise-specific advantage after subtracting that same group difference
on clean inputs. The latter separates generic group strength from changed importance.
For unchanged-correct strata, retain complete pairs only if both orders are correct
in clean and noisy baselines. Also describe complete pairs with at least one correct
clean answer becoming incorrect. These conditional strata are descriptive.

A useful candidate phenomenon needs a repeatable advantage beyond the numerical
floor, agreement across both ablation methods, and replication across tasks/models.
Always report nulls, overlap, disagreement and ceiling/floor effects. This first cycle
is a screening study with small discovery/validation samples, not a main-track claim.
An adaptive validation score must never be presented as held-out evidence.

## Execution and stopping

Use the existing GPU lock and isolated cache. Run models sequentially. The first
cycle has three policy trials per model/task and a cumulative 60-minute cap per
run, including restarted attempts. Stop after the declared cycle, on a failed
control, or at the time cap. Release the GPU lock, verify archives off-cloud,
and summarize before proposing another cycle. There is no background agent or
scheduled continuation implicit in these commands.

```bash
bash scripts/pilot/fetch_autoresearch.sh
bash scripts/pilot/run.sh --autoresearch --model qwen15 --phase calibration --run-id qwen15-autoresearch-calibration-001
bash scripts/pilot/run.sh --autoresearch --model qwen7 --phase calibration --run-id qwen7-autoresearch-calibration-001
bash scripts/pilot/run.sh --autoresearch --model qwen15 --phase transfer --run-id qwen15-autoresearch-transfer-001 \
  --calibration-runs qwen15-autoresearch-calibration-001 qwen7-autoresearch-calibration-001
bash scripts/pilot/run.sh --autoresearch --model qwen7 --phase transfer --run-id qwen7-autoresearch-transfer-001 \
  --calibration-runs qwen15-autoresearch-calibration-001 qwen7-autoresearch-calibration-001
```

Resume a stopped run with the identical command plus `--resume`. Source, protocol,
reference, model and dataset hashes must match. Complete head/group checkpoints
are retained. Restore archived source and reference runs on a new cloud machine.
Archive each completed run with `scripts/pilot/archive.sh`; retain raw ledgers and
failures privately and publish sanitized summaries through the existing draft PR.
