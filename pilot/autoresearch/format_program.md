# Wording and evidence-format transfer: bounded cycle 2

Test whether three-head sets selected on a canonical task retain measured causal
contribution when the same scenario is expressed differently. Compare canonical,
variant-aware and balanced selection on Qwen2.5-1.5B and 7B. This is a feasibility
screen following the prefix-only cycle, which found no replicated improvement.
Use the existing pinned autoresearch workflow and pretrained checkpoints; do not
train models or execute upstream training scripts.

Freeze this protocol and executable source before calibration or model outputs.
Use FP32, eager attention, TF32 disabled and batches of eight. Preserve the
project-local environment, storage and cooperative GPU lock. Run sequentially.

## Task transformations

Keep the irrelevant prefix identical across every condition. Preserve the answer,
distractor, source-order pairing and final prediction token. Token lengths and
positions may change. Never truncate; reject prompts longer than 640 tokens.

IOI canonical prompts use the existing active-voice templates. The discovery
variant (`paraphrase`) replaces the final event with passive voice, retaining
the giver, object and final `to`. For example, `Bob gave a book to` becomes
`a book was given by Bob to`. The held-out layout represents the people and
event on separate labeled lines: `People at the store: Alice and Bob.` followed
by `Event: Bob gave a book to`. The intended recipient is Alice under the standard
two-person IOI convention; this is not a logically forced entailment in unrestricted
natural language. Paired prompts reverse first mention of the two people.

Registry lookup retains every unique ID/name association and the exact final
`ID 123:` query. Canonical evidence uses one `ID 123: Alice` record per line.
The discovery variant uses `ID 123 = Alice; ID 456 = Bob` on one line. The held-out
layout uses `Name: Alice | ID: 123` per line. Paired prompts reverse record order.
Names can repeat, but each ID appears exactly once. Registry size is calibrated.
The `paraphrase` label refers to passive voice for IOI and alternate serialization
for lookup; it does not imply these are the same linguistic transformation.

## Calibration and fresh data

Calibration uses seed 70 and 16 pairs for IOI and each registry size (4, 16, 32).
An eligible task must achieve at least 75% full-vocabulary next-token accuracy
in all three formats on both models. For registry lookup choose the largest
eligible size. Exclude IOI if it fails; omit lookup if no size qualifies. Report
all calibration outcomes. If neither task qualifies, stop and report failure.
Do not revise templates after viewing calibration outputs within this cycle.

The layout variant is visible to calibration only for this competence gate.
It is held out from head ranking and policy selection, not from all model evaluation.

Per eligible task use 32 discovery pairs (seed 80), 32 validation pairs (81),
and two final draws of 64 pairs (82, 83). IOI discovery uses templates 0/1;
validation and final draws use templates 2/3. Exclude tokenized queries from
previous pilot, functional, factorization, prefix-autoresearch and calibration
runs. Also exclude semantic scenarios across prior data and new splits: IOI
recipient/giver/place/object/verb tuples, or registry associations and target ID.
The two orders of each scenario form one inference unit. This exclusion is
deterministic and happens before inference. All final prompts are fixed in advance.

## Discovery, selection and interventions

Use the existing cached final-token intervention implementation. Discover every
attention head separately on canonical and discovery-variant prompts using
resample ablation. For each recipient, use one fixed discovery-only donor with
the same task/source order and disjoint target names, matched to its condition.
Donors remain fixed across policies and methods. No donor variation is bootstrapped.

Select three heads using exactly these rules:

1. `clean`: greatest canonical correct-answer log-probability ablation cost.
2. `paraphrase`: greatest discovery-variant cost.
3. `balanced`: greatest minimum of canonical and discovery-variant costs.

Include one seeded same-layer random group matched to clean selection. Allow
overlap and report the exact sets. Validation evaluates resample and zero ablation
but selects on variant resample cost, subject to retaining nonnegative clean cost
and at least 80% of the positive clean-selected clean cost. Ties prefer clean,
then paraphrase, then balanced. Retain all scores in the trial ledger. A failed
gate cannot become a success by retaining the baseline.

Freeze the policy decision before final evaluation. Evaluate every declared group
on all three formats, both final draws and both ablation methods. Cache one
final draw/condition at a time to bound memory. Preserve atomic checkpoints and
merge them into a complete per-group record only after all parts finish.

Require dense-versus-cached score errors at most 2e-4 and identical top-1
correctness on every baseline batch, representative heads in each layer and
each selected group/method/condition's first batch. Check no-op reinsertion on
every scanned head. Report the observed maximum; ten times that error is the
numerical interpretation floor. Stop on a failed control.

## Outcomes and stopping decision

Primary causal cost is baseline minus ablated correct-answer log probability.
Report variant-aware minus canonical-selected cost on variant inputs, and
separately subtract the corresponding clean-input group difference to obtain
the format-specific interaction. A positive interaction with negative direct
advantage is a smaller deficit, not improved selection. Keep answer probability,
full-vocabulary accuracy and distractor margins as separate secondary measures.

Average the two source orders before 4,000 paired bootstrap draws (analysis seed
60, inherited from the fixed evaluator). Report final draws separately. Intervals
are exploratory and unadjusted for multiple comparisons. Describe complete pairs
that remain correct across formats and pairs with clean-correct to variant-incorrect
changes; small conditional strata cannot establish an effect.

A promising candidate requires positive direct advantage and format-specific
interaction beyond the numerical floor in both final draws and under both ablation
methods. Report whether it extends to the layout variant and other task/model.
Do not treat an isolated qualifying cell as cross-task or cross-model replication.
Do not tune candidates, templates or sample counts after final outputs. Changes
require a new protocol and new final data.

This measures three-head contribution, not full-circuit faithfulness. Wording,
length and position change together. One family, one discovery draw and one donor
assignment do not establish a general scaling trend or a mechanism for any shift.

Each run has a cumulative 60-minute cap including resumed attempts. Stop after
this declared cycle, archive all results, verify off-cloud copies, release the
GPU and report. No indefinite agent loop or scheduled continuation is created.

```bash
bash scripts/pilot/run.sh --format-transfer --model qwen15 --phase calibration --run-id qwen15-format-calibration-001
bash scripts/pilot/run.sh --format-transfer --model qwen7 --phase calibration --run-id qwen7-format-calibration-001
bash scripts/pilot/run.sh --format-transfer --model qwen15 --phase transfer --run-id qwen15-format-transfer-001 \
  --calibration-runs qwen15-format-calibration-001 qwen7-format-calibration-001
bash scripts/pilot/run.sh --format-transfer --model qwen7 --phase transfer --run-id qwen7-format-transfer-001 \
  --calibration-runs qwen15-format-calibration-001 qwen7-format-calibration-001
```

Use the identical command with `--resume` after interruption. Resume requires
matching protocol, source, references, model, configuration and dataset hashes.
Archive with `scripts/pilot/archive.sh`. Restore the archived source and reference
files before resuming on another machine. Calibration and transfer must use the
same executable source. Publish sanitized summaries and figures in the draft PR.
