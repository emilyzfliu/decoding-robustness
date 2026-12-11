# Copying-head pilot

This is an exploratory test of whether heads with high copying scores and clean-activation
patching recovery also contribute disproportionately to performance under input noise.
It is not evidence of a new mechanism or a reproduction of the workshop's numerical results.

The [initial validation](reports/2026-12-11/README.md) and
[copying-score calibration](reports/2026-12-11-calibration/README.md) record completed
experiments and their limits. Read the calibration before scaling up the copying-score
hypothesis; larger vocabulary samples did not reveal a strong recovery association.
The subsequent [functional source-routing test](reports/2026-12-11-functional/README.md)
finds replicated transfer effects on fresh prompts. Its relationship to natural robustness
remains unproven; see the report before treating a successful forced intervention as a benefit.
The [FP32 routing/value experiment](reports/2026-12-11-factorization/README.md) tests
clean attention and value restoration separately on fresh noisy prompts. It also
shows why logit-margin changes need to be checked against full-vocabulary accuracy.

The [bounded autoresearch protocol](autoresearch/program.md) adapts Karpathy's
fixed-evaluator workflow to clean-to-noisy causal transfer. It downloads a pinned,
unchanged upstream checkout and uses this repository's locked experiment environment.
It calibrates registry lookup difficulty, compares three declared selection rules,
and reserves fresh final prompts and shuffle noise for evaluation after selection.
The [first completed cycle](reports/2026-12-11-autoresearch/README.md) retained
clean-only selection in all four model/task cases, including ties; neither
noise-aware alternative showed a replicated improvement on the final tests.

The [wording and evidence-format protocol](autoresearch/format_program.md) tests
passive wording and alternate evidence layouts on fresh semantic scenarios. Its
calibration gate requires competence in every format on both models before a
task enters causal evaluation. Final evaluation is chunked by draw and condition.
The [completed format cycle](reports/2026-12-11-format-transfer/README.md) found
identical head sets under all three selection rules on IOI in both models.
Registry lookup failed the competence gate on 1.5B and was excluded from causal
evaluation; the report retains its calibration results and migration instructions.

## Source and scope

The original implementation is in
[`analysis/attentions.py` at `5d076982`](https://github.com/emilyzfliu/decoding-robustness/blob/5d0769823c973ac53c4b28117a74706c7764362f/analysis/attentions.py)
on `attention-analyses`. That revision retains the copying and patching functions, but the
patching experiment loop is commented out. Its copying diagnostic is the fraction of
sampled token identities ranked in the top five by `E V_h O_h U`, without normalization
or bias. This pilot retains that definition and records the sampled token IDs.

The pilot changes the task, metrics and intervention scope deliberately:

- Synthetic indirect-object identification (IOI), with a protected query and an irrelevant prefix.
- Token substitution and shuffling affect only the prefix, without changing the answer,
  query tokens or sequence length. Random replacement excludes special and answer tokens.
- Interventions affect head outputs at the final prediction position, before the attention
  output projection. They do not zero slices of the already projected residual stream.
- Qwen's grouped-query attention uses the shared value projection for its query-head group;
  each query head has a separate output-projection slice.
- The primary outcome is the correct-name minus distractor-name logit margin. Full-vocabulary
  accuracy and correct-answer log probability are also retained. No unstable recovery ratio
  or NLL on changed target text is used.
- Discovery uses token noise and two templates. Confirmation uses distinct prompts and two
  different templates, with token noise and held-out shuffle noise.

For a head set H, the corruption-specific intervention effect is:

```
I(H) = (margin_noisy - margin_noisy_ablated)
       - (margin_clean - margin_clean_ablated)
```

Positive I means removal hurts the noisy condition more. It is an operational interaction
measure, not proof of necessity or a complete robustness mechanism. Clean-task floor effects,
redundancy and intervention distribution shift remain possible explanations.

The discovery split screens individual heads. Confirmation evaluates top copying heads,
within-layer controls approximately matched on OV norm and clean ablation cost, top recovery
heads, and top clean-importance heads. Both individual heads and the selected groups are
tested. Mean-ablation donors come only from clean discovery prompts. Bootstrap intervals
resample paired prompts within each perturbation condition; they do not treat heads as
independent observations. Matching quality is saved explicitly.

## Fresh cloud instance

Use Linux x86_64, Python 3.10 and an NVIDIA driver compatible with CUDA 12.6. The supplied
environment pins PyTorch 2.7.1 and Transformers 4.51.3 plus every transitive dependency and
artifact hashes. It was resolved with uv 0.8.22. No system Python packages are changed.

```bash
export DR_WORKSPACE="$HOME/projects/decoding-robustness"
mkdir -p "$DR_WORKSPACE"
git clone https://github.com/emilyzfliu/decoding-robustness.git "$DR_WORKSPACE/repo"
cd "$DR_WORKSPACE/repo"
git checkout codex/reproducible-copying-pilot
bash scripts/pilot/bootstrap.sh
source scripts/pilot/env.sh
"$DR_WORKSPACE/venv/bin/python" -m pytest tests/pilot -q
bash scripts/pilot/run.sh --config pilot/configs/gpt2-smoke.json --run-id gpt2-smoke-001
```

After review/merge, use the commit recorded in the run manifest rather than a moving branch.
The model configs contain immutable Hugging Face revisions; remote model code is disabled.
The smoke config tests the pipeline on a small subset of heads and is not a scientific result.

Run the first substantive pilot after the smoke run passes:

```bash
bash scripts/pilot/run.sh --config pilot/configs/gpt2-pilot.json --run-id gpt2-pilot-001
bash scripts/pilot/run.sh --config pilot/configs/qwen15-pilot.json --run-id qwen15-pilot-001
bash scripts/pilot/run.sh --config pilot/configs/qwen7-smoke.json --run-id qwen7-smoke-001
```

`qwen7-pilot.json` is supplied for the full screen after checking runtime and task performance.
For repeat seeds, copy a config, change `seed`, and use a new run ID. Do not tune the protocol
on confirmation examples and reuse those examples as a fresh held-out evaluation.

## Storage isolation and taking turns

Everything created by the pilot lives under `DR_WORKSPACE`:

```text
repo/             code checkout
tools/            pinned uv executable in its own environment
venv/             pinned experiment dependencies
cache/            Hugging Face, PyTorch, pip and uv caches
tmp/              temporary files
logs/             console logs
runs/<run-id>/    manifests, exact input IDs, head scores, interventions and summaries
```

This is directory and environment isolation, not a filesystem partition or disk quota.
The launcher refuses a run with less than 40 GB free disk space. Downloads and disk I/O
still share the host's physical disk. No files or environments belonging to other projects
are modified, and no GPU partitioning, resets or global configuration changes are needed.

The launcher selects one full GPU (`DR_GPU=0` by default), checks for existing compute
processes, and acquires `/tmp/shared-gpu-locks-$UID/<GPU-UUID>.lock`. It fails with exit 75
instead of killing a job or silently sharing an occupied GPU. This is a **cooperative**
reservation: the other project must use the same lock to prevent a later launch from racing
with this project. For the other project, in its own environment:

```bash
gpu_uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
mkdir -p "/tmp/shared-gpu-locks-$UID"
flock -n "/tmp/shared-gpu-locks-$UID/$gpu_uuid.lock" python your_other_project.py
```

The lock is released when the job exits. No scheduler or daemon is installed. CPU math
libraries default to four threads; change `DR_CPU_THREADS` per invocation if appropriate.
Enabling MIG is intentionally outside this setup: the projects use the full GPU in turns.

## Stop, resume and move servers

Run in a named tmux session to survive an SSH disconnect:

```bash
tmux new -s decoding-pilot
cd "$DR_WORKSPACE/repo"
bash scripts/pilot/run.sh --config pilot/configs/qwen15-pilot.json --run-id qwen15-pilot-001 \
  2>&1 | tee "$DR_WORKSPACE/logs/qwen15-pilot-001.log"
```

Ctrl-C, or SIGTERM to the PID in `runs/<run-id>/RUNNING`, stops gracefully. Each completed
head or group is written atomically; an interrupted unit is recomputed. Restart with the
same config and run ID plus `--resume`. Changing configuration, model revision, generated
inputs, source code or the lockfile fails closed. Use a new run ID for changed experiments.

```bash
bash scripts/pilot/run.sh --config pilot/configs/qwen15-pilot.json \
  --run-id qwen15-pilot-001 --resume
bash scripts/pilot/archive.sh qwen15-pilot-001 /path/to/new/qwen15-pilot-001.tar.gz
```

Copy that archive and its SHA256 file off the cloud instance **before deleting the instance**.
GitHub contains code and configs, not your uncommitted run outputs or model weights. On a new
server, bootstrap the same source, verify the archive checksum, extract it under the new
`DR_WORKSPACE`, and resume. Re-download weights by their pinned revision; do not copy the
virtual environment across systems. Floating-point results can differ slightly between GPU
architectures even with deterministic algorithms. Each execution attempt records its own
hardware, package versions and timing.

The archive command holds the run lock while exporting. Its checksum file uses a relative
filename so it can be checked after copying both files to another machine:

```bash
cd /path/to/copied/archives
sha256sum -c qwen15-pilot-001.tar.gz.sha256
tar -xzf qwen15-pilot-001.tar.gz -C "$DR_WORKSPACE"
```

Extract into a fresh workspace, or check that the target run directory does not already exist.

For a run made from committed source, select its recorded commit before rebuilding the
environment. This also avoids a newer launcher script causing a strict resume mismatch:

```bash
run_id=qwen15-pilot-001
run_commit=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["git_commit"])' \
  "$DR_WORKSPACE/runs/$run_id/manifest.json")
git -C "$DR_WORKSPACE/repo" fetch origin codex/reproducible-copying-pilot
git -C "$DR_WORKSPACE/repo" checkout --detach "$run_commit"
cd "$DR_WORKSPACE/repo"
bash scripts/pilot/bootstrap.sh
bash scripts/pilot/run.sh --config "$DR_WORKSPACE/runs/$run_id/config.json" \
  --run-id "$run_id" --resume
```

Runs also contain a `source/` snapshot of the hashed executable files. Keep that snapshot
when exporting a run created with uncommitted edits; the Git commit alone will not contain
those edits. The runs in the [validation report](reports/2026-12-11/README.md) used
committed source.

Useful artifacts are `manifest.json`, `dataset.json`, `copying_scores.json`, `selection.json`,
`sanity.json`, `discovery/*.json`, `confirmation/*.json`, `summary.json` and `status.json`.
The summary is exploratory: small/no corruption gaps, poor task accuracy, poor covariate
balance, or disagreement between zero and mean ablation prevent a strong interpretation.

## Dependency lock maintenance

Do not regenerate the lock when merely moving servers. To intentionally update it:

```bash
source scripts/pilot/env.sh
"$DR_WORKSPACE/tools/bin/uv" pip compile --python-version 3.10 \
  --python-platform x86_64-manylinux_2_28 --generate-hashes \
  pilot/requirements.in -o pilot/requirements.lock
```

Review and commit the change, rerun CPU tests and GPU smoke tests, and use new run IDs.
