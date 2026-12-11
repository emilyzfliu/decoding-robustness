# Pilot validation, 11 December 2026

The pipeline completed full head scans and held-out evaluations on GPT-2, Qwen2.5-1.5B
and Qwen2.5-7B using one H100. These runs establish that the experiment is runnable and
resumable. They do not establish that copying heads provide a general robustness mechanism.

The original copying/patching functions were found in `analysis/attentions.py` on the
`attention-analyses` branch at `5d076982`. This pilot uses a new IOI protocol; it does not
reproduce the workshop's numerical results.

## Checks and provenance

- All 16 CPU tests passed on commit `7589b3c`. They cover GPT-2/Qwen interventions, GQA,
  the copying formula, split isolation, paired effects, strict resume, GPU reservation and exports.
- Clean self-patching and final-residual replacement produced zero maximum margin error
  in every run listed in `validation.json`.
- A SIGTERM interrupted the full 7B scan after 83 recorded head results. The resumed run
  completed all 784 heads, and those 83 files remained byte-for-byte identical.
- The four exported runs were copied off the cloud instance. Archive checksums, saved
  dataset hashes and all 11 saved executable-source hashes per run were verified locally.
- GPT-2, Qwen 1.5B and the 7B smoke run used `2d167c9`; the full 7B run used `7589b3c`.
  The latter changes export locking/checksums, tests and documentation, not experimental Python code.

Exact commits, model revisions, configs, timings, source hashes and archive checksums are
in [validation.json](validation.json). Each `*.summary.json` file is an unchanged copy
of the corresponding run's summary. Hostnames, IP addresses and process IDs are omitted.
Full archives retain inputs, per-head measurements and source snapshots; model weights
are downloaded separately using the pinned revision.

## Preliminary measurements

Each full pilot uses seed 42, 32 discovery prompts, 96 held-out confirmation prompts per
noise condition, 512 sampled vocabulary tokens for copying scores, and groups of three
selected heads. Noise affects 30% of positions in an irrelevant prefix. Accuracy below
means the correct name is the highest-logit token over the full vocabulary.

| Model | Heads scanned | Clean accuracy | Token-noise accuracy | Shuffle accuracy |
|---|---:|---:|---:|---:|
| GPT-2 | 144 | 53.1% | 47.9% | 53.1% |
| Qwen2.5-1.5B | 336 | 97.9% | 97.9% | 97.9% |
| Qwen2.5-7B | 784 | 100.0% | 100.0% | 99.0% |

For token substitution, the copying-group minus matched-control corruption-specific
effect under zero ablation was -0.037 for GPT-2 (95% paired bootstrap interval
[-0.091, 0.017]), 0.006 for Qwen 1.5B ([-0.090, 0.099]), and -0.001 for Qwen 7B
([-0.114, 0.106]). All three intervals include zero. These intervals condition on the
selected heads and this seed; they are not population-level uncertainty across models.

| Model | Discovery copying/recovery Spearman rho | Zero copying scores | Distinct copying scores | Maximum copying score |
|---|---:|---:|---:|---:|
| GPT-2 | 0.090 | 65 / 144 | 51 | 0.7754 |
| Qwen2.5-1.5B | 0.017 | 175 / 336 | 100 | 0.9727 |
| Qwen2.5-7B | 0.013 | 726 / 784 | 5 | 0.0098 |

The 7B score has very little resolution with this sample. Its near-zero correlation
cannot be read as strong evidence that copying and recovery are unrelated. The pinned
Qwen [1.5B config](https://huggingface.co/Qwen/Qwen2.5-1.5B/raw/8faed761d45a263340a0528343f099c05c9a4323/config.json)
sets `tie_word_embeddings=true`, while the pinned
[7B config](https://huggingface.co/Qwen/Qwen2.5-7B/raw/d149729398750b98c0af14eb82c78cfe92750796/config.json)
sets it to `false`. Their query/KV head counts also differ (12/2 versus 28/4).
These configuration fields were checked in the downloaded snapshots. Embedding tying
is a plausible confound for the raw `E V O U` diagnostic, not a demonstrated explanation
of the score difference. This comparison does not isolate model size.

## Runtime and next decision

Recorded execution time was 38.1 seconds for GPT-2, 178.6 seconds for Qwen 1.5B, and
376.1 seconds for Qwen 7B summed across its interrupted and resumed attempts. These
times include model loading within each attempt, but exclude environment installation,
tokenizer setup, downtime between attempts and backup transfer. They are observations
from these small configs on this H100, not A100 estimates or full-study budgets.

Peak PyTorch allocation was 0.60 GB for GPT-2 and 4.10 GB for Qwen 1.5B. The 7B smoke
run reached 17.54 GB. The full 7B run records 15.39 GB for its resumed attempt, which
skipped cached copying scores; the interrupted attempt did not save a peak allocation,
so 15.39 GB must not be reported as the complete run's peak. CUDA process memory also
includes allocations outside PyTorch's counter.

Before enlarging the sweep, calibrate copying-score resolution and embedding geometry
on discovery data, and check more perturbation strengths and tasks. Keep the raw score
as a baseline, investigate zero versus mean ablation agreement, and repeat across seeds
with fresh confirmation examples after any protocol changes. GPT-2's modest accuracy,
Qwen's near-ceiling accuracy, approximate control matching, BF16 quantization, and the
restriction to final-position interventions all limit the current interpretation.
