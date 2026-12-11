# Copying-score calibration

This diagnostic follows the initial pilot's sparse Qwen 7B copying scores. It separates
sample size, arithmetic precision and choice of input representation. No representation
variant is assumed to be a better mechanism detector, and no model weights are changed.

The protocol is fixed before running the calibration:

- Use the same model revisions and seed as each original full pilot.
- Expand the uniform vocabulary sample from 512 to 4,096 unique non-special tokens.
  The first 512 are exactly the original sample. Save scores in eight blocks so
  half-sample stability can be measured without selecting tokens from results.
- Keep the original raw `E V_h O_h U` top-five score. Also report top-one/top-50,
  mean reciprocal rank, rank percentile and standardized diagonal logit contrast.
- Use a cyclic permutation of token identities as a negative label control. This
  is a label control, not a random-weight or random-circuit baseline.
- Measure the direct `E U` readout as a baseline and record actual weight tying.
- On a fixed 256-token panel, compare raw embeddings, per-layer normalized raw
  embeddings and the actual normalized value inputs from single-token forward passes.
  The latter includes preceding layers' processing and positional information. All
  three readouts retain the same bias-free `V_h O_h U` map to isolate the input change.
- Check the value-head slicing and grouped-query routing against actual single-token
  attention outputs, including value biases. Compare FP32 with FP64 weight-product
  logits on 16 tokens and three heads selected by fixed layer/head positions.
- Report descriptive correlations only with the original **discovery** measurements.
  Do not load confirmation outcomes or select a metric on confirmation performance.

The raw score already multiplies in FP32 even when model weights and forward passes
use BF16. The FP64 audit checks that computation on the loaded weights; it cannot
recover precision absent from the checkpoint.

This representation concern has precedent. The original
[transformer-circuits framework](https://transformer-circuits.pub/2021/framework/index.html)
analyzes OV copying in simplified transformers. Appendix H of
[Copy Suppression](https://aclanthology.org/2024.blackboxnlp-1.22.pdf) discusses how GPT-2's
first MLP changes the representation used in copying analysis. Our single-token,
per-layer diagnostic is different from that paper's effective embedding; it is an
input-representation sensitivity check, not a replication or a novel established score.

The completed runs and decision are in the
[calibration report](reports/2026-12-11-calibration/README.md).

```bash
bash scripts/pilot/run.sh --calibrate --reference-run qwen7-pilot-001 \
  --run-id qwen7-calibration-001
bash scripts/pilot/run.sh --calibrate --reference-run qwen15-pilot-001 \
  --run-id qwen15-calibration-001
bash scripts/pilot/run.sh --calibrate --reference-run gpt2-pilot-001 \
  --run-id gpt2-calibration-001
```

Use the same command with `--resume` after interruption. The existing launcher provides
the GPU lock, busy-GPU check and isolated caches. Results live in `runs/<run-id>/` and
can be exported with `scripts/pilot/archive.sh`. The manifest hashes the referenced
discovery inputs/results and executable source, and the archive retains copies of both.
Keep the reference run under its recorded run ID when migrating a calibration run.

The calibration reads a model-specific token sample, not a common multilingual semantic
sample. Single-token contexts are artificial. Layer-normalization and representation
variants change the quantity being measured, and increasing score resolution is not
validation of a causal copying mechanism. Any new metric or protocol chosen from these
results requires a fresh held-out test on more than this task and seed.
