#!/usr/bin/env bash
# Source this file; settings apply only to the current process and its children.
export DR_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export DR_WORKSPACE="${DR_WORKSPACE:-$HOME/projects/decoding-robustness}"
unset TRANSFORMERS_CACHE PYTHONPATH VIRTUAL_ENV
export HF_HOME="$DR_WORKSPACE/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$DR_WORKSPACE/cache/torch"
export TRITON_CACHE_DIR="$DR_WORKSPACE/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$DR_WORKSPACE/cache/inductor"
export CUDA_CACHE_PATH="$DR_WORKSPACE/cache/cuda"
export UV_CACHE_DIR="$DR_WORKSPACE/cache/uv"
export PIP_CACHE_DIR="$DR_WORKSPACE/cache/pip"
export XDG_CACHE_HOME="$DR_WORKSPACE/cache/xdg"
export TMPDIR="$DR_WORKSPACE/tmp"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS="${DR_CPU_THREADS:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$UV_CACHE_DIR" "$PIP_CACHE_DIR" \
  "$XDG_CACHE_HOME" "$TMPDIR" "$DR_WORKSPACE/runs" "$DR_WORKSPACE/logs"
