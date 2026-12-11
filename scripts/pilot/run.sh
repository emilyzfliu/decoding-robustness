#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
[[ -x "$DR_WORKSPACE/venv/bin/python" ]] || { echo 'Run bootstrap.sh first.' >&2; exit 1; }
gpu="${DR_GPU:-0}"
uuid="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"
[[ "$uuid" =~ ^GPU-[a-zA-Z0-9-]+$ ]] || { echo 'Select exactly one physical GPU.' >&2; exit 1; }
lockdir="${DR_GPU_LOCK_DIR:-/tmp/shared-gpu-locks-$UID}"
mkdir -p "$lockdir"
exec 9>"$lockdir/$uuid.lock"
flock -n 9 || { echo "GPU reserved by another cooperating job: $uuid" >&2; exit 75; }
busy="$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)"
[[ -z "$busy" ]] || { echo "GPU already has compute processes; refusing to launch: $busy" >&2; exit 75; }
export CUDA_VISIBLE_DEVICES="$uuid"
cd "$DR_REPO"
entry=pilot.run
if [[ "${1:-}" == --calibrate ]]; then
  entry=pilot.calibrate
  shift
elif [[ "${1:-}" == --functional ]]; then
  entry=pilot.functional_run
  shift
elif [[ "${1:-}" == --factorize ]]; then
  entry=pilot.factorization_run
  shift
elif [[ "${1:-}" == --autoresearch ]]; then
  entry=pilot.autoresearch.run
  shift
elif [[ "${1:-}" == --format-transfer ]]; then
  entry=pilot.autoresearch.format_run
  shift
fi
exec "$DR_WORKSPACE/venv/bin/python" -m "$entry" "$@"
