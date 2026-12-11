#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
python3 -c 'import sys; assert sys.version_info[:2] == (3, 10), "Use Python 3.10 for the supplied Linux lockfile"'
exec 8>"$DR_WORKSPACE/bootstrap.lock"
flock -n 8 || { echo 'Another bootstrap is running.' >&2; exit 75; }
if [[ ! -x "$DR_WORKSPACE/tools/bin/uv" ]]; then
  python3 -m venv "$DR_WORKSPACE/tools"
  "$DR_WORKSPACE/tools/bin/python" -m pip install 'uv==0.8.22'
fi
uv="$DR_WORKSPACE/tools/bin/uv"
[[ "$($uv --version)" == 'uv 0.8.22' ]] || { echo 'Expected uv 0.8.22' >&2; exit 1; }
if [[ ! -x "$DR_WORKSPACE/venv/bin/python" ]]; then
  "$uv" venv --python python3 "$DR_WORKSPACE/venv"
fi
"$uv" pip sync --python "$DR_WORKSPACE/venv/bin/python" --require-hashes \
  "$DR_REPO/pilot/requirements.lock"
"$DR_WORKSPACE/venv/bin/python" -c 'import torch, transformers; print({"torch": torch.__version__, "transformers": transformers.__version__})'
