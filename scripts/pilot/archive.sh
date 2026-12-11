#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
[[ $# == 2 ]] || { echo 'Usage: archive.sh RUN_ID /absolute/output.tar.gz' >&2; exit 2; }
[[ "$1" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid run ID' >&2; exit 2; }
[[ "$2" == /* && ! -e "$2" ]] || { echo 'Use a new absolute archive path.' >&2; exit 2; }
run="$DR_WORKSPACE/runs/$1"
[[ -f "$run/manifest.json" ]] || { echo 'Run manifest missing' >&2; exit 2; }
exec 8>"$run/.lock"
flock -n 8 || { echo 'Run is locked; stop it before archiving.' >&2; exit 75; }
[[ ! -f "$run/RUNNING" ]] || { echo 'Stop the run gracefully before archiving.' >&2; exit 75; }
tar -czf "$2" -C "$DR_WORKSPACE" "runs/$1"
(
  cd "$(dirname "$2")"
  archive_name="$(basename "$2")"
  sha256sum "$archive_name" > "$archive_name.sha256"
)
