#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
revision=228791fb499afffb54b46200aca536f79142f117
url=https://github.com/karpathy/autoresearch.git
destination="$DR_WORKSPACE/tools/autoresearch-upstream"
if [[ ! -e "$destination" ]]; then
  git clone --no-checkout "$url" "$destination"
  git -C "$destination" -c core.autocrlf=false checkout --detach "$revision"
fi
[[ "$(git -C "$destination" remote get-url origin)" == "$url" ]]
[[ "$(git -C "$destination" rev-parse HEAD)" == "$revision" ]]
[[ -z "$(git -C "$destination" status --porcelain)" ]]
printf 'Verified autoresearch %s at %s\n' "$revision" "$destination"
