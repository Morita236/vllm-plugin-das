#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEST="${1:-${HOME}/.local/lib/vllm-hcu/libmoe_map_sort_v1.so}"
mkdir -p "$(dirname "$DEST")"
HIPCC="${HIPCC:-$(command -v hipcc || echo /opt/dtk/bin/hipcc)}"
TMP="${DEST}.tmp.$$"
trap 'rm -f "$TMP"' EXIT
"$HIPCC" -x hip --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared \
  "$HERE/moe_map_sort.hip" -o "$TMP"
mv -f "$TMP" "$DEST"
echo "built: $DEST"
