#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_PATH="${1:-$HOME/.local/lib/vllm-hcu/libmasked_moe_sum_v1.so}"
mkdir -p "$(dirname "$OUT_PATH")"

HIPCC="${HIPCC:-$(command -v hipcc || echo /opt/dtk/bin/hipcc)}"
TMP="${OUT_PATH}.tmp.$$"
trap 'rm -f "$TMP"' EXIT
"$HIPCC" -O3 -std=c++17 -fPIC -shared \
  --offload-arch=gfx936 \
  -o "$TMP" \
  "$SCRIPT_DIR/masked_moe_sum.hip"
mv -f "$TMP" "$OUT_PATH"

echo "Built $OUT_PATH"
