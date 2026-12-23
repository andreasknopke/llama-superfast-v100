#!/usr/bin/env bash
# BWE experiment: Muse-Glimmer-1.5-30B (muse-glimmer, UD-Q4_K_XL) + DFlash2 Q4_K_M + RidgeFill (speed mode).
#
# 524288-token context, four slots unified, f16 KV. The RidgeFill speed fill runs only for prompts of 60000
# tokens and more (clamped in the engine for muse-glimmer); shorter prompts stay exact. Exact tail 20480.
# Default for every other launcher is RidgeFill OFF.
#
# Usage: bwe_run_muse_ridgefill.sh [ctx] [ubatch] [n-max]
#   MUSE_MODEL / MUSE_DRAFT / MUSE_RIDGEFILL override the paths, MUSE_PORT the port (8084).
set -u
# upgraded BWE engine build (branch feature/volta-fastpath: CUTLASS FP16-acc prefill,
# fused SwiGLU, D=128 GQA=16 verify kernel, whole-cache Muse decode graphs).
# BWE_SERVER overrides the binary (default: the upgraded build).
BWE_SERVER=${BWE_SERVER:-/home/andre/bwe-volta-build/bin/llama-server}
cd /home/andre/bwe || exit 1

MODEL=${MUSE_MODEL:-/home/andre/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf}
DRAFT=${MUSE_DRAFT:-/home/andre/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf}
RF=${MUSE_RIDGEFILL:-/home/andre/models/ridgefill-projector-muse-q5-kv-S16.gguf}
CTX=${1:-524288}
UB=${2:-2048}
NMAX=${3:-7}
PORT=${MUSE_PORT:-8084}

exec "$BWE_SERVER" \
  -m "$MODEL" \
  -md "$DRAFT" \
  --spec-type draft-dflash --spec-draft-n-max "$NMAX" --spec-draft-ubatch 512 \
  -c "$CTX" --parallel 4 --kv-unified -fa on -ngl 99 \
  -ctk f16 -ctv f16 -ctkd f16 -ctvd f16 -t 12 -b "$UB" -ub "$UB" \
  --cache-ram 15360 --no-cache-idle-slots --ctx-checkpoints 16 \
  --jinja --metrics -fit off \
  --ridgefill "$RF" --ridgefill-mode speed --ridgefill-tail 20480 --ridgefill-min-prompt 60000 \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --host 0.0.0.0 --port "$PORT"
