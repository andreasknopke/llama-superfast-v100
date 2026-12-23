#!/usr/bin/env bash
# BWE: Muse-Glimmer-1.5-30B (muse-glimmer, UD-Q4_K_XL) + DFlash2 Q4_K_M drafter on the V100 32GB.
#
# 524288-token context, four slots on one unified pool, f16 KV (26.5 GiB at start, 26.8 GiB after a
# request). -fit off is required above 262144: the memory-fit probe currently fails loading the draft.
# The pool can be lowered to 262144 (22.7 GiB start) with the first argument.
# Volta QPN tensor-core routes and sweeps for the Muse-Glimmer shapes (target and draft), Muse-glimmer
# enabled for the unified-cache window/placement, DFlash2 features kept on the device.
#
# Measured on the V100-SXM2-32GB (single stream, DFlash2 n-max 7, greedy):
#   2737-token prompt: prefill 1236 tok/s (16K/1 slot) / 1185 tok/s (262K/4 slots), decode 94.8 / 93.4 tok/s
#   4919-token prompt: prefill 1224 tok/s, decode 107.9 tok/s (acceptance 0.50, mean len 4.50)
#   19100-token prompt: prefill 1212 tok/s
#   4 slots, 262144 ctx: 22.7 GiB at start, 24.0 GiB under 4 concurrent requests
#   4 slots, 524288 ctx: 26.5 GiB at start, 26.8 GiB after a request (~5.3 GiB spare)
#
# Usage: bwe_run_muse.sh [ctx] [ubatch] [n-max]
#   MUSE_MODEL / MUSE_DRAFT override the GGUF paths, MUSE_PORT the port (8084).
set -u
# upgraded BWE engine build (branch feature/volta-fastpath: CUTLASS FP16-acc prefill,
# fused SwiGLU, D=128 GQA=16 verify kernel, whole-cache Muse decode graphs).
# BWE_SERVER overrides the binary (default: the upgraded build).
BWE_SERVER=${BWE_SERVER:-/home/andre/bwe-volta-build/bin/llama-server}
cd /home/andre/bwe || exit 1

MODEL=${MUSE_MODEL:-/home/andre/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf}
DRAFT=${MUSE_DRAFT:-/home/andre/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf}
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
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --host 0.0.0.0 --port "$PORT"
