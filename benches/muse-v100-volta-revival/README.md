# Muse-Glimmer 1.5 30B on one V100: BWE vs volta-revival-dense

Measured 2026-12-23 on one Tesla V100-SXM2-32GB (32 GB, no other GPU user), 12 CPU threads.
Both engines run Muse-Glimmer 1.5 30B with DFlash2 speculative decoding (K=7) and their
long-context acceleration enabled:

| | BWE | volta-revival-dense |
|---|---|---|
| build | `/home/andre/bwe-volta-build` (branch `feature/volta-fastpath`, this branch) | `/home/andre/volta-revival-dense/build-v100/apps/ninfer-serve` |
| model | `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf` / `...-UD-Q4_K_XL.gguf` | `Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer` |
| KV cache | f16 | int8 |
| long-context attention | FMM-2 on the 13 global NoPE layers from 16,384 tokens, exact below | FMM-2 on the 13 global NoPE layers from 16,384 tokens, dense below |
| near-lossless prefill fill | `--ridgefill ridgefill-projector-muse-q4-kv-S24.gguf --ridgefill-mode speed --ridgefill-tail 20480 --ridgefill-min-prompt 60000` (fills prompts >= 60K tokens) | n/a (FMM-2 only) |
| draft | `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, `--spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-ubatch 512` | `--spec dflash2 --draft-tokens 7` |
| context | `-c 524288`, single session (`--parallel 1`, `--kv-unified`) | `--max-context 524288 --kv-capacity 524288 --max-concurrency 4` |
| sampling | greedy (`temperature 0`) for the curves; one sampled point (`temperature 1.0, top_p 0.95, top_k 20`) at 128K | same |

BWE prompts use the chronicle-prose unit of the earlier long-context runs (`prompts.py`), scaled
so the server-reported prompt token count lands on the target (x axis in every table/figure is
the tokens the engine actually saw; vrd's prompt tokenizes to ~1.5% fewer tokens on the same
text). Every point starts a fresh server, runs one tiny unrelated warmup, then one cold chat
completion with `max_tokens=256`. A 64-token (vrd) / 145-token (BWE chat template) system-prefix
overlap with the warmup is cached; server prefill tok/s excludes those tokens (~0.1-1.8% of the
prompt; negligible above 32K).

`bench.py` produced `results.json`, `plot.py` drew the figures. All raw timings (including
`usage`, draft acceptance, prefills) are in `results.json`.

## Prefill

![prefill and decode vs prompt length](muse-v100-prefill-decode.png)

Prefill tok/s (server-reported, cold prompt):

| prompt tokens | vrd NVFP4 FMM-2 | BWE IQ4_XS RF+FMM | BWE Q4_K_XL RF+FMM | BWE Q4_K_XL FMM-2 only |
|---:|---:|---:|---:|---:|
| 8,208 / 8,243 | **1,759** | 1,209 | 1,228 | - |
| 32,164 / 32,199 | **1,705** | 1,194 | 1,210 | - |
| 64,103 / 64,138 | **1,671** | 1,552 | 1,501 | 1,216 |
| 127,987 / 128,022 | 1,450 | 1,557 | **1,619** | 995 |
| 255,750 / 255,785 | 1,367 | 1,551 | **1,568** | 946 |
| 511,275 / 511,310 | 1,347 | 1,416 | **1,445** | - |

- Below 60K tokens BWE has no RidgeFill fill and runs its FMM-2 prefill at 1.2K tok/s, ~30%
  behind vrd's 1.67-1.76K. From 60K on, RidgeFill S24 (tail 20480, near-lossless: +1.9-2.5% PPL)
  plus FMM-2 puts BWE ahead of vrd: +7% at 128K (Q4) and +15% at 256K, +5-7% at 512K.
- FMM-2 keeps BWE's prefill flat from 65K to 256K (1.55K for IQ4_XS, 1.50-1.62K for Q4_K_XL);
  the drop at 512K (1.42-1.45K) is the fixed 20,480-token exact tail growing in the quadratic
  attention term. Without FMM-2 the same setup (RidgeFill only) drops from 1.3K at 118K to
  0.62K at 256K in the earlier chart; FMM-2 adds +20-25% at 128K and ~2.5x at 256K over that.
- Q4_K_XL is ~0-5% faster than IQ4_XS in this setup (both ~15.7 GB); IQ4_XS has the slightly
  better 64K PPL (2.70 vs 2.73, see Quality).
- vrd's prefill is nearly context-flat: 1.76K at 8K down to 1.35K at 512K (-23%).

## Decode (greedy DFlash2, 256 tokens)

![decode by prompt kind](muse-v100-decode-kinds.png)

Decode tok/s after the prompt (draft acceptance in parentheses):

| prompt tokens | vrd NVFP4 | BWE IQ4_XS RF+FMM | BWE Q4_K_XL RF+FMM | BWE Q4_K_XL FMM-2 only |
|---:|---:|---:|---:|---:|
| 8,208 / 8,243 | **370.0** (88%) | 146.6 (91%) | 169.0 (92%) | - |
| 32,164 / 32,199 | 94.6 (28%) | **147.2** (92%) | 111.2 (92%) | - |
| 64,103 / 64,138 | 61.5 (29%) | 42.2 (32%) | 43.4 (31%) | **125.3** (88%) |
| 127,987 / 128,022 | 47.2 (34%) | 39.5 (31%) | 37.2 (30%) | **94.1** (91%) |
| 255,750 / 255,785 | 50.7 (31%) | 41.4 (40%) | 48.9 (45%) | **67.4** (76%) |
| 511,275 / 511,310 | **66.3** (48%) | 31.5 (31%) | 33.7 (34%) | - |

- **Short context (< 64K): BWE's decode is competitive to strong.** vrd reaches 370 tok/s at 8K
  because its draft accepts 88%, then collapses to 94.6 at 32K (acceptance 28%, its long-context
  FMM-2 decode path/draft changes at 16K). BWE holds 147-169 tok/s and 91-92% acceptance out to
  32K; the prose/decode-kind suite at 4K gives BWE Q4_K_XL 182-188 tok/s and IQ4_XS 162-168 tok/s
  on code/prose/thinking, vs vrd 300-412 tok/s.
- **From 60K on, RidgeFill S24 collapses BWE's DFlash2 draft acceptance**: at 64K/128K it is
  31-32% (42.2/39.5 tok/s for IQ4_XS, 43.4/37.2 for Q4_K_XL), vs 88-91% without RidgeFill. The
  same Q4_K_XL with FMM-2 only (no RidgeFill) decodes at 125.3/94.1/67.4 tok/s at 64K/128K/256K
  while prefill is 1.22/0.99/0.95K tok/s. RidgeFill's projected late layers are apparently what
  the draft target features need; the speed fill trades decode acceptance for prefill speed.
  With RidgeFill on, vrd's long-context decode (47-66 tok/s) is ahead of BWE's (31-49 tok/s),
  with prefill of BWE still 5-15% ahead at 128K-256K.
- Sampled decode at 128K (`temperature 1.0, top_p 0.95, top_k 20`, 256 tokens): vrd 43.4 tok/s
  (prefill 1,446), BWE Q4_K_XL RF+FMM 44.4 (1,590), IQ4_XS RF+FMM 42.5 (1,554); all three at
  ~30% draft acceptance, same picture as greedy at that depth.
- Decode by prompt kind at a 4K-token prompt (128 tokens, greedy; bar chart above):

| kind | vrd | BWE IQ4_XS RF+FMM | BWE Q4_K_XL RF+FMM |
|---|---:|---:|---:|
| code | 408.5 | 162.0 | 181.9 |
| prose | 300.2 | 162.9 | 183.3 |
| reasoning | 412.1 | 167.8 | 187.8 |
| documentation | 401.5 | 66.8 | 74.4 |

  The documentation continuation is BWE's weak spot: draft acceptance drops to 32% (87/275),
  while vrd accepts 92%. For code/prose/reasoning BWE accepts 95-100%.

## Quality (comparable quality setup)

Perplexity on the fork documentation corpus (`CHANGES.md`, `README.md`, `docs/*.md`, 64K
context):

| configuration | 64K PPL | vs its exact |
|---|---:|---:|
| BWE UD-Q4_K_XL exact (FMM-2 off, no RidgeFill) | 2.7331 | - |
| BWE UD-Q4_K_XL + RidgeFill S24 tail 20480 | 2.7852 | +1.9% |
| BWE UD-Q4_K_XL + RidgeFill + FMM-2 (default, 32 near clusters 2-level) | 2.8664 | +4.9% |
| BWE UD-IQ4_XS exact | 2.7043 | - |
| BWE UD-IQ4_XS + RidgeFill S24 tail 20480 | 2.7720 | +2.5% |
| BWE UD-IQ4_XS + RidgeFill + FMM-2 | 2.8534 | +5.5% |
| vrd NVFP4 + int8 KV, FMM-2 off | 3.4349 | - |
| vrd NVFP4 + int8 KV, FMM-2 budget 1024, min-pos 16384 | 3.5559 | +3.5% |

(BWE: `llama-perplexity -c 65536 --chunks 1`, f16 KV, 65,536 scored tokens. vrd:
`ninfer-muse-bench --ppl-text --max-context 65536 --kv-dtype int8 --fmm-budget 0/1024
--fmm-min-pos 16384 --max-text-tokens 65000`, 64,999 scored tokens. Same text; vrd's tokenizer
yields ~1.5% more tokens, so absolute PPL across engines is approximate; within-engine deltas
are exact comparisons.)

- BWE keeps a large quality advantage: even with RidgeFill + FMM-2, BWE PPL is 2.85-2.87 vs
  vrd's 3.43-3.56 at the same 64K context (`IQ4_XS + RF + FMM` is both faster and better than
  `Q4_K_XL + RF + FMM`). The FMM-2 penalty on the accelerated setup (+2.9% relative to
  RidgeFill alone) is in the same class as vrd's own FMM-2 penalty (+3.5%).
- vrd's documentation states KLD 0.09 at 512K and 91% same next token for its FMM-2, and
  KLD 0.022 at 40K when starting at 16,384 tokens; the 64K measurement above is consistent
  with that.

## Setup effects to note

- **BWE `--parallel 4` costs ~15% single-request prefill.** Measured on the 64K prose prompt
  with the same Q4_K_XL + RidgeFill + FMM-2 configuration: `--parallel 1` 1,766 tok/s vs
  `--parallel 4` 1,490 tok/s (IQ4_XS `--parallel 1` 1,559 tok/s). vrd `--max-concurrency 1` vs
  `4` has no measurable effect on a single request (32K prompt: 1,692 vs 1,675 prefill tok/s,
  113.0 vs 123.3 decode tok/s). The benchmark curves use BWE `--parallel 1` for a like-for-like
  single-session comparison with vrd; the shipped launchers still use `--parallel 4` (four
  sessions) and pay that single-request penalty.
- Run-to-run prefill variance on this V100 is ~5-10% (the same config measured 1,500-1,766
  tok/s across sessions); all curves were collected in one run per engine.
- DFlash2 draft acceptance is the dominant decode factor on both engines. BWE should either
  keep RidgeFill only for prefill-heavy requests or make its late-layer projected hidden states
  usable by the draft (or cap/disable the draft when RidgeFill filled) - currently the 60K
  prompt threshold is exactly where draft acceptance falls from ~90% to ~31%.

## Reproduce

```sh
cd benches/muse-v100-volta-revival
python3 bench.py --engines vrd,bwe_iq4_rf,bwe_q4_rf --sizes 8192,32768,65536,131072,262144,524288 \
    --max-tokens 256 --sampling-size 131072 --kinds code,prose,thinking,docs
python3 bench.py --engines bwe_q4_fmm_only --sizes 65536,131072,262144 --max-tokens 256 \
    --sampling-size 0 --kinds ""
python3 plot.py
```

`bench.py` restarts the server for every point (cold prefix cache), writes `results.json`, and
resumes missing points on re-run. `table.py` prints the tables from `results.json`.
