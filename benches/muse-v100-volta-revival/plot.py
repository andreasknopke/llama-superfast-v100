#!/usr/bin/env python3
"""Plot the Muse-Glimmer V100 benchmark (bench.py results.json).

Writes:
  muse-v100-prefill-decode.png  prefill and greedy decode throughput vs prompt length
  muse-v100-decode-kinds.png    decode throughput at a 4K prompt for code / prose / thinking / docs
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results.json"

SERIES = [
    ("vrd", "volta-revival-dense NVFP4 (FMM-2, int8 KV, DFlash2)", "#d1495b", "o"),
    ("bwe_iq4_rf", "BWE UD-IQ4_XS + RidgeFill S24 tail 20480 + FMM-2", "#2e86ab", "s"),
    ("bwe_q4_rf", "BWE UD-Q4_K_XL + RidgeFill S24 tail 20480 + FMM-2", "#3f8f5f", "^"),
    ("bwe_q4_fmm_only", "BWE UD-Q4_K_XL FMM-2 only (no RidgeFill)", "#c97b2e", "P"),
    ("bwe_q4_rf_nofmm", "BWE UD-Q4_K_XL + RidgeFill S24 (FMM-2 off)", "#8c6bb1", "D"),
    ("bwe_q4_exact", "BWE UD-Q4_K_XL exact attention (FMM-2 off, no RidgeFill)", "#555555", "v"),
]
LABEL = {k: lab for k, lab, _, _ in SERIES}
COLOR = {k: c for k, _, c, _ in SERIES}
MARKER = {k: m for k, _, _, m in SERIES}


def main():
    d = json.loads(RES.read_text())
    pts = [p for p in d["points"] if "error" not in p and p.get("timings")]
    main_pts = [p for p in pts if not p.get("tag")]
    kind_pts = {p["kind"]: p for p in pts if str(p.get("tag", "")).startswith("kind_")}

    engines = [k for k, *_ in SERIES if any(p["engine"] == k for p in main_pts)]
    engines_kind = [k for k, *_ in SERIES if any(p["engine"] == k for p in pts if str(p.get("tag", "")).startswith("kind_"))]

    # ---------- prefill + decode curves ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), sharex=True)
    for eng in engines:
        ps = sorted([p for p in main_pts if p["engine"] == eng], key=lambda p: p["prompt_tokens"])
        if not ps:
            continue
        xs = [p["prompt_tokens"] / 1000.0 for p in ps]
        pp = [p["timings"].get("prompt_per_second", 0.0) for p in ps]
        tg = [p["timings"].get("predicted_per_second", 0.0) for p in ps]
        ax1.plot(xs, pp, marker=MARKER[eng], color=COLOR[eng], linewidth=2, label=LABEL[eng])
        ax2.plot(xs, tg, marker=MARKER[eng], color=COLOR[eng], linewidth=2, label=LABEL[eng])
        for x, y in zip(xs, pp):
            ax1.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 6),
                         ha="center", fontsize=7, color=COLOR[eng])
        for x, y in zip(xs, tg):
            ax2.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 6),
                         ha="center", fontsize=7, color=COLOR[eng])

    # RidgeFill threshold (BWE fills only prompts >= 60k tokens) and FMM start (16k)
    for ax in (ax1, ax2):
        ax.axvline(60, color="#888888", linestyle=":", linewidth=1)
        ax.axvline(16.384, color="#bbbbbb", linestyle=":", linewidth=1)
        ax.grid(True, alpha=0.3)
    ax1.text(60, ax1.get_ylim()[1] * 0.97, " BWE RidgeFill ≥60K", fontsize=7, color="#666666", va="top")
    ax1.text(16.4, ax1.get_ylim()[1] * 0.90, " FMM-2 ≥16K", fontsize=7, color="#888888", va="top")

    ax1.set_title("Muse-Glimmer 1.5 30B on one Tesla V100 32 GB: prefill (cold prompt)")
    ax1.set_xlabel("prompt length (thousand tokens)")
    ax1.set_ylabel("prefill tok/s")
    ax2.set_title("Greedy DFlash2 decode (256 tokens after the prompt)")
    ax2.set_xlabel("prompt length (thousand tokens)")
    ax2.set_ylabel("decode tok/s")
    ax1.set_xlim(left=0)
    ax2.set_xlim(left=0)
    ax1.set_ylim(bottom=0)
    ax2.set_ylim(bottom=0)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(HERE / "muse-v100-prefill-decode.png", dpi=150)
    plt.close(fig)

    # ---------- decode by prompt kind ----------
    kinds_order = ["code", "prose", "thinking", "docs"]
    kind_labels = {"code": "code continuation", "prose": "prose chronicle",
                   "thinking": "reasoning", "docs": "documentation"}
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    n_eng = max(1, len(engines_kind))
    width = 0.8 / n_eng
    for j, eng in enumerate(engines_kind):
        vals = []
        for k in kinds_order:
            p = None
            for q in pts:
                if q["engine"] == eng and q.get("tag") == f"kind_{k}":
                    p = q
                    break
            vals.append(p["timings"].get("predicted_per_second", 0.0) if p else 0.0)
        xs = [i + (j - (n_eng - 1) / 2.0) * width for i in range(len(kinds_order))]
        bars = ax.bar(xs, vals, width=width, color=COLOR[eng], label=LABEL[eng])
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.0f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(kinds_order)))
    ax.set_xticklabels([kind_labels.get(k, k) for k in kinds_order])
    ax.set_ylabel("greedy decode tok/s")
    ax.set_title("DFlash2 greedy decode at a 4K-token prompt by prompt kind (128 tokens)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "muse-v100-decode-kinds.png", dpi=150)
    plt.close(fig)
    print("wrote", HERE / "muse-v100-prefill-decode.png")
    print("wrote", HERE / "muse-v100-decode-kinds.png")


if __name__ == "__main__":
    main()
