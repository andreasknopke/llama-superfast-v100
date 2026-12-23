#!/usr/bin/env python3
"""Muse-Glimmer 1.5 30B on one Tesla V100 32 GB: BWE (Volta fast path + FMM-2 + RidgeFill)
against volta-revival-dense (NVFP4 + FMM-2 + DFlash2).

For every prompt length each server is started fresh, a tiny warmup request runs, and one
cold-prompt chat completion measures prompt processing (prefill) and greedy DFlash2 decode
(`max_tokens`). Prompt token counts are the server-reported totals, so each curve is plotted
against the tokens the engine actually saw. A decode suite additionally measures the decode
speed on four prompt kinds at a 4K-token prompt (code / prose / thinking / docs).

Usage:
    python3 bench.py --engines vrd,bwe_iq4_rf,bwe_q4_rf --sizes 8192,32768,65536,131072,262144,524288
Results are written to results.json (next to this script).
"""
import argparse
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

from prompts import CODE_UNIT, PROSE_UNIT, THINK_UNIT

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT_JSON = HERE / "results.json"
MODELS = Path("/home/andre/models")

BWE_BIN = "/home/andre/bwe-volta-build/bin/llama-server"
BWE_MODEL_Q4 = str(MODELS / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
BWE_MODEL_IQ4 = str(MODELS / "Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf")
BWE_DRAFT = str(MODELS / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
RF_S24 = str(MODELS / "ridgefill-projector-muse-q4-kv-S24.gguf")

VRD_BIN = "/home/andre/volta-revival-dense/build-v100/apps/ninfer-serve"
VRD_MODEL = str(MODELS / "Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer")

ENGINE_PORTS = {"vrd": 8212, "bwe_iq4_rf": 8213, "bwe_q4_rf": 8214,
                "bwe_q4_exact": 8215, "bwe_q4_rf_nofmm": 8216, "bwe_q4_fmm_only": 8217}

KIND_INSTR = {
    "code": "Review all the functions above and write a detailed analysis of every bug, edge case, "
            "and improvement opportunity you can find. Be exhaustive.",
    "prose": "Continue this chronicle in the same style for as long as you can, covering at least "
             "three more generations.",
    "thinking": "Now reason carefully about whether the conclusion above is correct, exploring every "
                "alternative, and give a final verdict with full justification.",
}


def build_kind_prompt(kind: str, target_chars: int) -> str:
    unit = {"code": CODE_UNIT, "prose": PROSE_UNIT, "thinking": THINK_UNIT}[kind]
    reps = max(1, target_chars // len(unit)) + 1
    if kind == "code":
        body = "\n".join(unit.format(i=i) for i in range(reps))
    else:
        body = "\n".join(unit for _ in range(reps))
    return body[:target_chars] + "\n\n" + KIND_INSTR[kind]


def build_corpus(min_chars: int) -> str:
    """Natural text from the fork's own documentation, repeated deterministically."""
    paths = []
    for name in ("CHANGES.md", "README.md", "README-27B.md", "RIDGEFILL.md"):
        p = REPO / name
        if p.is_file():
            paths.append(p)
    for pat in ("docs/*.md", "benches/*/*.md"):
        paths.extend(sorted(REPO.glob(pat)))
    parts = []
    for p in paths:
        try:
            parts.append(p.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            pass
    text = "\n\n".join(parts)
    if not text:
        raise SystemExit("no corpus sources found")
    chunks = []
    total = 0
    while total < min_chars:
        chunks.append(text)
        total += len(text)
    return "".join(chunks)


def http_get_json(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_post_json(url: str, payload: dict, timeout: float):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_ready(port: int, proc=None, log_path=None, timeout: float = 900.0):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            tail = ""
            if log_path is not None:
                try:
                    lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
                    tail = " | ".join(lines[-4:])
                except OSError:
                    pass
            raise RuntimeError(f"server exited early (code {proc.returncode}): {tail}")
        try:
            r = http_get_json(f"http://127.0.0.1:{port}/v1/models", timeout=3.0)
            data = r.get("data") or []
            if data:
                return data[0].get("id", "model")
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(0.5)
    raise RuntimeError(f"server on port {port} not ready after {timeout}s: {last}")


def gpu_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return -1


def wait_gpu_free(limit_mib: int = 2048, timeout: float = 120.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        used = gpu_used_mib()
        if 0 <= used <= limit_mib:
            return True
        time.sleep(1.0)
    return False


def make_engine(name: str, port: int):
    """Return (cmd, env) for an engine configuration."""
    env = dict(os.environ)
    if name.startswith("bwe_"):
        model = BWE_MODEL_IQ4 if name.startswith("bwe_iq4") else BWE_MODEL_Q4
        rf = "_rf" in name
        fmm = "0" if (name.endswith("_exact") or "nofmm" in name) else "1"
        env["LLAMA_MUSE_FMM2"] = fmm
        args = [
            BWE_BIN,
            "-m", model,
            "-md", BWE_DRAFT,
            "--spec-type", "draft-dflash", "--spec-draft-n-max", "7", "--spec-draft-ubatch", "512",
            "-c", "524288", "--parallel", "1", "--kv-unified", "-fa", "on", "-ngl", "99",
            "-ctk", "f16", "-ctv", "f16", "-ctkd", "f16", "-ctvd", "f16", "-t", "12",
            "-b", "2048", "-ub", "2048",
            "--cache-ram", "15360", "--no-cache-idle-slots", "--ctx-checkpoints", "16",
            "--jinja", "--metrics", "-fit", "off",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "64",
            "--host", "127.0.0.1", "--port", str(port),
        ]
        if rf:
            args += [
                "--ridgefill", RF_S24,
                "--ridgefill-mode", "speed", "--ridgefill-tail", "20480",
                "--ridgefill-min-prompt", "60000",
            ]
        return args, env
    if name == "vrd":
        args = [
            VRD_BIN, VRD_MODEL,
            "--host", "127.0.0.1", "--port", str(port),
            "--max-context", "524288", "--kv-capacity", "524288",
            "--max-concurrency", "4", "--pending-timeout-ms", "900000",
            "--kv-dtype", "int8", "--spec", "dflash2", "--draft-tokens", "7",
            "--preserve-thinking", "--default-max-tokens", "524288",
            "--host-kv-mib", "2048", "--host-state-slots", "4",
            "--vision",
        ]
        return args, env
    raise SystemExit(f"unknown engine {name}")


def start_server(engine: str, port: int, log_path: Path):
    cmd, env = make_engine(engine, port)
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log, start_new_session=True)
    return proc, log


def stop_server(proc, log):
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)
    try:
        log.close()
    except Exception:  # noqa: BLE001
        pass
    wait_gpu_free(2048, 120.0)
    time.sleep(0.5)


def run_request(port: int, model_id: str, text: str, max_tokens: int, temperature: float,
                top_p=None, top_k=None, timeout: float = 3600.0):
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "stream": False,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    t0 = time.time()
    resp = http_post_json(f"http://127.0.0.1:{port}/v1/chat/completions", payload, timeout)
    wall = time.time() - t0
    return resp, wall


def measure_point(engine: str, port: int, corpus: str, target_tokens: int,
                  max_tokens: int, temperature: float, top_p=None, top_k=None,
                  log_tag: str = "", prompt_text=None, kind: str = "prose"):
    chars = int(target_tokens * 4.85) + 400
    if prompt_text is None:
        # the chronicle prose prompt of the earlier long-context runs, scaled to the target length
        prompt = build_kind_prompt("prose", chars)
    else:
        prompt = prompt_text
    log_path = HERE / f"log_{engine}_{target_tokens}{log_tag}.log"
    proc, log = start_server(engine, port, log_path)
    try:
        model_id = wait_ready(port, proc, log_path)
        # warm up CUDA graphs / clocks with a tiny unrelated prompt (no prefix overlap with the corpus)
        try:
            run_request(port, model_id, "Warm-up. Reply with one word.", 4, 0.0, timeout=180.0)
        except Exception as e:  # noqa: BLE001
            print(f"  warmup warning: {e}", flush=True)
        time.sleep(1.0)
        resp, wall = run_request(port, model_id, prompt, max_tokens, temperature,
                                 top_p=top_p, top_k=top_k)
        tim = resp.get("timings") or {}
        usage = resp.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        if prompt_tokens is None:
            prompt_tokens = int(tim.get("prompt_n", 0) + tim.get("cache_n", 0))
        msg = ""
        try:
            m = resp["choices"][0]["message"]
            msg = ((m.get("reasoning_content") or "") + "|" + (m.get("content") or "")).strip("|")
        except Exception:  # noqa: BLE001
            pass
        rec = {
            "engine": engine,
            "target_tokens": target_tokens,
            "prompt_chars": chars,
            "prompt_tokens": prompt_tokens,
            "usage": usage,
            "timings": tim,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "max_tokens": max_tokens,
            "wall_s": round(wall, 3),
            "sample": msg[:120],
            "tag": log_tag,
            "kind": kind,
        }
        print(
            f"{engine:14s} {kind:8s} target={target_tokens:7d} prompt={prompt_tokens:7d} "
            f"pp={tim.get('prompt_per_second', 0.0):7.1f} tok/s "
            f"tg={tim.get('predicted_per_second', 0.0):6.1f} tok/s "
            f"n_gen={tim.get('predicted_n', 0)} "
            f"draft={tim.get('draft_n_accepted', 0)}/{tim.get('draft_n', 0)} "
            f"cache={tim.get('cache_n', 0)} wall={wall:.1f}s",
            flush=True,
        )
        return rec
    finally:
        stop_server(proc, log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="vrd,bwe_iq4_rf,bwe_q4_rf",
                    help="comma separated: vrd,bwe_iq4_rf,bwe_q4_rf,bwe_q4_exact,bwe_q4_rf_nofmm")
    ap.add_argument("--sizes", default="8192,32768,65536,131072,262144,524288")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--port", type=int, default=8201)
    ap.add_argument("--out", default=str(OUT_JSON))
    ap.add_argument("--sampling-size", type=int, default=131072,
                    help="also run one sampled (temp 1.0/top-p .95/top-k 64) decode point at this size; 0 skips")
    ap.add_argument("--kinds", default="code,prose,thinking,docs",
                    help="decode prompt-kind suite at a 4K-token prompt; empty string skips")
    args = ap.parse_args()

    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    engines = [x.strip() for x in args.engines.split(",") if x.strip()]
    kinds = [x.strip() for x in args.kinds.split(",") if x.strip()]
    corpus = build_corpus((max(sizes) if sizes else 65536) * 3.56 + 50000)

    out_path = Path(args.out)
    results = {"meta": {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "sizes": sizes,
                        "max_tokens": args.max_tokens, "gpu": "Tesla V100-SXM2-32GB"},
               "points": []}
    if out_path.exists():
        try:
            results = json.loads(out_path.read_text())
        except Exception:  # noqa: BLE001
            pass

    done = {(p["engine"], p["target_tokens"], p.get("tag", "")) for p in results.get("points", [])}

    for engine in engines:
        port = ENGINE_PORTS.get(engine, args.port)
        for size in sizes:
            key = (engine, size, "")
            if key in done:
                print(f"skip {engine} {size}", flush=True)
                continue
            if not wait_gpu_free(2500, 240.0):
                print(f"warning: GPU still busy before {engine} {size}", flush=True)
            try:
                rec = measure_point(engine, port, corpus, size, args.max_tokens, 0.0)
            except Exception as e:  # noqa: BLE001
                print(f"FAILED {engine} {size}: {e}", flush=True)
                rec = {"engine": engine, "target_tokens": size, "error": str(e)}
            results["points"].append(rec)
            out_path.write_text(json.dumps(results, indent=1))
            time.sleep(1.0)

        if args.sampling_size > 0:
            key = (engine, args.sampling_size, "sampled")
            if key not in done:
                if wait_gpu_free(2500, 240.0):
                    try:
                        rec = measure_point(engine, port, corpus, args.sampling_size, args.max_tokens, 1.0,
                                            top_p=0.95, top_k=20, log_tag="_sampled", kind="prose")
                    except Exception as e:  # noqa: BLE001
                        print(f"FAILED sampled {engine}: {e}", flush=True)
                        rec = {"engine": engine, "target_tokens": args.sampling_size, "tag": "sampled",
                               "kind": "prose", "error": str(e)}
                    if "tag" not in rec:
                        rec["tag"] = "sampled"
                    results["points"].append(rec)
                    out_path.write_text(json.dumps(results, indent=1))

        # decode content suite: code / prose / thinking / docs at a 4K-token prompt
        for kind in kinds:
            tag = f"kind_{kind}"
            key = (engine, 4096, tag)
            if key in done:
                continue
            if not wait_gpu_free(2500, 240.0):
                continue
            if kind == "docs":
                chars = int(4096 * 3.56) + 400
                prompt_text = corpus[:chars] + "\n\nContinue the document above with a detailed technical paragraph."
            else:
                prompt_text = build_kind_prompt(kind, 15000)
            try:
                rec = measure_point(engine, port, corpus, 4096, 128, 0.0,
                                    log_tag=tag, prompt_text=prompt_text, kind=kind)
            except Exception as e:  # noqa: BLE001
                print(f"FAILED {tag} {engine}: {e}", flush=True)
                rec = {"engine": engine, "target_tokens": 4096, "tag": tag, "kind": kind, "error": str(e)}
            if "tag" not in rec:
                rec["tag"] = tag
            if "kind" not in rec:
                rec["kind"] = kind
            results["points"].append(rec)
            out_path.write_text(json.dumps(results, indent=1))
            time.sleep(1.0)

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
