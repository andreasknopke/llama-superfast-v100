import json
d = json.load(open("results.json"))
pts = [p for p in d["points"] if "error" not in p]
engines = ["vrd", "bwe_iq4_rf", "bwe_q4_rf", "bwe_q4_fmm_only"]
print("=== MAIN greedy")
for eng in engines:
    print("--", eng)
    for p in sorted([q for q in pts if q["engine"] == eng and not q.get("tag")], key=lambda q: q["prompt_tokens"]):
        t = p["timings"]; dn = t.get("draft_n", 0); da = t.get("draft_n_accepted", 0)
        pct = 100 * da / dn if dn else 0
        print("%7d pp=%7.1f tg=%6.1f nt=%s draft=%d/%d (%.0f%%) cache=%s" % (
            p["prompt_tokens"], t.get("prompt_per_second", 0), t.get("predicted_per_second", 0),
            t.get("predicted_n"), da, dn, pct, t.get("cache_n")))
print("=== SAMPLED")
for p in pts:
    if p.get("tag") == "sampled":
        t = p["timings"]
        print(p["engine"], p["prompt_tokens"], round(t.get("prompt_per_second", 0), 1),
              round(t.get("predicted_per_second", 0), 1), t.get("draft_n_accepted"), "/", t.get("draft_n"))
print("=== KINDS")
for p in sorted([q for q in pts if str(q.get("tag", "")).startswith("kind_")], key=lambda q: (q["engine"], q["kind"])):
    t = p["timings"]
    print(p["engine"], p["kind"], p["prompt_tokens"], round(t.get("prompt_per_second", 0), 1),
          round(t.get("predicted_per_second", 0), 1), "%s/%s" % (t.get("draft_n_accepted", 0), t.get("draft_n", 0)))
