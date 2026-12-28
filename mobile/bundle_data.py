"""Bundle all real Tesla T4 runs & metrics into mobile/www/bundled_data.js for offline-ready Gokul APK."""
import os, json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT_JS = os.path.join(ROOT, "mobile", "www", "bundled_data.js")

metrics = {}
mdir = os.path.join(DATA, "metrics")
if os.path.isdir(mdir):
    for fn in sorted(os.listdir(mdir)):
        if fn.endswith(".json"):
            try:
                metrics[fn[:-5]] = json.load(open(os.path.join(mdir, fn), encoding="utf-8"))
            except Exception:
                pass

runs = []

# 1. Include Exp 3 real Qwen3-0.6B s^3 LoRA GRPO traces first (highest priority!)
tdir = os.path.join(DATA, "traces")
priority_traces = [
    ("trace_qwen3_s3_n4.json", "s³ Qwen3-0.6B LoRA (After RL · N=4)"),
    ("trace_qwen3_s3_n6.json", "s³ Qwen3-0.6B LoRA (Zero-Shot N=6)"),
    ("trace_qwen3_base_n4.json", "Base Qwen3-0.6B (Before RL · N=4)"),
]
for fn, title in priority_traces:
    fp = os.path.join(tdir, fn)
    if os.path.isfile(fp):
        d = json.load(open(fp, encoding="utf-8"))
        d["id"] = fn[:-5]
        d["title"] = title
        runs.append(d)

# 2. Include live saved Gokul Qwen3-0.6B NDJSON runs from data/runs/
rdir = os.path.join(DATA, "runs")
if os.path.isdir(rdir):
    for rid in sorted(os.listdir(rdir), reverse=True):
        mp = os.path.join(rdir, rid, "meta.json")
        lp = os.path.join(rdir, rid, "events.ndjson")
        if os.path.isfile(mp) and os.path.isfile(lp):
            meta = json.load(open(mp, encoding="utf-8"))
            evs = [json.loads(ln) for ln in open(lp, encoding="utf-8").read().splitlines() if ln.strip()]
            # Keep tokens lightweight for fast mobile loading
            slim_evs = [{k: v for k, v in e.items() if k != "tokens"} for e in evs]
            runs.append({
                "id": rid,
                "title": meta.get("title", rid),
                "solved": meta.get("solved"),
                "agents": meta.get("agents", []),
                "ndjson_events": slim_evs,
            })

# 3. Include Exp 2 (Gokul Hybrid WM+s^3) & Exp 1 (Maze Subconscious WM) traces
other_traces = [
    ("trace_gokul_hybrid_n4.json", "Gokul Hybrid WM + s³ Swarm (N=4)"),
    ("trace_gokul_hybrid_n6.json", "Gokul Hybrid WM + s³ Swarm (Zero-Shot N=6)"),
    ("trace_maze_subconscious.json", "Maze · Talkative Subconscious WM (T4)"),
]
for fn, title in other_traces:
    fp = os.path.join(tdir, fn)
    if os.path.isfile(fp):
        d = json.load(open(fp, encoding="utf-8"))
        d["id"] = fn[:-5]
        d["title"] = title
        runs.append(d)

t4_url = ""
t4_cfg = os.path.join(DATA, "t4_config.json")
if os.path.isfile(t4_cfg):
    t4_url = json.load(open(t4_cfg, encoding="utf-8")).get("t4_url", "")

payload = {"runs": runs, "metrics": metrics}
with open(OUT_JS, "w", encoding="utf-8") as f:
    f.write(f"window.GOKUL_DEFAULT_T4 = {json.dumps(t4_url)};\n")
    f.write("window.GOKUL_BUNDLED = ")
    json.dump(payload, f, ensure_ascii=False)
    f.write(";\n")

print(f"Bundled {len(runs)} runs + {len(metrics)} metric suites into {OUT_JS} ({os.path.getsize(OUT_JS)} bytes)")
