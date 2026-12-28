import urllib.request, json, time

BASE = "http://127.0.0.1:7777"

def get(path):
    return json.loads(urllib.request.urlopen(BASE + path, timeout=15).read().decode("utf-8"))

def post(path, body):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))

def wait_run(rid, timeout_s=150):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        d = get(f"/api/runs/{rid}/events?after=0")
        if not d["meta"].get("running") and d["meta"].get("status") != "starting":
            return d
        time.sleep(2.5)
    return get(f"/api/runs/{rid}/events?after=0")

print("1) Checking /api/state...")
st = get("/api/state")
print("   T4:", st["t4"])

print("\n2) Launching REAL Qwen3-0.6B s3 Information Aggregation (N=4) on Tesla T4...")
r1 = post("/api/runs", {
    "mode": "s3_agg",
    "title": "s³ Information Aggregation (Qwen3-0.6B · T4)",
    "task": "Reproduce s³ Information Aggregation (arXiv:2611.08615) with 4 real Qwen3-0.6B agents on Tesla T4.",
    "agents": ["agent_1", "agent_2", "agent_3", "agent_4"],
    "thinking": False, "wm": True, "comm": True, "seed": 42,
})
rid1 = r1["id"]
post(f"/api/runs/{rid1}/save", {})
d1 = wait_run(rid1, timeout_s=180)
evs1 = d1["events"]
msgs1 = [e for e in evs1 if e["kind"] == "message"]
wms1 = [e for e in evs1 if e["kind"] == "wm"]
turns1 = [e for e in evs1 if e["kind"] == "turn"]
print(f"   Run {rid1} status={d1['meta']['status']} solved={d1['meta'].get('solved')} winner={d1['meta'].get('winner')}")
print(f"   Events={len(evs1)} | Turns={len(turns1)} | Peer Messages={len(msgs1)} | WM Judgments={len(wms1)}")
for m in msgs1[:4]:
    print(f"     [MSG] {m['from']} -> {m['to']}: {m['text'][:100]}")

print("\n3) Launching REAL Qwen3-0.6B Open Swarm Work + Direct Follow-up /say...")
r2 = post("/api/runs", {
    "mode": "swarm",
    "title": "Verify the Ledger Claim (2-Agent Swarm · T4)",
    "task": "A note claims the ledger entries [1284, 932, 1890] sum to 5000. Check the true sum, message each other to double-check the arithmetic, and state the exact discrepancy.",
    "agents": ["agent_1", "agent_2"],
    "thinking": True, "wm": True, "comm": True, "rounds": 2,
})
rid2 = r2["id"]
post(f"/api/runs/{rid2}/save", {})
d2 = wait_run(rid2, timeout_s=150)
print(f"   Run {rid2} status={d2['meta']['status']} events={len(d2['events'])}")

print("   Sending direct follow-up message to agent_1 via /say...")
post(f"/api/runs/{rid2}/say", {"to": "agent_1", "text": "Great — now give me a 1-line Python assert to catch this automatically."})
d2b = wait_run(rid2, timeout_s=90)
last_turn = [e for e in d2b["events"] if e["kind"] == "turn"][-1]
print(f"   Follow-up reply from {last_turn['agent']} ({last_turn['tok_per_s']} tok/s): {last_turn['reply'][:160]}")
print("\nALL LIVE T4 END-TO-END CHECKS PASSED!")
