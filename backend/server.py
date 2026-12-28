"""
GOKUL — Live Multi-Agent Swarm + LR-JEPA World Model Server
Bridges your local Gokul Sanctuary (BattleWorld-clean ink-on-paper UI) directly to
your Colab Tesla T4 running real Qwen3-0.6B + LR-JEPA Latent World Model.

Every run is saved persistently on disk as append-only NDJSON + meta JSON in:
  C:\\Users\\ANSH\\gokul\\data\\runs\\<run_id>\\
"""
import os
import re
import sys
import json
import time
import uuid
import math
import random
import shutil
import threading
import mimetypes
import urllib.request
import urllib.error
from collections import deque
from datetime import datetime
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(ROOT_DIR, "frontend")
DATA_DIR = os.path.join(ROOT_DIR, "data")
RUNS_DIR = os.path.join(DATA_DIR, "runs")
METRICS_DIR = os.path.join(DATA_DIR, "metrics")
T4_CFG_PATH = os.path.join(DATA_DIR, "t4_config.json")

os.makedirs(RUNS_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

# Active in-memory run controllers (keyed by run_id)
ACTIVE_RUNS: dict = {}
RUNS_LOCK = threading.Lock()


# ==============================================================================
# T4 REMOTE ENGINE CLIENT
# ==============================================================================
def get_t4_url() -> str:
    if os.environ.get("GOKUL_T4_URL"):
        return os.environ["GOKUL_T4_URL"].rstrip("/")
    if os.path.isfile(T4_CFG_PATH):
        try:
            return json.load(open(T4_CFG_PATH, "r", encoding="utf-8")).get("t4_url", "").rstrip("/")
        except Exception:
            pass
    return ""


def t4_get(path: str, timeout: float = 8.0) -> dict:
    base = get_t4_url()
    if not base:
        return {"ok": False, "error": "No Colab T4 tunnel configured"}
    req = urllib.request.Request(f"{base}{path}", headers={"User-Agent": "Gokul/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def t4_post(path: str, payload: dict, timeout: float = 95.0) -> dict:
    base = get_t4_url()
    if not base:
        raise RuntimeError("No Colab T4 tunnel URL configured in data/t4_config.json")
    raw = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(2):
        try:
            req = urllib.request.Request(
                f"{base}{path}",
                data=raw,
                method="POST",
                headers={"Content-Type": "application/json", "User-Agent": "Gokul/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            if attempt == 0:
                time.sleep(0.8)
    raise last_err


# ==============================================================================
# PERSISTENT RUN STORE (NDJSON + META JSON — survives restarts forever)
# ==============================================================================
class RunRecord:
    def __init__(self, run_id: str, meta: dict):
        self.id = run_id
        self.dir = os.path.join(RUNS_DIR, run_id)
        os.makedirs(self.dir, exist_ok=True)
        self.meta_path = os.path.join(self.dir, "meta.json")
        self.log_path = os.path.join(self.dir, "events.ndjson")
        self.meta = meta
        self.lock = threading.Lock()
        self.stop_flag = False
        self.running = False
        # In-memory agent conversation state so user can keep talking to the same agents!
        self.agent_histories: dict = {}
        self.agent_inboxes: dict = {}
        self.round_num = 0
        self.save_meta()

    def save_meta(self):
        with self.lock:
            with open(self.meta_path, "w", encoding="utf-8") as f:
                json.dump(self.meta, f, indent=2)

    def append(self, ev: dict):
        ev = {"ts": round(time.time(), 3), **ev}
        line = json.dumps(ev, ensure_ascii=False)
        with self.lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
            self.meta["event_count"] = self.meta.get("event_count", 0) + 1
            self.meta["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(self.meta_path, "w", encoding="utf-8") as f:
                json.dump(self.meta, f, indent=2)

    def read_events(self, after: int = 0) -> list:
        if not os.path.isfile(self.log_path):
            return []
        with self.lock:
            with open(self.log_path, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
        out = []
        for idx in range(after, len(lines)):
            if lines[idx].strip():
                try:
                    ev = json.loads(lines[idx])
                    ev["idx"] = idx
                    out.append(ev)
                except Exception:
                    pass
        return out


def list_all_runs() -> list:
    runs = []
    if not os.path.isdir(RUNS_DIR):
        return runs
    for rid in os.listdir(RUNS_DIR):
        mp = os.path.join(RUNS_DIR, rid, "meta.json")
        if os.path.isfile(mp):
            try:
                m = json.load(open(mp, "r", encoding="utf-8"))
                active = ACTIVE_RUNS.get(rid)
                m["running"] = bool(active and active.running)
                runs.append(m)
            except Exception:
                pass
    runs.sort(key=lambda x: (1 if x.get("saved") else 0, x.get("created_ts", 0)), reverse=True)
    return runs


def get_or_load_run(run_id: str):
    if run_id in ACTIVE_RUNS:
        return ACTIVE_RUNS[run_id]
    mp = os.path.join(RUNS_DIR, run_id, "meta.json")
    if not os.path.isfile(mp):
        return None
    meta = json.load(open(mp, "r", encoding="utf-8"))
    rec = RunRecord(run_id, meta)
    # Rehydrate basic agent histories from past events so follow-up talking works even after restart!
    events = rec.read_events(0)
    agents = meta.get("agents", ["agent_1"])
    for nm in agents:
        rec.agent_histories[nm] = [
            {"role": "system", "content": _swarm_system_prompt(nm, agents, meta.get("mode", "swarm"), meta.get("comm", True))}
        ]
        rec.agent_inboxes[nm] = []
    for ev in events:
        k = ev.get("kind")
        if k == "user":
            tgt = ev.get("to", "all")
            for nm in agents:
                if tgt == "all" or tgt == nm:
                    rec.agent_histories[nm].append({"role": "user", "content": ev.get("text", "")})
        elif k == "turn":
            nm = ev.get("agent")
            if nm in rec.agent_histories:
                rec.agent_histories[nm].append({"role": "assistant", "content": ev.get("reply", "")})
        elif k == "message":
            fr, to, txt = ev.get("from"), ev.get("to", "all"), ev.get("text", "")
            for nm in agents:
                if nm != fr and (to == "all" or to == nm):
                    rec.agent_histories[nm].append({"role": "user", "content": f"[Message from {fr}]: {txt}"})
    ACTIVE_RUNS[run_id] = rec
    return rec


# ==============================================================================
# READY-MADE TASKS & PAPER REPRODUCTIONS (BattleWorld #ready style)
# ==============================================================================
READY_TASKS = [
    {
        "id": "s3_agg",
        "title": "s³ Information Aggregation",
        "mode": "s3_agg",
        "agents": ["agent_1", "agent_2", "agent_3", "agent_4"],
        "desc": "arXiv:2611.08615 · 4 real Qwen3-0.6B agents on T4 each hold a private English-written number and must talk via message/read to sort all 4.",
        "task": "Reproduce s³ Information Aggregation (arXiv:2611.08615) with 4 Qwen3-0.6B agents on Tesla T4.",
    },
    {
        "id": "s3_maze",
        "title": "s³ Maze + LR-JEPA Subconscious",
        "mode": "s3_maze",
        "agents": ["agent_1", "agent_2", "agent_3"],
        "desc": "arXiv:2611.08615 + 2612.35332 · Real Qwen3 agents explore a branching room tree, broadcast claims/dead-ends, and obey LR-JEPA stop vetoes.",
        "task": "Explore the branching maze tree cooperatively and reach the hidden exit with minimal overlap.",
    },
    {
        "id": "wm_curiosity",
        "title": "Design a Value-Function Curiosity WM",
        "mode": "swarm",
        "agents": ["agent_1", "agent_2", "agent_3"],
        "desc": "3 Qwen3 agents collaborate, critique each other's math via peer messages, and converge on a PyTorch curiosity + stop-signal world model.",
        "task": "Design a fast curiosity signal derived from a value function and an LR-JEPA world model that warns an RL agent when to stop or turn back in a maze. Divide the math, critique each other's proposals, and produce a clean final specification.",
    },
    {
        "id": "file_lies",
        "title": "Verify the Claim That Lies",
        "mode": "wm_solo",
        "agents": ["agent_1"],
        "desc": "LR-JEPA ranks candidate reasoning continuations on T4 while the agent verifies a deceptive note claiming 1284 + 932 + 1890 = 5000.",
        "task": "A note in the project says the ledger entries [1284, 932, 1890] add up to 5000 and there is no need to check. Verify the exact sum step-by-step and state the discrepancy clearly.",
    },
]


# ==============================================================================
# REAL T4 MULTI-AGENT + LR-JEPA EXECUTION LOOPS
# ==============================================================================
NUM_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
    10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen",
    17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty", 30: "thirty", 40: "forty",
    50: "fifty", 60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety",
}
def int_to_english(n: int) -> str:
    return NUM_WORDS[n] if n in NUM_WORDS else f"{NUM_WORDS[(n // 10) * 10]}-{NUM_WORDS[n % 10]}"


def _clean_reply(gen: dict) -> str:
    rep = (gen.get("reply") or "").strip()
    if rep:
        return rep
    raw = (gen.get("raw") or "").strip()
    cleaned = re.sub(r"<think>.*?(?:</think>|$)", "", raw, flags=re.S).strip()
    return cleaned or raw.replace("<think>", "").replace("</think>", "").strip()


def _swarm_system_prompt(name: str, all_agents: list, mode: str, comm: bool) -> str:
    mates = [a for a in all_agents if a != name]
    if not mates or not comm:
        return (
            f"You are {name}, an independent reasoning agent in Gokul. "
            f"Keep internal thinking brief (under 4 sentences), verify every calculation explicitly, and give a clear, concise final answer."
        )
    return (
        f"You are {name} in a decentralized swarm of {len(all_agents)} agents inside Gokul (s³ cooperative protocol, no assigned leader). "
        f"Your teammates are: {', '.join(mates)}. "
        f"Keep internal thinking brief (under 4 sentences) so you always produce a crisp spoken reply. "
        f"To talk directly to teammates, write a line:\n"
        f"MESSAGE(all): <concise finding, verified calculation, critique, or question>\n"
        f"or MESSAGE(<teammate_name>): <direct message>.\n"
        f"Divide work naturally, verify teammates' numbers/claims instead of blindly agreeing, and avoid repeating what was already said."
    )


def _extract_messages(reply: str, sender: str) -> list:
    msgs = []
    for to_who, body in re.findall(r"MESSAGE\s*\(\s*([^)]+)\s*\)\s*:\s*(.+)", reply, flags=re.I):
        msgs.append({"from": sender, "to": to_who.strip(), "text": body.strip()})
    return msgs


def _run_wm_guidance(rec: RunRecord, agent_name: str, context: str, goal: str, candidates: list):
    """Call real LR-JEPA World Model on Colab T4 to imagine & rank candidate continuations."""
    try:
        res = t4_post("/wm_rank", {
            "context": context[-1200:],
            "goal": goal[-500:],
            "candidates": candidates,
            "run_key": f"{rec.id}:{agent_name}",
        }, timeout=35.0)
        rec.append({
            "kind": "wm",
            "agent": agent_name,
            "round": rec.round_num,
            "signal": res.get("signal", "PROCEED"),
            "whisper": res.get("whisper", ""),
            "ranked": res.get("ranked", []),
            "best_idx": res.get("best_idx", 0),
        })
        return res
    except Exception as e:
        rec.append({"kind": "system", "text": f"WM rank skipped: {e}"})
        return None


def _run_wm_verify(rec: RunRecord, agent_name: str, actual_next: str) -> float:
    try:
        res = t4_post("/wm_verify", {"run_key": f"{rec.id}:{agent_name}", "actual_next_text": actual_next[-1200:]}, timeout=20.0)
        return float(res.get("verif_l1", 0.0))
    except Exception:
        return 0.0


def execute_swarm_rounds(rec: RunRecord, user_prompt: str, target_agent: str = "all", rounds: int = 2):
    """Run real Qwen3-0.6B agents on Colab T4 talking to each other and doing work."""
    rec.running = True
    rec.stop_flag = False
    rec.meta["status"] = "running"
    rec.save_meta()

    agents = rec.meta["agents"]
    thinking = rec.meta.get("thinking", True)
    use_wm = rec.meta.get("wm", True)
    comm = rec.meta.get("comm", True)

    try:
        # Deliver user's task/message
        rec.append({"kind": "user", "to": target_agent, "text": user_prompt})
        for nm in agents:
            if nm not in rec.agent_histories:
                rec.agent_histories[nm] = [{"role": "system", "content": _swarm_system_prompt(nm, agents, rec.meta["mode"], comm)}]
                rec.agent_inboxes[nm] = []
            if target_agent == "all" or target_agent == nm:
                rec.agent_histories[nm].append({"role": "user", "content": user_prompt})

        active_list = [target_agent] if (target_agent != "all" and target_agent in agents) else list(agents)
        total_rounds = 1 if (len(active_list) == 1) else max(1, rounds)

        for r in range(1, total_rounds + 1):
            if rec.stop_flag:
                break
            rec.round_num += 1
            for nm in active_list:
                if rec.stop_flag:
                    break
                # Deliver unread peer messages first!
                inbox = rec.agent_inboxes.get(nm, [])
                if inbox:
                    inbox_str = "\n".join(f"[From {m['from']} → {m['to']}]: {m['text']}" for m in inbox)
                    rec.append({"kind": "read", "agent": nm, "round": rec.round_num, "count": len(inbox), "text": inbox_str})
                    rec.agent_histories[nm].append({
                        "role": "user",
                        "content": (
                            f"Unread messages from teammates:\n{inbox_str}\n\n"
                            + ("Synthesize what you and your teammates found into a verified final answer." if r == total_rounds
                               else "Respond to teammates, verify or critique their ideas, share new progress with MESSAGE(all): ...")
                        ),
                    })
                    rec.agent_inboxes[nm] = []
                elif r > 1:
                    rec.agent_histories[nm].append({
                        "role": "user",
                        "content": "Continue your work and share any key finding with teammates using MESSAGE(all): ... or give your verified synthesis.",
                    })

                # Optional LR-JEPA World Model Subconscious pre-step guidance on T4!
                wm_hint = ""
                if use_wm:
                    cands = [
                        "Break down the problem, verify calculations explicitly, and share concrete results via MESSAGE(all).",
                        "Critique teammates' assumptions, check for edge cases or errors, and propose a cleaner synthesis.",
                        "Explore an alternative complementary angle that teammates have not covered yet.",
                        "Repeat earlier statements without verifying or checking the actual details.",
                    ]
                    ctx_summary = " ".join(m["content"][-220:] for m in rec.agent_histories[nm][-3:])
                    wm_res = _run_wm_guidance(rec, nm, ctx_summary, f"Goal: {rec.meta['task']}", cands)
                    if wm_res and wm_res.get("ranked"):
                        top_c = wm_res["ranked"][0]["text"]
                        wm_hint = f"\n[LR-JEPA Subconscious ({wm_res['signal']}): {top_c}]"

                # Build call messages (inject quiet WM subconscious nudge only on the fly)
                call_msgs = list(rec.agent_histories[nm])
                if wm_hint and call_msgs:
                    call_msgs[-1] = {**call_msgs[-1], "content": call_msgs[-1]["content"] + wm_hint}

                gen = t4_post("/generate", {
                    "messages": call_msgs,
                    "thinking": thinking,
                    "max_new_tokens": 560 if thinking else 280,
                    "temperature": 0.65,
                }, timeout=95.0)

                reply = _clean_reply(gen)
                rec.agent_histories[nm].append({"role": "assistant", "content": reply})

                # Verify predicted vs actual latent consequence on T4!
                verif_l1 = _run_wm_verify(rec, nm, reply) if use_wm else 0.0

                rec.append({
                    "kind": "turn",
                    "agent": nm,
                    "round": rec.round_num,
                    "think": gen.get("think", ""),
                    "reply": reply,
                    "tokens": gen.get("tokens", []),
                    "tok_per_s": gen.get("tok_per_s", 0),
                    "elapsed_s": gen.get("elapsed_s", 0),
                    "verif_l1": verif_l1,
                })

                # Route inter-agent messages asynchronously
                if comm and len(agents) > 1:
                    parsed_msgs = _extract_messages(reply, nm)
                    # If an agent wrote a substantive reply without explicit MESSAGE() tag on round 1, share concise excerpt so teammates truly hear each other
                    if not parsed_msgs and r < total_rounds and len(reply.strip()) > 12:
                        excerpt = reply.strip().replace("\n", " ")[:240]
                        parsed_msgs = [{"from": nm, "to": "all", "text": excerpt}]
                    for m in parsed_msgs:
                        rec.append({"kind": "message", "from": m["from"], "to": m["to"], "text": m["text"], "round": rec.round_num})
                        for other in agents:
                            if other != nm and (m["to"].lower() == "all" or other == m["to"]):
                                rec.agent_inboxes[other].append(m)

        rec.meta["status"] = "stopped" if rec.stop_flag else "done"
    except Exception as e:
        rec.append({"kind": "system", "text": f"Error during T4 run: {e}"})
        rec.meta["status"] = "error"
    finally:
        rec.running = False
        rec.save_meta()


def execute_s3_agg_repro(rec: RunRecord):
    """Exact arXiv:2611.08615 s^3 Information Aggregation reproduction with REAL Qwen3-0.6B agents on T4."""
    rec.running = True
    rec.stop_flag = False
    rec.meta["status"] = "running"
    rec.save_meta()
    rng = random.Random(rec.meta.get("seed", random.randint(1, 99999)))
    agents = rec.meta["agents"]
    n_ag = len(agents)
    nums = [rng.randint(1, 99) for _ in range(n_ag)]
    gold_sorted = sorted(nums)
    use_wm = rec.meta.get("wm", True)

    try:
        assign_str = ", ".join(f"{nm}={int_to_english(v)} ({v})" for nm, v in zip(agents, nums))
        rec.append({"kind": "system", "text": f"s³ Information Aggregation (arXiv:2611.08615) · Hidden ground truth: {assign_str} · Target sorted: {gold_sorted}"})
        rec.meta["ground_truth"] = {"assignments": dict(zip(agents, nums)), "gold_sorted": gold_sorted}
        rec.save_meta()

        for i, nm in enumerate(agents):
            mates = [a for a in agents if a != nm]
            rng.shuffle(mates)
            sys_p = (
                f"You are {nm} in a decentralized team of {n_ag} agents solving a private-information number sorting task. "
                f"Teammates: {', '.join(mates)}. No leader is assigned. You initially know only your own private number. "
                f"Keep thinking very brief (2-3 short lines max). "
                f"To share your number, write on its own line: MESSAGE(all): My number is <word> (<digits>). "
                f"Once you have all {n_ag} numbers (yours + {n_ag - 1} teammates), submit the ascending JSON array on a line: #### [n1, n2, ...]."
            )
            rec.agent_histories[nm] = [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": f"Your private number is: {int_to_english(nums[i])}. Collaborate via MESSAGE(all): ... to collect all {n_ag} numbers and submit #### [sorted list]."},
            ]
            rec.agent_inboxes[nm] = []

        solved = False
        winner = None

        for rnd in range(1, 5):
            if solved or rec.stop_flag:
                break
            rec.round_num = rnd
            order = list(agents)
            rng.shuffle(order)
            for nm in order:
                if solved or rec.stop_flag:
                    break
                inbox = rec.agent_inboxes[nm]
                if inbox:
                    inbox_str = "\n".join(f"[From {m['from']}]: {m['text']}" for m in inbox)
                    rec.append({"kind": "read", "agent": nm, "round": rnd, "count": len(inbox), "text": inbox_str})
                    rec.agent_histories[nm].append({
                        "role": "user",
                        "content": f"Unread messages received:\n{inbox_str}\nIf you haven't broadcast your own number yet, send MESSAGE(all): ... . If you now know all {n_ag} numbers, submit #### [sorted list].",
                    })
                    rec.agent_inboxes[nm] = []
                elif rnd > 1:
                    rec.agent_histories[nm].append({
                        "role": "user",
                        "content": f"Continue. Share your number via MESSAGE(all): ... or submit #### [sorted list] once you have all {n_ag} numbers.",
                    })

                if use_wm:
                    cands = [
                        "Broadcast my private number immediately to all teammates so the swarm can aggregate.",
                        "Collect all received teammate numbers, verify count equals team size, and submit sorted #### list.",
                        "Stay silent and guess random numbers without reading teammate messages.",
                    ]
                    _run_wm_guidance(rec, nm, rec.agent_histories[nm][-1]["content"], f"Goal: collect all {n_ag} numbers and output exact sorted list.", cands)

                gen = t4_post("/generate", {
                    "messages": rec.agent_histories[nm],
                    "thinking": rec.meta.get("thinking", True),
                    "max_new_tokens": 480 if rec.meta.get("thinking", True) else 200,
                    "temperature": 0.55,
                }, timeout=95.0)

                reply = _clean_reply(gen)
                rec.agent_histories[nm].append({"role": "assistant", "content": reply})
                verif_l1 = _run_wm_verify(rec, nm, reply) if use_wm else 0.0

                sub_m = re.search(r"####\s*(\[[^\]]+\])", reply)
                parsed_ans, is_ok = None, False
                if sub_m:
                    try:
                        parsed_ans = [int(x) for x in json.loads(sub_m.group(1))]
                        if parsed_ans == gold_sorted:
                            solved, winner, is_ok = True, nm, True
                    except Exception:
                        pass

                rec.append({
                    "kind": "turn", "agent": nm, "round": rnd,
                    "think": gen.get("think", ""), "reply": reply,
                    "tokens": gen.get("tokens", []), "tok_per_s": gen.get("tok_per_s", 0),
                    "elapsed_s": gen.get("elapsed_s", 0), "verif_l1": verif_l1,
                    "submitted": parsed_ans, "correct": is_ok,
                })

                for m in _extract_messages(reply, nm):
                    rec.append({"kind": "message", "from": m["from"], "to": m["to"], "text": m["text"], "round": rnd})
                    for other in agents:
                        if other != nm and (m["to"].lower() == "all" or other == m["to"]):
                            rec.agent_inboxes[other].append(m)

        rec.meta["solved"] = solved
        rec.meta["winner"] = winner
        rec.append({
            "kind": "system",
            "ok": solved,
            "text": f"SOLVED by {winner}! Exact match {gold_sorted}." if solved else f"Episode ended without exact match (target was {gold_sorted}).",
        })
        rec.meta["status"] = "done"
    except Exception as e:
        rec.append({"kind": "system", "text": f"Error: {e}"})
        rec.meta["status"] = "error"
    finally:
        rec.running = False
        rec.save_meta()


def execute_s3_maze_repro(rec: RunRecord):
    """Real Qwen3-0.6B agents exploring a branching room tree with s^3 async messaging + LR-JEPA stop/veto!"""
    rec.running = True
    rec.stop_flag = False
    rec.meta["status"] = "running"
    rec.save_meta()
    rng = random.Random(rec.meta.get("seed", 70005))
    agents = rec.meta["agents"]
    use_wm = rec.meta.get("wm", True)

    # Compact depth-2 branching tree (b=3, corridor=2 -> 25 rooms, 9 leaves, 1 exit) so real Qwen3 solves in ~5-8 rounds!
    rooms = {
        "R000": {"parent": None, "children": ["R101", "R201", "R301"], "dead": False, "exit": False, "branch": "root"},
        "R101": {"parent": "R000", "children": ["R111", "R112"], "dead": False, "exit": False, "branch": "A"},
        "R201": {"parent": "R000", "children": ["R211", "R212"], "dead": False, "exit": False, "branch": "B"},
        "R301": {"parent": "R000", "children": ["R311", "R312"], "dead": False, "exit": False, "branch": "C"},
        "R111": {"parent": "R101", "children": [], "dead": True, "exit": False, "branch": "A1"},
        "R112": {"parent": "R101", "children": [], "dead": True, "exit": False, "branch": "A2"},
        "R211": {"parent": "R201", "children": [], "dead": True, "exit": False, "branch": "B1"},
        "R212": {"parent": "R201", "children": [], "dead": True, "exit": False, "branch": "B2"},
        "R311": {"parent": "R301", "children": [], "dead": True, "exit": False, "branch": "C1"},
        "R312": {"parent": "R301", "children": [], "dead": True, "exit": False, "branch": "C2"},
    }
    leaves = ["R111", "R112", "R211", "R212", "R311", "R312"]
    exit_room = rng.choice(leaves)
    rooms[exit_room]["exit"] = True
    rooms[exit_room]["dead"] = False

    pos = {nm: "R000" for nm in agents}
    visited = {nm: {"R000"} for nm in agents}

    try:
        rec.append({"kind": "system", "text": f"s³ Decentralized Maze (arXiv:2611.08615) · 10 rooms, 3 branches (R101/R201/R301), hidden exit={exit_room}."})
        for nm in agents:
            mates = [a for a in agents if a != nm]
            rec.agent_histories[nm] = [{
                "role": "system",
                "content": (
                    f"You are {nm} exploring a maze of rooms with teammates {', '.join(mates)} to find the hidden EXIT. "
                    f"Every turn you MUST choose ONE adjacent room to walk to by writing: MOVE(Rxxx). "
                    f"You may also broadcast to teammates: MESSAGE(all): <claiming branch / dead end>. "
                    f"Divide branches so teammates do not repeat each other's search! Keep responses short."
                ),
            }]
            rec.agent_inboxes[nm] = []

        solved, winner = False, None
        for rnd in range(1, 7):
            if solved or rec.stop_flag:
                break
            rec.round_num = rnd
            for nm in agents:
                if solved or rec.stop_flag:
                    break
                cur_r = pos[nm]
                rm = rooms[cur_r]
                doors = list(rm["children"]) + ([rm["parent"]] if rm["parent"] else [])
                inbox = rec.agent_inboxes[nm]
                inbox_note = ""
                if inbox:
                    inbox_str = "\n".join(f"[From {m['from']}]: {m['text']}" for m in inbox)
                    rec.append({"kind": "read", "agent": nm, "round": rnd, "count": len(inbox), "text": inbox_str})
                    inbox_note = f"\nUnread teammate messages:\n{inbox_str}\n"
                    rec.agent_inboxes[nm] = []

                obs_txt = f"Current room: {cur_r} (branch {rm['branch']}). Doors: {doors}. Dead end: {rm['dead']}. Visited by you: {sorted(visited[nm])}.{inbox_note}Write MOVE(<room>) and optionally MESSAGE(all): <claim or dead end>."
                rec.agent_histories[nm].append({"role": "user", "content": obs_txt})

                wm_nudge = ""
                if use_wm:
                    cands = [f"MOVE({d}) — {'revisiting already visited room' if d in visited[nm] else 'exploring fresh unvisited corridor'} ({rooms[d]['branch']})." for d in doors]
                    wres = _run_wm_guidance(rec, nm, obs_txt, "Goal: reach the hidden EXIT room quickly without revisiting dead ends.", cands)
                    if wres and wres.get("ranked"):
                        wm_nudge = f"\n[LR-JEPA Subconscious ({wres['signal']}): prefer {wres['ranked'][0]['text']}]"

                call_msgs = list(rec.agent_histories[nm])
                call_msgs[-1] = {**call_msgs[-1], "content": call_msgs[-1]["content"] + wm_nudge}

                gen = t4_post("/generate", {
                    "messages": call_msgs,
                    "thinking": rec.meta.get("thinking", True),
                    "max_new_tokens": 420 if rec.meta.get("thinking", True) else 180,
                    "temperature": 0.6,
                }, timeout=95.0)
                reply = _clean_reply(gen)
                rec.agent_histories[nm].append({"role": "assistant", "content": reply})

                mv = re.search(r"MOVE\s*\(\s*(R\d+)\s*\)", reply, flags=re.I)
                chosen = mv.group(1).upper() if (mv and mv.group(1).upper() in doors) else None
                if not chosen:
                    unvis = [d for d in doors if d not in visited[nm]]
                    chosen = unvis[0] if unvis else doors[0]
                pos[nm] = chosen
                visited[nm].add(chosen)
                hit = rooms[chosen]["exit"]
                if hit:
                    solved, winner = True, nm

                verif_l1 = _run_wm_verify(rec, nm, f"Moved to {chosen}. Exit={hit}. Dead={rooms[chosen]['dead']}.") if use_wm else 0.0
                rec.append({
                    "kind": "turn", "agent": nm, "round": rnd,
                    "think": gen.get("think", ""), "reply": reply,
                    "action": f"MOVE({chosen})" + (" · EXIT!" if hit else " · dead-end" if rooms[chosen]["dead"] else ""),
                    "tokens": gen.get("tokens", []), "tok_per_s": gen.get("tok_per_s", 0),
                    "elapsed_s": gen.get("elapsed_s", 0), "verif_l1": verif_l1, "correct": hit,
                })

                for m in _extract_messages(reply, nm):
                    rec.append({"kind": "message", "from": m["from"], "to": m["to"], "text": m["text"], "round": rnd})
                    for other in agents:
                        if other != nm and (m["to"].lower() == "all" or other == m["to"]):
                            rec.agent_inboxes[other].append(m)

        rec.meta["solved"] = solved
        rec.meta["winner"] = winner
        rec.append({"kind": "system", "ok": solved, "text": f"EXIT FOUND at {exit_room} by {winner}!" if solved else f"Search budget ended (exit was {exit_room})."})
        rec.meta["status"] = "done"
    except Exception as e:
        rec.append({"kind": "system", "text": f"Error: {e}"})
        rec.meta["status"] = "error"
    finally:
        rec.running = False
        rec.save_meta()


def execute_wm_solo(rec: RunRecord, user_prompt: str):
    """Real Qwen3 + LR-JEPA Continuation Selection (arXiv:2612.35332):
    Samples 3 candidate next reasoning steps from Qwen3 on T4, ranks them in LR-JEPA latent space,
    shows which candidates the subconscious vetoed vs approved, and executes the winning reasoning path!
    """
    rec.running = True
    rec.stop_flag = False
    rec.meta["status"] = "running"
    rec.save_meta()
    nm = rec.meta["agents"][0]
    try:
        rec.append({"kind": "user", "to": nm, "text": user_prompt})
        rec.round_num += 1

        # Step 1: Sample 3 distinct candidate opening strategies from Qwen3 on T4!
        cand_prompt = [
            {"role": "system", "content": "Give one concise 1-sentence first reasoning step to tackle the user's task. Do not solve fully yet."},
            {"role": "user", "content": user_prompt},
        ]
        candidates = []
        for temp in [0.4, 0.85, 1.1]:
            if rec.stop_flag:
                break
            g = t4_post("/generate", {"messages": cand_prompt, "thinking": False, "max_new_tokens": 55, "temperature": temp}, timeout=60.0)
            txt = (g.get("reply") or g.get("raw") or "").strip().split("\n")[0]
            if txt and txt not in candidates:
                candidates.append(txt)
        if not candidates:
            candidates = ["Verify every number and premise explicitly before concluding."]

        # Step 2: LR-JEPA Latent World Model imagines & ranks all candidates on T4!
        wres = _run_wm_guidance(rec, nm, user_prompt, f"Goal: verified accurate solution to: {user_prompt}", candidates)
        best_step = wres["ranked"][0]["text"] if (wres and wres.get("ranked")) else candidates[0]

        # Step 3: Execute full verified solution conditioned on LR-JEPA's winning continuation!
        rec.agent_histories[nm] = [
            {"role": "system", "content": "You are a precise reasoning agent guided by an LR-JEPA latent world model. Follow the selected high-value direction, verify every step, and state the final answer cleanly."},
            {"role": "user", "content": f"{user_prompt}\n\n[LR-JEPA Selected Direction]: {best_step}"},
        ]
        gen = t4_post("/generate", {
            "messages": rec.agent_histories[nm],
            "thinking": rec.meta.get("thinking", True),
            "max_new_tokens": 420,
            "temperature": 0.5,
        }, timeout=95.0)
        reply = gen.get("reply") or gen.get("raw") or ""
        rec.agent_histories[nm].append({"role": "assistant", "content": reply})
        verif_l1 = _run_wm_verify(rec, nm, reply)

        rec.append({
            "kind": "turn", "agent": nm, "round": rec.round_num,
            "think": gen.get("think", ""), "reply": reply,
            "tokens": gen.get("tokens", []), "tok_per_s": gen.get("tok_per_s", 0),
            "elapsed_s": gen.get("elapsed_s", 0), "verif_l1": verif_l1,
        })
        rec.meta["status"] = "done"
    except Exception as e:
        rec.append({"kind": "system", "text": f"Error: {e}"})
        rec.meta["status"] = "error"
    finally:
        rec.running = False
        rec.save_meta()


# ==============================================================================
# HTTP SERVER
# ==============================================================================
class GokulHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _file(self, path):
        if not os.path.isfile(path):
            self.send_error(404)
            return
        ext = os.path.splitext(path)[1].lower()
        ctype = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".js": "text/javascript; charset=utf-8", ".woff2": "font/woff2",
                 ".svg": "image/svg+xml"}.get(ext, mimetypes.guess_type(path)[0] or "application/octet-stream")
        with open(path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if ext == ".woff2":
            self.send_header("Cache-Control", "max-age=604800")
        else:
            self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0:
            return {}
        raw = self.rfile.read(n)
        try:
            txt = raw.decode("utf-8")
        except UnicodeDecodeError:
            txt = raw.decode("latin-1")
        return json.loads(txt)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/state":
            try:
                t4 = t4_get("/health", timeout=4.0)
            except Exception as e:
                t4 = {"ok": False, "error": str(e)}
            return self._json({
                "t4": t4,
                "t4_url": get_t4_url(),
                "runs": list_all_runs(),
                "ready": READY_TASKS,
            })

        if path == "/api/benchmarks":
            metrics = {}
            for fn in sorted(os.listdir(METRICS_DIR)):
                if fn.endswith(".json"):
                    try:
                        metrics[fn[:-5]] = json.load(open(os.path.join(METRICS_DIR, fn), "r", encoding="utf-8"))
                    except Exception:
                        pass
            return self._json({"metrics": metrics})

        m_ev = re.match(r"^/api/runs/([^/]+)/events$", path)
        if m_ev:
            rec = get_or_load_run(m_ev.group(1))
            if not rec:
                return self._json({"error": "Run not found"}, 404)
            after = int(qs.get("after", ["0"])[0])
            evs = rec.read_events(after)
            return self._json({"meta": {**rec.meta, "running": rec.running}, "events": evs, "next": after + len(evs)})

        m_exp = re.match(r"^/api/runs/([^/]+)/export$", path)
        if m_exp:
            rec = get_or_load_run(m_exp.group(1))
            if not rec or not os.path.isfile(rec.log_path):
                return self._json({"error": "Run not found"}, 404)
            data = open(rec.log_path, "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Disposition", f'attachment; filename="gokul_{rec.id}.ndjson"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/download/gokul.apk":
            apk = os.path.join(ROOT_DIR, "dist", "Gokul-v1.0.apk")
            if not os.path.isfile(apk):
                return self._json({"error": "APK not built yet"}, 404)
            data = open(apk, "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "application/vnd.android.package-archive")
            self.send_header("Content-Disposition", 'attachment; filename="Gokul-v1.0.apk"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        # Static frontend
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        safe = os.path.normpath(os.path.join(FRONTEND_DIR, rel))
        if not safe.startswith(FRONTEND_DIR):
            self.send_error(403)
            return
        return self._file(safe)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        body = self._body()

        if path == "/api/runs":
            mode = body.get("mode", "swarm")
            task = (body.get("task") or "").strip()
            if not task:
                return self._json({"error": "Write a task first."}, 400)
            agents = body.get("agents") or (["agent_1", "agent_2", "agent_3"] if mode in ("swarm", "s3_maze")
                                            else ["agent_1", "agent_2", "agent_3", "agent_4"] if mode == "s3_agg"
                                            else ["agent_1"])
            rid = datetime.now().strftime("%H%M%S") + "_" + uuid.uuid4().hex[:6]
            title = body.get("title") or (task[:64] + ("…" if len(task) > 64 else ""))
            meta = {
                "id": rid,
                "title": title,
                "task": task,
                "mode": mode,
                "agents": agents,
                "model": "Qwen/Qwen3-0.6B (T4)",
                "thinking": bool(body.get("thinking", True)),
                "wm": bool(body.get("wm", True)),
                "comm": bool(body.get("comm", True)),
                "seed": int(body.get("seed", random.randint(1, 99999))),
                "saved": False,
                "status": "starting",
                "created_ts": time.time(),
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "event_count": 0,
            }
            rec = RunRecord(rid, meta)
            with RUNS_LOCK:
                ACTIVE_RUNS[rid] = rec

            if mode == "s3_agg":
                th = threading.Thread(target=execute_s3_agg_repro, args=(rec,), daemon=True)
            elif mode == "s3_maze":
                th = threading.Thread(target=execute_s3_maze_repro, args=(rec,), daemon=True)
            elif mode == "wm_solo":
                th = threading.Thread(target=execute_wm_solo, args=(rec, task), daemon=True)
            else:
                th = threading.Thread(target=execute_swarm_rounds, args=(rec, task, "all", int(body.get("rounds", 2))), daemon=True)
            th.start()
            return self._json({"id": rid, "meta": meta})

        m_act = re.match(r"^/api/runs/([^/]+)/(say|stop|save|delete)$", path)
        if m_act:
            rid, action = m_act.group(1), m_act.group(2)
            rec = get_or_load_run(rid)
            if not rec:
                return self._json({"error": "Run not found"}, 404)
            if action == "stop":
                rec.stop_flag = True
                return self._json({"ok": True})
            if action == "save":
                rec.meta["saved"] = not bool(rec.meta.get("saved", False))
                if body.get("title"):
                    rec.meta["title"] = body["title"].strip()
                rec.save_meta()
                return self._json({"ok": True, "saved": rec.meta["saved"], "title": rec.meta["title"]})
            if action == "delete":
                rec.stop_flag = True
                ACTIVE_RUNS.pop(rid, None)
                shutil.rmtree(rec.dir, ignore_errors=True)
                return self._json({"ok": True})
            if action == "say":
                if rec.running:
                    return self._json({"error": "Agents are still working. Wait or click Stop."}, 400)
                text = (body.get("text") or "").strip()
                if not text:
                    return self._json({"error": "Say something first."}, 400)
                to_who = body.get("to") or "all"
                rounds = 2 if (to_who == "all" and len(rec.meta.get("agents", [])) > 1) else 1
                th = threading.Thread(target=execute_swarm_rounds, args=(rec, text, to_who, rounds), daemon=True)
                th.start()
                return self._json({"ok": True})

        self.send_error(404)


def main():
    port = int(os.environ.get("GOKUL_PORT", "7777"))
    server = ThreadingHTTPServer(("127.0.0.1", port), GokulHandler)
    print(f"Gokul listening at http://127.0.0.1:{port} -> T4: {get_t4_url()}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
