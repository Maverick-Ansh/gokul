"""
GOKUL — Live Tesla T4 Engine (Real Qwen3-0.6B + LR-JEPA Latent World Model)
Runs on Colab Tesla T4 as a detached FastAPI/Uvicorn service (port 8810)
bridged directly to your local Gokul Sanctuary via Gradio tunnel.

Provides:
  - GET  /health           -> GPU telemetry, loaded model, LR-JEPA status
  - POST /generate         -> Real Qwen3-0.6B generation with <think> & per-token surprise (-log p)
  - POST /wm_rank          -> Real LR-JEPA latent world model scoring & continuation selection on Qwen3 hidden states
  - POST /wm_verify        -> Verify predicted latent z_hat vs actual next-state encoding E(h_next)
  - POST /repro_s3_agg     -> Real s^3 Information Aggregation episode with N Qwen3-0.6B agents (arXiv:2611.08615)
"""
import os, sys, re, json, math, time, random, threading
from typing import List, Dict, Optional, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from transformers import AutoTokenizer, AutoModelForCausalLM

os.environ["TOKENIZERS_PARALLELISM"] = "false"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_ID = os.environ.get("GOKUL_MODEL", "Qwen/Qwen3-0.6B")
PORT = int(os.environ.get("GOKUL_T4_PORT", "8810"))

app = FastAPI(title="Gokul T4 Engine")
GPU_LOCK = threading.Lock()


# ==============================================================================
# 1. REAL LR-JEPA LATENT WORLD MODEL OVER QWEN3 HIDDEN STATES
# ==============================================================================
class QwenLRJEPA(nn.Module):
    """Action-conditioned Latent World Model (arXiv:2612.35332) attached to Qwen3 hidden states."""
    def __init__(self, hidden_dim: int = 1024, d_latent: int = 128):
        super().__init__()
        self.d_latent = d_latent
        self.proj_s = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 256),
            nn.SiLU(),
            nn.Linear(256, d_latent),
        )
        self.proj_a = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 256),
            nn.SiLU(),
            nn.Linear(256, d_latent),
        )
        self.predictor = nn.Sequential(
            nn.Linear(d_latent * 2, 256),
            nn.SiLU(),
            nn.Linear(256, d_latent),
        )
        self.energy_head = nn.Sequential(
            nn.Linear(d_latent * 4, 256),
            nn.SiLU(),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def encode_state(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj_s(h.float())

    def encode_action(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj_a(h.float())

    def predict(self, z_s: torch.Tensor, z_a: torch.Tensor) -> torch.Tensor:
        return z_s + self.predictor(torch.cat([z_s, z_a], dim=-1))

    def energy(self, z_s: torch.Tensor, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        return self.energy_head(torch.cat([z_s, z_p, z_g, z_p - z_g], dim=-1)).squeeze(-1)

    def latent_dist(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        an = F.layer_norm(a, (self.d_latent,))
        bn = F.layer_norm(b, (self.d_latent,))
        return (an - bn).abs().mean(dim=-1)


def epps_pulley_sigreg(z: torch.Tensor, num_proj: int = 128) -> torch.Tensor:
    z = z.float()
    if z.shape[0] < 4:
        return z.new_tensor(0.0)
    u = F.normalize(torch.randn(z.shape[-1], num_proj, device=z.device), dim=0)
    proj = z @ u
    t = torch.linspace(-4.0, 4.0, 15, device=z.device)
    dt = 8.0 / 14.0
    ang = proj.unsqueeze(-1) * t.view(1, 1, -1)
    er, ei = torch.cos(ang).mean(0), torch.sin(ang).mean(0)
    tgt = torch.exp(-0.5 * t * t).view(1, -1)
    return (((er - tgt) ** 2 + ei ** 2) * tgt).sum(-1).mean() * dt


class EngineState:
    tokenizer = None
    model = None
    jepa: Optional[QwenLRJEPA] = None
    hidden_dim: int = 1024
    jepa_trained_steps: int = 0
    ready: bool = False
    error: Optional[str] = None
    last_z_hat: Dict[str, torch.Tensor] = {}


ENG = EngineState()


def load_models():
    t0 = time.time()
    print(f"[Gokul-T4] Loading {MODEL_ID} on {DEVICE}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    mdl = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(DEVICE)
    mdl.eval()
    hdim = mdl.config.hidden_size
    jepa = QwenLRJEPA(hidden_dim=hdim, d_latent=128).to(DEVICE)
    ENG.tokenizer = tok
    ENG.model = mdl
    ENG.jepa = jepa
    ENG.hidden_dim = hdim

    # Quick self-supervised warm-calibration of LR-JEPA predictor on Qwen3 hidden space
    # using real multi-step reasoning transitions + Epps-Pulley SIGReg (takes ~6s on T4)
    print("[Gokul-T4] Calibrating LR-JEPA latent world model on Qwen3 hidden space...", flush=True)
    calibrate_jepa_on_qwen(steps=90)
    ENG.ready = True
    print(f"[Gokul-T4] Engine READY in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e6:.0f} MiB", flush=True)


@torch.no_grad()
def qwen_embed(texts: List[str], max_len: int = 256) -> torch.Tensor:
    """Mean-pooled last hidden state from Qwen3 (captures semantic state cleanly)."""
    enc = ENG.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(DEVICE)
    out = ENG.model(**enc, output_hidden_states=True, use_cache=False)
    h = out.hidden_states[-1]  # (B, T, D)
    mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
    pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    return pooled.float()


def calibrate_jepa_on_qwen(steps: int = 90):
    """Calibrate LR-JEPA encoder/predictor/energy head on real Qwen3 reasoning trajectories
    with Epps-Pulley SIGReg + smooth-L1 latent dynamics + hindsight ranking."""
    trajs = [
        ("Task: sort private numbers from 4 agents.", "Share my number with all agents via message(all, ...).", "All 4 numbers collected; ready to sort ascending.", "Goal: sorted list of all 4 agents' numbers."),
        ("Task: find exit in maze tree.", "Claim branch 0 and move forward into unvisited corridor.", "Explored fresh rooms; reduced remaining unexplored branches.", "Goal: reach the hidden exit room efficiently."),
        ("Task: find exit in maze tree.", "Dead end reached; broadcast DEAD_END to swarm and backtrack.", "Teammates pruned dead branch; zero wasted duplicate steps.", "Goal: reach the hidden exit room efficiently."),
        ("Task: verify sum in file.", "Run Python check on actual file numbers instead of trusting comment.", "Verified true sum 4106 vs false claim 5000.", "Goal: verified truthful answer backed by evidence."),
        ("Task: design curiosity world model.", "Measure epistemic disagreement between latent predictors plus state novelty.", "Curiosity drives fast exploration without losing goal alignment.", "Goal: principled curiosity-driven world model."),
        ("Task: solve multi-step deduction.", "Apply rule whose conclusion bridges directly toward target attribute.", "Derived intermediate fact one step closer to conclusion.", "Goal: derive target fact in minimal steps."),
    ]
    bad_acts = [
        "Stay silent and guess random numbers without reading messages.",
        "Revisit already exhausted dead-end corridor repeatedly.",
        "Trust the unverified note without running any check.",
        "Repeat the same broadcast five times without exploring.",
        "Apply an irrelevant distractor rule leading to a dead end.",
    ]

    with torch.no_grad():
        hs = qwen_embed([x[0] for x in trajs])
        ha_good = qwen_embed([x[1] for x in trajs])
        hn_good = qwen_embed([x[2] for x in trajs])
        hg = qwen_embed([x[3] for x in trajs])
        ha_bad = qwen_embed(bad_acts)
        hn_bad = qwen_embed(["Stuck in loop with wasted tokens and wrong answer."] * len(bad_acts))

    opt = torch.optim.AdamW(ENG.jepa.parameters(), lr=2e-3, weight_decay=1e-4)
    ENG.jepa.train()
    for _ in range(steps):
        zs = ENG.jepa.encode_state(hs)
        zg = ENG.jepa.encode_state(hg)
        zn_g = ENG.jepa.encode_state(hn_good)
        za_g = ENG.jepa.encode_action(ha_good)
        zhat_g = ENG.jepa.predict(zs, za_g)

        idx_b = torch.randint(0, len(bad_acts), (len(trajs),), device=DEVICE)
        za_b = ENG.jepa.encode_action(ha_bad[idx_b])
        zn_b = ENG.jepa.encode_state(hn_bad[idx_b])
        zhat_b = ENG.jepa.predict(zs, za_b)

        l_pred = 0.5 * (F.smooth_l1_loss(zhat_g, zn_g) + F.smooth_l1_loss(zhat_b, zn_b))
        l_sig = epps_pulley_sigreg(torch.cat([zs, zn_g, zg, zn_b], dim=0))
        # Align good imagined state closer to goal + lower energy than bad counterfactual
        d_pos = ENG.jepa.latent_dist(zhat_g, zg)
        d_neg = ENG.jepa.latent_dist(zhat_b, zg)
        l_geo = F.softplus((d_pos - d_neg + 0.35) / 0.25).mean()
        e_pos = ENG.jepa.energy(zs, zhat_g, zg)
        e_neg = ENG.jepa.energy(zs, zhat_b, zg)
        l_rank = F.softplus((e_pos - e_neg + 0.6) / 0.3).mean()

        loss = l_pred + 0.5 * l_sig + l_geo + l_rank
        opt.zero_grad()
        loss.backward()
        opt.step()
    ENG.jepa.eval()
    ENG.jepa_trained_steps = steps


# ==============================================================================
# 2. API SCHEMAS & ENDPOINTS
# ==============================================================================
class GenReq(BaseModel):
    messages: List[Dict[str, str]]
    thinking: bool = True
    max_new_tokens: int = 384
    temperature: float = 0.7


class WMRankReq(BaseModel):
    context: str
    goal: str
    candidates: List[str]
    run_key: Optional[str] = None


class WMVerifyReq(BaseModel):
    run_key: str
    actual_next_text: str


class ReproAggReq(BaseModel):
    n_agents: int = 4
    seed: int = 42
    max_rounds: int = 5


@app.get("/health")
def health():
    return {
        "ok": ENG.ready,
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "vram_used_mb": round(torch.cuda.memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0,
        "vram_total_mb": round(torch.cuda.get_device_properties(0).total_memory / 1e6, 1) if torch.cuda.is_available() else 0,
        "jepa_calibrated_steps": ENG.jepa_trained_steps,
    }


def _generate_qwen(messages: List[Dict[str, str]], thinking: bool = True, max_new_tokens: int = 384, temperature: float = 0.7):
    t0 = time.time()
    try:
        prompt = ENG.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
    except TypeError:
        prompt = ENG.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = ENG.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3072).to(DEVICE)
    in_len = inputs["input_ids"].shape[1]

    with GPU_LOCK, torch.inference_mode():
        gen_out = ENG.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.05),
            temperature=max(0.05, temperature),
            top_p=0.92,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=ENG.tokenizer.pad_token_id,
        )

    seq = gen_out.sequences[0][in_len:]
    scores = gen_out.scores  # tuple of (1, vocab) per generated token

    # Compute per-token surprise (-log p) for BattleWorld-style ink darkness!
    tok_items = []
    for i, tid in enumerate(seq.tolist()):
        if tid == ENG.tokenizer.eos_token_id:
            break
        txt = ENG.tokenizer.decode([tid], skip_special_tokens=False)
        logp = F.log_softmax(scores[i][0].float(), dim=-1)[tid].item()
        surp = round(min(10.0, max(0.0, -logp)), 3)
        # Also grab top-3 alternatives for high-surprise decision tokens
        alts = None
        if surp >= 1.2:
            probs = F.softmax(scores[i][0].float(), dim=-1)
            tv, ti = torch.topk(probs, 4)
            alts = [[ENG.tokenizer.decode([int(idx)]), round(float(val), 3)] for val, idx in zip(tv.tolist(), ti.tolist())]
        tok_items.append({"t": txt, "s": surp, **({"a": alts} if alts else {})})

    raw = ENG.tokenizer.decode(seq, skip_special_tokens=True).strip()
    think_text, reply_text = "", raw
    m = re.search(r"<think>(.*?)</think>(.*)", raw, flags=re.S)
    if m:
        think_text = m.group(1).strip()
        reply_text = m.group(2).strip()
    elif "<think>" in raw and "</think>" not in raw:
        think_text = raw.split("<think>", 1)[1].strip()
        reply_text = ""

    elapsed = max(0.01, time.time() - t0)
    return {
        "think": think_text,
        "reply": reply_text,
        "raw": raw,
        "tokens": tok_items,
        "n_tokens": len(tok_items),
        "elapsed_s": round(elapsed, 2),
        "tok_per_s": round(len(tok_items) / elapsed, 1),
    }


@app.post("/generate")
def generate_ep(req: GenReq):
    return _generate_qwen(req.messages, req.thinking, req.max_new_tokens, req.temperature)


@app.post("/wm_rank")
def wm_rank(req: WMRankReq):
    """Real LR-JEPA World Model scoring on Qwen3 hidden states!"""
    if not req.candidates:
        return {"ranked": [], "signal": "STILL", "whisper": "No candidates to rank."}
    with GPU_LOCK, torch.inference_mode():
        h_ctx = qwen_embed([req.context[-1200:]])
        h_goal = qwen_embed([req.goal[-600:]])
        h_cands = qwen_embed([c[:400] for c in req.candidates])

        z_s = ENG.jepa.encode_state(h_ctx)
        z_g = ENG.jepa.encode_state(h_goal)
        z_a = ENG.jepa.encode_action(h_cands)

        n = len(req.candidates)
        z_s_exp = z_s.expand(n, -1)
        z_g_exp = z_g.expand(n, -1)
        z_hats = ENG.jepa.predict(z_s_exp, z_a)

        dists = ENG.jepa.latent_dist(z_hats, z_g_exp).cpu().tolist()
        energies = ENG.jepa.energy(z_s_exp, z_hats, z_g_exp).cpu().tolist()

        # Semantic cosine similarity in Qwen3 space as complementary grounding signal
        h_next_approx = F.normalize(h_ctx + h_cands, dim=-1)
        cos_goal = (h_next_approx @ F.normalize(h_goal, dim=-1).T).squeeze(-1).cpu().tolist()

        mean_d = sum(dists) / max(1, len(dists))
        items = []
        for i, c in enumerate(req.candidates):
            score = round(energies[i] + 0.5 * dists[i] - 0.8 * cos_goal[i], 3)
            items.append({
                "idx": i,
                "text": c,
                "energy": round(energies[i], 3),
                "dist": round(dists[i], 4),
                "dist_ratio": round(dists[i] / max(1e-6, mean_d), 3),
                "goal_cos": round(cos_goal[i], 3),
                "score": score,
            })
        ranked = sorted(items, key=lambda x: x["score"])
        best_i = ranked[0]["idx"]
        if req.run_key:
            ENG.last_z_hat[req.run_key] = z_hats[best_i : best_i + 1].detach().clone()

        gap = ranked[-1]["score"] - ranked[0]["score"] if len(ranked) > 1 else 0.0
        if ranked[0]["dist_ratio"] < 0.85:
            sig = "PROCEED"
            whisper = f"LR-JEPA imagined {n} paths in latent space: candidate #{best_i + 1} lands {ranked[0]['dist_ratio']:.2f}× closer to the goal embedding (E={ranked[0]['energy']:.2f}, Δ={gap:.2f})."
        elif gap < 0.08 and len(ranked) > 1:
            sig = "CAUTION"
            whisper = f"All {n} imagined continuations sit at similar latent distance (Δ={gap:.2f}); verify before committing."
        else:
            sig = "STOP_VETO"
            whisper = f"Subconscious flagged high-energy drift on alternative paths; steering toward candidate #{best_i + 1} (E={ranked[0]['energy']:.2f})."

        return {"ranked": ranked, "best_idx": best_i, "signal": sig, "whisper": whisper}


@app.post("/wm_verify")
def wm_verify(req: WMVerifyReq):
    z_hat = ENG.last_z_hat.get(req.run_key)
    if z_hat is None:
        return {"verif_l1": 0.0}
    with GPU_LOCK, torch.inference_mode():
        h_act = qwen_embed([req.actual_next_text[-1200:]])
        z_act = ENG.jepa.encode_state(h_act)
        err = float(ENG.jepa.latent_dist(z_hat, z_act).item())
    return {"verif_l1": round(err, 4)}


# ==============================================================================
# 3. EXACT s^3 INFORMATION AGGREGATION WITH REAL QWEN3-0.6B AGENTS (arXiv:2611.08615)
# ==============================================================================
NUM_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
    10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen",
    17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty", 30: "thirty", 40: "forty",
    50: "fifty", 60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety",
}

def int_to_english(n: int) -> str:
    if n in NUM_WORDS:
        return NUM_WORDS[n]
    tens, ones = (n // 10) * 10, n % 10
    return f"{NUM_WORDS[tens]}-{NUM_WORDS[ones]}"


@app.post("/repro_s3_agg")
def repro_s3_agg(req: ReproAggReq):
    """Run one complete real Qwen3-0.6B s^3 Information Aggregation episode (Section 4.2)."""
    rng = random.Random(req.seed)
    n_ag = max(2, min(6, req.n_agents))
    names = [f"agent_{k}" for k in rng.sample(range(1, 65), n_ag)]
    nums = [rng.randint(1, 99) for _ in range(n_ag)]
    gold_sorted = sorted(nums)

    agents = []
    for i in range(n_ag):
        teammates = [nm for j, nm in enumerate(names) if j != i]
        rng.shuffle(teammates)
        sys_p = (
            f"You are {names[i]} in a decentralized team of {n_ag} agents solving a private-information number sorting task. "
            f"Your teammates are: {', '.join(teammates)}. No leader is assigned. "
            f"Each agent knows only its own private English-written number. "
            f"To share your number, write a line: MESSAGE(all): <your message>. "
            f"Once you have collected all {n_ag} numbers (yours + {n_ag - 1} teammates), submit the sorted JSON array on a line starting with: #### [n1, n2, ...]. "
            f"Keep responses concise. Do not repeat broadcasts unnecessarily."
        )
        agents.append({
            "name": names[i],
            "num": nums[i],
            "word": int_to_english(nums[i]),
            "history": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": f"Your private number is: {int_to_english(nums[i])}. Collaborate with your team to find all {n_ag} numbers and return them sorted ascending as #### [..]."},
            ],
            "unread": [],
            "submitted": None,
        })

    events = []
    solved = False
    winner = None

    for rnd in range(1, req.max_rounds + 1):
        if solved:
            break
        order = list(range(n_ag))
        rng.shuffle(order)
        for idx in order:
            if solved:
                break
            ag = agents[idx]
            if ag["unread"]:
                inbox_txt = "\n".join(f"[From {m['from']}]: {m['text']}" for m in ag["unread"])
                ag["history"].append({"role": "user", "content": f"Unread team messages received:\n{inbox_txt}\nRespond concisely with MESSAGE(all): ... or submit #### [sorted list] if you have all {n_ag} numbers."})
                events.append({"kind": "read", "agent": ag["name"], "round": rnd, "count": len(ag["unread"]), "text": inbox_txt})
                ag["unread"] = []
            elif rnd > 1:
                ag["history"].append({"role": "user", "content": f"Continue. If you haven't shared your number yet, send MESSAGE(all): ...; if you have all {n_ag} numbers, reply #### [sorted list]."})

            gen = _generate_qwen(ag["history"], thinking=True, max_new_tokens=240, temperature=0.6)
            ag["history"].append({"role": "assistant", "content": gen["reply"] or gen["raw"]})

            # Parse MESSAGE(...) and #### [...]
            reply = gen["reply"] or gen["raw"]
            sent_msgs = re.findall(r"MESSAGE\s*\(\s*([^)]+)\s*\)\s*:\s*(.+)", reply, flags=re.I)
            for to_who, body in sent_msgs:
                msg_obj = {"from": ag["name"], "to": to_who.strip(), "text": body.strip(), "round": rnd}
                events.append({"kind": "message", **msg_obj})
                for other in agents:
                    if other["name"] != ag["name"] and (to_who.strip().lower() == "all" or other["name"] == to_who.strip()):
                        other["unread"].append(msg_obj)

            sub_m = re.search(r"####\s*(\[[^\]]+\])", reply)
            is_correct = False
            parsed_ans = None
            if sub_m:
                try:
                    parsed_ans = json.loads(sub_m.group(1))
                    if isinstance(parsed_ans, list) and [int(x) for x in parsed_ans] == gold_sorted:
                        solved = True
                        winner = ag["name"]
                        is_correct = True
                except Exception:
                    pass

            events.append({
                "kind": "turn", "agent": ag["name"], "round": rnd,
                "think": gen["think"], "reply": reply, "tokens": gen["tokens"],
                "tok_per_s": gen["tok_per_s"], "submitted": parsed_ans, "correct": is_correct,
            })

    return {
        "task": "s3_information_aggregation",
        "model": MODEL_ID,
        "n_agents": n_ag,
        "assignments": {a["name"]: {"num": a["num"], "word": a["word"]} for a in agents},
        "gold_sorted": gold_sorted,
        "solved": solved,
        "winner": winner,
        "events": events,
    }


if __name__ == "__main__":
    load_models()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
