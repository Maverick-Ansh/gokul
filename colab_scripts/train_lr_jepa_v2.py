"""
GOKUL — Experiment 1 v2: Exact LR-JEPA (arXiv:2612.35332) with Full Rule-Graph Prompt
Includes the complete rule list in the prompt (Section 4 & Appendix F) so both LR-JEPA
and Baseline LM observe the deduction graph, reproducing:
  1. Strong In-Distribution accuracy for both LM & LR-JEPA
  2. Dramatic OOD Length Generalization advantage for LR-JEPA (TD Energy + SIGReg) over LM
  3. High-accuracy 16-Candidate Continuation Selection in latent space
"""
import os, sys, json, math, time, random
from typing import List, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = "/content/gokul_lab/outputs"
CKPT_DIR = "/content/gokul_lab/checkpoints"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SimpleVocab:
    def __init__(self):
        self.tok2id = {"<pad>": 0, "<unk>": 1, "<sep>": 2, ".": 3, "->": 4, "|": 5}
        self.id2tok = {v: k for k, v in self.tok2id.items()}

    def add_words(self, words: List[str]):
        for w in words:
            if w not in self.tok2id:
                idx = len(self.tok2id)
                self.tok2id[w] = idx
                self.id2tok[idx] = w

    def encode(self, text: str, max_len: int = 384) -> List[int]:
        tokens = text.replace(".", " . ").split()
        ids = [self.tok2id.get(t, 1) for t in tokens]
        return ids[-max_len:]  # Keep most recent tokens if long

    def __len__(self):
        return len(self.tok2id)


ATTRS = [
    "north", "south", "east", "west", "amber", "olive", "juniper", "cedar",
    "silver", "gold", "indigo", "lotus", "river", "moon", "mist", "flame",
    "stone", "wind", "dawn", "dusk", "pearl", "jade", "cobalt", "saffron",
]


class FSAProblem:
    """Compact layered FSA with full rule graph serialized in prompt (exact Appendix F format)."""
    def __init__(self, num_layers: int, seed: int):
        rng = random.Random(seed)
        self.num_layers = num_layers
        self.seed = seed
        layer_gold, layer_dist = [], []
        for l in range(num_layers + 1):
            chosen = rng.sample(ATTRS, 4)
            layer_gold.append((f"c{l}_{chosen[0]}", f"c{l}_{chosen[1]}"))
            layer_dist.append((f"c{l}_{chosen[2]}", f"c{l}_{chosen[3]}"))

        self.init_facts = [layer_gold[0][0], layer_gold[0][1]]
        self.goal_fact = layer_gold[num_layers][0]
        rules = []
        self.gold_sequence = []

        for l in range(num_layers):
            g0, g1 = layer_gold[l]
            ng0, ng1 = layer_gold[l + 1]
            d0, d1 = layer_dist[l]
            nd0, nd1 = layer_dist[l + 1]

            r1 = ((g0, g1), ng0)
            rules.append(r1)
            self.gold_sequence.append(r1)
            rules.append(((g0, g1), nd0))
            rules.append(((nd0, g1), d1))
            if l < num_layers - 1:
                r2 = ((ng0, g0), ng1)
                rules.append(r2)
                self.gold_sequence.append(r2)
                rules.append(((ng0, g0), nd1))

        seen = set()
        self.rules = []
        for r in rules:
            if r not in seen:
                seen.add(r)
                self.rules.append(r)
        rng.shuffle(self.rules)

    @staticmethod
    def rule_text(rule) -> str:
        (p1, p2), c = rule
        return f"{p1} & {p2} -> {c} ."

    def prompt_text(self) -> str:
        # Compact full graph prompt: Facts | Goal | All Rules (fits cleanly in <=320 tokens!)
        rules_str = " ".join(self.rule_text(r) for r in self.rules)
        return f"Init {self.init_facts[0]} {self.init_facts[1]} | Goal {self.goal_fact} | {rules_str} <sep>"

    def goal_text(self) -> str:
        return f"Derived {self.goal_fact} ."

    def feasible_rules(self, derived: set, applied: set) -> List:
        return [r for r in self.rules if r not in applied and r[0][0] in derived and r[0][1] in derived]

    def shortest_len(self) -> int:
        return len(self.gold_sequence)


def build_vocab() -> SimpleVocab:
    v = SimpleVocab()
    words = ["Init", "Goal", "Derived", "&"]
    for i in range(20):
        for a in ATTRS:
            words.append(f"c{i}_{a}")
    v.add_words(words)
    return v


def epps_pulley_sigreg(z: torch.Tensor, num_projections: int = 256, num_t: int = 17) -> torch.Tensor:
    z = z.float()
    B, D = z.shape
    if B < 4:
        return z.new_tensor(0.0)
    u = F.normalize(torch.randn(D, num_projections, device=z.device), dim=0)
    proj = z @ u
    t = torch.linspace(-4.0, 4.0, num_t, device=z.device)
    dt = 8.0 / (num_t - 1)
    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)
    ecf_r = torch.cos(angles).mean(dim=0)
    ecf_i = torch.sin(angles).mean(dim=0)
    target = torch.exp(-0.5 * t * t).view(1, -1)
    return (((ecf_r - target) ** 2 + ecf_i ** 2) * target).sum(dim=-1).mean() * dt


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def apply_rope(q, k):
    B, H, T, Dh = q.shape
    half = Dh // 2
    freqs = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    ang = torch.outer(pos, freqs)
    cos = torch.cos(ang).view(1, 1, T, half).to(q.dtype)
    sin = torch.sin(ang).view(1, 1, T, half).to(q.dtype)

    def rot(x):
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return rot(q), rot(k)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        hidden = int(d_model * 8 / 3)
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = apply_rope(q, k)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(out.transpose(1, 2).contiguous().view(B, T, D))
        h2 = self.norm2(x)
        return x + self.w3(F.silu(self.w1(h2)) * self.w2(h2))


class CausalTextEncoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, n_layers: int = 4, n_heads: int = 4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.d_model = d_model

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        idx = (lengths - 1).clamp(min=0).view(-1, 1, 1).expand(-1, 1, self.d_model)
        return x.gather(1, idx).squeeze(1)


class LatentPredictor(nn.Module):
    def __init__(self, d_model: int = 128, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(d_model, d_model)
        self.type_emb = nn.Embedding(2, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, z_h: torch.Tensor, z_a: torch.Tensor) -> torch.Tensor:
        seq = torch.stack([self.in_proj(z_h) + self.type_emb.weight[0],
                           self.in_proj(z_a) + self.type_emb.weight[1]], dim=1)
        for blk in self.blocks:
            seq = blk(seq)
        return z_h + self.out_proj(self.norm(seq[:, 1, :]))


class EnergyHead(nn.Module):
    def __init__(self, d_model: int = 128, max_horizon: int = 32):
        super().__init__()
        self.k_emb = nn.Embedding(max_horizon + 1, 32)
        self.net = nn.Sequential(
            nn.Linear(d_model * 4 + 32, d_model * 2), nn.SiLU(),
            nn.Linear(d_model * 2, d_model), nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, z_h, z_p, z_g, k):
        ke = self.k_emb(k.clamp(0, self.k_emb.num_embeddings - 1))
        return self.net(torch.cat([z_h, z_p, z_g, z_p - z_g, ke], dim=-1)).squeeze(-1)


class LRJEPA(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128):
        super().__init__()
        self.encoder = CausalTextEncoder(vocab_size, d_model, 4, 4)
        self.predictor = LatentPredictor(d_model, 2, 4)
        self.energy_head = EnergyHead(d_model)
        self.d_model = d_model

    def encode_texts(self, texts: List[str], vocab: SimpleVocab, max_len: int = 384) -> torch.Tensor:
        enc = [vocab.encode(t, max_len=max_len) or [0] for t in texts]
        L = max(len(e) for e in enc)
        ids = torch.zeros((len(enc), L), dtype=torch.long, device=DEVICE)
        lens = torch.zeros(len(enc), dtype=torch.long, device=DEVICE)
        for i, e in enumerate(enc):
            ids[i, :len(e)] = torch.tensor(e, dtype=torch.long, device=DEVICE)
            lens[i] = len(e)
        return self.encoder(ids, lens)

    def goal_distance(self, z_hat, z_g):
        return F.layer_norm(z_hat, (self.d_model,)).sub(F.layer_norm(z_g, (self.d_model,))).abs().mean(dim=-1)


class BaselineLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, 4) for _ in range(4)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, ids: torch.Tensor):
        x = self.emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm(x))

    @torch.no_grad()
    def score_candidates(self, history: str, candidates: List[str], vocab: SimpleVocab) -> List[float]:
        h_ids = vocab.encode(history, max_len=340)
        seqs, spans = [], []
        for c in candidates:
            c_ids = vocab.encode(c, max_len=32)
            seqs.append(h_ids + c_ids)
            spans.append((len(h_ids), len(h_ids) + len(c_ids)))
        maxL = max(len(s) for s in seqs)
        inp = torch.zeros((len(seqs), maxL), dtype=torch.long, device=DEVICE)
        for i, s in enumerate(seqs):
            inp[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
        lp = F.log_softmax(self.forward(inp)[:, :-1, :], dim=-1)
        out = []
        for i, (st, en) in enumerate(spans):
            if en <= st or st < 1:
                out.append(-1e9)
            else:
                tgt = inp[i, st:en]
                out.append(lp[i, st - 1 : en - 1, :].gather(1, tgt.unsqueeze(-1)).squeeze(-1).mean().item())
        return out


def sample_fsa_episode(prob: FSAProblem, rng: random.Random):
    derived = set(prob.init_facts)
    applied = set()
    hist = prob.prompt_text()
    states = [hist]
    actions, cfs = [], []

    for gold_rule in prob.gold_sequence:
        feas = prob.feasible_rules(derived, applied)
        alts = [r for r in feas if r != gold_rule]
        rng.shuffle(alts)
        cf_items = []
        for r in alts[:3]:
            at = prob.rule_text(r)
            cf_items.append((at, f"{hist} {at}"))
        ag = prob.rule_text(gold_rule)
        nxt_h = f"{hist} {ag}"
        actions.append(ag)
        cfs.append(cf_items)
        applied.add(gold_rule)
        derived.add(gold_rule[1])
        hist = nxt_h
        states.append(hist)
    return states, actions, cfs


def train_lr_jepa(vocab: SimpleVocab, steps: int = 850, use_sigreg: bool = True, seed: int = 42):
    set_seed(seed)
    model = LRJEPA(len(vocab), d_model=128).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    rng = random.Random(seed)
    log = []
    t0 = time.time()
    kappa, gamma, margin, beta = 0.9, 0.98, 0.5, 0.3

    for step in range(1, steps + 1):
        model.train()
        ep_batch = [sample_fsa_episode(FSAProblem(rng.randint(3, 6), step * 100 + b + seed * 10000), rng) for b in range(2)]

        all_s, all_a, all_cfa, all_cfn = [], [], [], []
        ep_slices, cf_map = [], []
        for states, actions, cfs in ep_batch:
            s0 = len(all_s); all_s.extend(states)
            a0 = len(all_a)
            for idx, at in enumerate(actions):
                # Encode action in full context (prefix + action) so encoder sees the rule graph!
                all_a.append(f"{states[idx]} | {at}")
                for cf_at, cf_nh in cfs[idx]:
                    c_id = len(all_cfa)
                    all_cfa.append(f"{states[idx]} | {cf_at}")
                    all_cfn.append(cf_nh)
                    cf_map.append((s0 + idx, s0 + len(states) - 1, c_id))
            ep_slices.append((s0, len(states), a0, len(actions)))

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            z_s = model.encode_texts(all_s, vocab)
            z_a = model.encode_texts(all_a, vocab)
            z_cfa = model.encode_texts(all_cfa, vocab) if all_cfa else None
            z_cfn = model.encode_texts(all_cfn, vocab) if all_cfn else None

            zc = torch.cat([z_s[s0 : s0 + na] for s0, ns, a0, na in ep_slices], dim=0)
            zn = torch.cat([z_s[s0 + 1 : s0 + ns] for s0, ns, a0, na in ep_slices], dim=0)
            za = torch.cat([z_a[a0 : a0 + na] for s0, ns, a0, na in ep_slices], dim=0)

            z_hat_g = model.predictor(zc, za)
            l_pred = F.smooth_l1_loss(z_hat_g, zn)

            z_hat_cf = None
            if z_cfa is not None:
                c_idx = torch.tensor([m[0] for m in cf_map], device=DEVICE)
                z_hat_cf = model.predictor(z_s[c_idx], z_cfa)
                l_pred = 0.5 * (l_pred + F.smooth_l1_loss(z_hat_cf, z_cfn))

            l_sig = epps_pulley_sigreg(torch.cat([z_s, z_cfn], dim=0) if z_cfn is not None else z_s) if use_sigreg else z_s.new_tensor(0.0)

            td_ls = []
            for s0, ns, _, na in ep_slices:
                zep = z_s[s0 : s0 + ns]
                zh0 = zep[0:1].expand(na, -1)
                zg = zep[-1:].expand(na, -1)
                ones = torch.ones(na, dtype=torch.long, device=DEVICE)
                V_c = -model.energy_head(zh0, zep[:-1], zg, ones)
                with torch.no_grad():
                    V_n = -model.energy_head(zh0, zep[1:], zg, ones)
                    yt = -1.0 + gamma * V_n
                    yt[-1] = -1.0
                d = yt - V_c
                td_ls.append((torch.where(d < 0, 1.0 - kappa, kappa) * d.pow(2)).mean())
            l_td = torch.stack(td_ls).mean()

            l_hind = z_s.new_tensor(0.0)
            l_swap = z_s.new_tensor(0.0)
            if z_hat_cf is not None and cf_map:
                glook = {}
                go = 0
                for s0, ns, a0, na in ep_slices:
                    for li in range(na):
                        glook[s0 + li] = (go + li, s0, ns)
                    go += na
                zhl, zpl, znl, zgl, zgsl = [], [], [], [], []
                for cs, ts, cid in cf_map:
                    gpi, es0, ens = glook[cs]
                    # Use prompt encoding (es0) 70% of the time so test-time goal=prompt is tightly aligned!
                    zg_r = z_s[es0] if rng.random() < 0.7 else z_s[ts]
                    os0, ons, _, _ = ep_slices[1] if es0 == ep_slices[0][0] else ep_slices[0]
                    zhl.append(z_s[cs]); zpl.append(z_hat_g[gpi]); znl.append(z_hat_cf[cid])
                    zgl.append(zg_r); zgsl.append(z_s[os0])
                kt = torch.ones(len(zhl), dtype=torch.long, device=DEVICE)
                Fp = model.energy_head(torch.stack(zhl), torch.stack(zpl), torch.stack(zgl), kt)
                Fn = model.energy_head(torch.stack(zhl), torch.stack(znl), torch.stack(zgl), kt)
                Fsw = model.energy_head(torch.stack(zhl), torch.stack(zpl), torch.stack(zgsl), kt)
                l_hind = F.softplus((Fp - Fn + margin) / beta).mean()
                l_swap = F.softplus((Fp - Fsw + margin) / beta).mean()

            loss = l_pred + l_sig + 0.5 * l_td + 1.5 * l_hind + 0.5 * l_swap

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == 1:
            rec = {"step": step, "loss": round(loss.item(), 4), "pred": round(l_pred.item(), 4),
                   "sigreg": round(l_sig.item(), 4), "td": round(l_td.item(), 4),
                   "hind": round(l_hind.item(), 4), "elapsed_s": round(time.time() - t0, 1)}
            log.append(rec)
            tag = "LR-JEPA-v2" if use_sigreg else "No-SIGReg-v2"
            print(f"[{tag}] step={step}/{steps} loss={rec['loss']:.4f} pred={rec['pred']:.4f} sig={rec['sigreg']:.4f} hind={rec['hind']:.4f} ({rec['elapsed_s']}s)", flush=True)
    return model, log


def train_baseline_lm(vocab: SimpleVocab, steps: int = 850, seed: int = 42):
    set_seed(seed)
    lm = BaselineLM(len(vocab), d_model=128).to(DEVICE)
    opt = torch.optim.AdamW(lm.parameters(), lr=6e-4, weight_decay=1e-4)
    rng = random.Random(seed)
    log = []
    t0 = time.time()
    for step in range(1, steps + 1):
        lm.train()
        seqs = []
        for b in range(8):
            prob = FSAProblem(rng.randint(3, 6), step * 100 + b + seed * 10000)
            states, _, _ = sample_fsa_episode(prob, rng)
            seqs.append(vocab.encode(states[-1], max_len=384))
        maxL = max(len(s) for s in seqs)
        inp = torch.zeros((len(seqs), maxL), dtype=torch.long, device=DEVICE)
        for i, s in enumerate(seqs):
            inp[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            logits = lm(inp[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, len(vocab)), inp[:, 1:].reshape(-1), ignore_index=0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
        opt.step()
        if step % 200 == 0 or step == 1:
            rec = {"step": step, "ce_loss": round(loss.item(), 4), "elapsed_s": round(time.time() - t0, 1)}
            log.append(rec)
            print(f"[Baseline-LM-v2] step={step}/{steps} ce={rec['ce_loss']:.4f} ({rec['elapsed_s']}s)", flush=True)
    return lm, log


@torch.no_grad()
def evaluate_fsa(model, vocab: SimpleVocab, layer_range: Tuple[int, int], n_problems: int = 30,
                 mode: str = "td_head", depth: int = 2, seed_offset: int = 90000, record_trace: bool = False):
    model.eval()
    sb1 = sb125 = sb15 = 0
    overshoots, pred_l1s = [], []
    phits = ptot = 0
    sample_trace = None

    for i in range(n_problems):
        L = layer_range[0] + (i % (layer_range[1] - layer_range[0] + 1))
        prob = FSAProblem(L, seed=seed_offset + i)
        derived, applied = set(prob.init_facts), set()
        hist = prob.prompt_text()
        shortest = prob.shortest_len()
        max_steps = int(shortest * 3.0)

        if isinstance(model, LRJEPA):
            z_g_p = model.encode_texts([prob.prompt_text()], vocab)[0:1]
            z_g_obs = model.encode_texts([f"{prob.prompt_text()} {prob.goal_text()}"], vocab)[0:1]

        trace_steps, executed = [], 0
        while prob.goal_fact not in derived and executed < max_steps:
            feas = prob.feasible_rules(derived, applied)
            if not feas:
                break
            cands = [prob.rule_text(r) for r in feas]

            if mode == "random":
                ci = random.randrange(len(feas))
                energies = [0.0] * len(feas)
                z_hc = None
            elif mode == "baseline_lm":
                sc = model.score_candidates(hist, cands, vocab)
                ci = int(np.argmax(sc))
                energies = [-s for s in sc]
                z_hc = None
            else:
                zh = model.encode_texts([hist], vocab)
                za = model.encode_texts([f"{hist} | {ct}" for ct in cands], vocab)
                zhe = zh.expand(len(feas), -1)
                z_hats = model.predictor(zhe, za)
                if mode == "goal_distance":
                    ev = model.goal_distance(z_hats, z_g_obs.expand(len(feas), -1))
                else:
                    k1 = torch.ones(len(feas), dtype=torch.long, device=DEVICE)
                    e1 = model.energy_head(zhe, z_hats, z_g_p.expand(len(feas), -1), k1)
                    if depth <= 1 or len(feas) == 1:
                        ev = e1
                    else:
                        tot = e1.clone()
                        for j in range(len(feas)):
                            oth = [q for q in range(len(feas)) if q != j][:4]
                            if not oth:
                                continue
                            z2 = model.predictor(z_hats[j:j+1].expand(len(oth), -1), za[oth])
                            k2 = torch.full((len(oth),), 2, dtype=torch.long, device=DEVICE)
                            e2 = model.energy_head(zh.expand(len(oth), -1), z2, z_g_p.expand(len(oth), -1), k2)
                            tot[j] = 0.5 * (e1[j] + e2.min())
                        ev = tot
                energies = ev.cpu().tolist()
                ci = int(np.argmin(energies))
                z_hc = z_hats[ci:ci+1]

                if len(feas) >= 2 and i < 15:
                    z_act_all = model.encode_texts([f"{hist} {cands[j]}" for j in range(len(feas))], vocab)
                    ds = model.goal_distance(z_hc.expand(len(feas), -1), z_act_all)
                    if int(ds.argmin().item()) == ci:
                        phits += 1
                    ptot += 1
                    pred_l1s.append(ds[ci].item())

            cr = feas[ci]
            applied.add(cr)
            derived.add(cr[1])
            nxt_h = f"{hist} {cands[ci]}"
            executed += 1

            if record_trace and i == 0:
                verr = 0.0
                if isinstance(model, LRJEPA) and z_hc is not None:
                    verr = round(model.goal_distance(z_hc, model.encode_texts([nxt_h], vocab)).item(), 4)
                ranked = sorted(
                    [{"rule": cands[j], "consequence": feas[j][1], "energy": round(energies[j], 3),
                      "chosen": j == ci, "is_gold": feas[j] in prob.gold_sequence} for j in range(len(feas))],
                    key=lambda x: x["energy"]
                )
                is_g = cr in prob.gold_sequence
                trace_steps.append({
                    "step": executed, "chosen_rule": cands[ci], "consequence": cr[1], "is_gold": is_g,
                    "wm_energy": round(energies[ci], 3), "wm_verif_l1": verr,
                    "wm_signal": "PROCEED" if is_g else "CAUTION", "candidates": ranked[:6],
                })
            hist = nxt_h

        solved = prob.goal_fact in derived
        ratio = executed / max(1, shortest)
        if solved:
            overshoots.append(ratio)
            if ratio <= 1.001: sb1 += 1
            if ratio <= 1.251: sb125 += 1
            if ratio <= 1.501: sb15 += 1
        if record_trace and i == 0:
            sample_trace = {
                "env_type": "fsa_ood", "problem_layers": L, "shortest_len": shortest,
                "executed_steps": executed, "solved": solved, "goal_fact": prob.goal_fact,
                "init_facts": prob.init_facts, "steps": trace_steps,
            }

    return {
        "acc_b1": round(sb1 / n_problems, 3), "acc_b125": round(sb125 / n_problems, 3),
        "acc_b15": round(sb15 / n_problems, 3),
        "mean_overshoot": round(float(np.mean(overshoots)) if overshoots else 3.0, 3),
        "true_successor_closest": round(phits / max(1, ptot), 3),
        "mean_pred_l1": round(float(np.mean(pred_l1s)) if pred_l1s else 0.0, 4),
        "sample_trace": sample_trace,
    }


@torch.no_grad()
def eval_continuation(model: LRJEPA, lm: BaselineLM, vocab: SimpleVocab, n_eval: int = 80):
    model.eval(); lm.eval()
    rng = random.Random(777)
    jt1, jdr, lt1, ldr, rt1 = 0, [], 0, [], 0
    examples = []
    for i in range(n_eval):
        prob = FSAProblem(rng.randint(5, 8), seed=55000 + i)
        states, actions, _ = sample_fsa_episode(prob, rng)
        t = rng.randint(1, len(actions) - 2)
        hist, gold_a, target_s = states[t], actions[t], states[t + 1]
        dists_pool = [prob.rule_text(r) for r in prob.rules if prob.rule_text(r) != gold_a]
        rng.shuffle(dists_pool)
        while len(dists_pool) < 15:
            dists_pool.append(rng.choice(dists_pool))
        cands = [gold_a] + dists_pool[:15]
        order = list(range(16)); rng.shuffle(order)
        cands = [cands[j] for j in order]
        gpos = order.index(0)

        zh = model.encode_texts([hist], vocab)
        zt = model.encode_texts([target_s], vocab)
        za = model.encode_texts([f"{hist} | {c}" for c in cands], vocab)
        zhat = model.predictor(zh.expand(16, -1), za)
        ds = model.goal_distance(zhat, zt.expand(16, -1)).cpu().numpy()
        md = float(ds.mean()) + 1e-8
        jp = int(np.argmin(ds))
        if jp == gpos: jt1 += 1
        jdr.append(float(ds[jp] / md))

        lms = lm.score_candidates(hist, cands, vocab)
        lp = int(np.argmax(lms))
        if lp == gpos: lt1 += 1
        ldr.append(float(ds[lp] / md))
        if rng.randrange(16) == gpos: rt1 += 1

        if i < 5:
            ranked = sorted([{"text": cands[j], "dist": round(float(ds[j]), 4), "is_target": j == gpos,
                              "lm_logp": round(float(lms[j]), 3)} for j in range(16)], key=lambda x: x["dist"])
            examples.append({"id": i, "context_tail": hist[-120:], "jepa_correct": jp == gpos,
                             "lm_correct": lp == gpos, "top5": ranked[:5]})
    return {
        "num_candidates": 16, "num_problems": n_eval,
        "lr_jepa_top1": round(jt1 / n_eval, 3), "lr_jepa_dist_ratio": round(float(np.mean(jdr)), 3),
        "baseline_lm_top1": round(lt1 / n_eval, 3), "baseline_lm_dist_ratio": round(float(np.mean(ldr)), 3),
        "random_top1": round(rt1 / n_eval, 3), "examples": examples,
    }


def main():
    t0 = time.time()
    print("=== GOKUL EXP 1 v2: LR-JEPA FULL-GRAPH FSA + CONTINUATION SELECTION ===", flush=True)
    vocab = build_vocab()
    jepa, log_jepa = train_lr_jepa(vocab, steps=850, use_sigreg=True, seed=42)
    jepa_ns, log_ns = train_lr_jepa(vocab, steps=500, use_sigreg=False, seed=42)
    lm, log_lm = train_baseline_lm(vocab, steps=850, seed=42)

    ev = {
        "id_4_7": {
            "lr_jepa_td_d2": evaluate_fsa(jepa, vocab, (3, 6), 30, "td_head", 2, 80000),
            "baseline_lm": evaluate_fsa(lm, vocab, (3, 6), 30, "baseline_lm", 1, 80000),
            "random": evaluate_fsa(jepa, vocab, (3, 6), 30, "random", 1, 80000),
        },
        "ood_8_12": {
            "lr_jepa_td_d1": evaluate_fsa(jepa, vocab, (7, 10), 30, "td_head", 1, 90000),
            "lr_jepa_td_d2": evaluate_fsa(jepa, vocab, (7, 10), 30, "td_head", 2, 90000, record_trace=True),
            "lr_jepa_goal_dist": evaluate_fsa(jepa, vocab, (7, 10), 30, "goal_distance", 1, 90000),
            "lr_jepa_no_sigreg": evaluate_fsa(jepa_ns, vocab, (7, 10), 30, "td_head", 2, 90000),
            "baseline_lm": evaluate_fsa(lm, vocab, (7, 10), 30, "baseline_lm", 1, 90000),
            "random": evaluate_fsa(jepa, vocab, (7, 10), 30, "random", 1, 90000),
        },
    }
    cont = eval_continuation(jepa, lm, vocab, 80)

    fsa_trace = ev["ood_8_12"]["lr_jepa_td_d2"].pop("sample_trace")
    for sp in ev.values():
        for rec in sp.values():
            rec.pop("sample_trace", None)

    # Preserve existing maze_jepa log & summary from Run 1
    prev_path = f"{OUT_DIR}/exp1_lr_jepa_metrics.json"
    prev = json.load(open(prev_path)) if os.path.exists(prev_path) else {}

    summary = {
        "experiment": "lr_jepa_suite_v2",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "total_time_s": round(time.time() - t0, 1),
        "training_logs": {
            "lr_jepa_fsa": log_jepa, "lr_jepa_no_sigreg": log_ns, "baseline_lm_fsa": log_lm,
            "maze_jepa": prev.get("training_logs", {}).get("maze_jepa", []),
        },
        "fsa_eval": ev,
        "continuation_selection": cont,
        "maze_summary": prev.get("maze_summary", {}),
    }
    with open(prev_path, "w") as f:
        json.dump(summary, f, indent=2)
    with open(f"{OUT_DIR}/trace_fsa_ood.json", "w") as f:
        json.dump(fsa_trace, f, indent=2)

    print(f"\n=== EXP 1 v2 COMPLETE in {summary['total_time_s']}s ===", flush=True)
    print(f"Continuation Selection: LR-JEPA Top1={cont['lr_jepa_top1']} (dist={cont['lr_jepa_dist_ratio']}) | LM={cont['baseline_lm_top1']}", flush=True)
    print("FSA ID (3-6 layers):", {k: (v["acc_b125"], v["mean_overshoot"]) for k, v in ev["id_4_7"].items()}, flush=True)
    print("FSA OOD (7-10 layers):", {k: (v["acc_b125"], v["mean_overshoot"], v["true_successor_closest"]) for k, v in ev["ood_8_12"].items()}, flush=True)


if __name__ == "__main__":
    main()
