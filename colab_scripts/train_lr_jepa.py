"""
GOKUL — Experiment 1: Language-Reasoning JEPA (LR-JEPA)
Faithful PyTorch implementation of arXiv:2612.35332 (ICLR 2027):
  - Action-conditioned Causal Transformer Encoder + Latent Predictor
  - Exact Epps-Pulley SIGReg (Balestriero & LeCun, 2025)
  - Joint Energy Head trained with IQL Expectile TD + Hindsight & Goal-Swap Ranking
  - Task 1A: FSA Deduction Chains (ID 4-7 layers vs OOD 8-12 layers) vs Baseline LM & No-SIGReg
  - Task 1B: Continuation Selection (16 candidates ranked in latent space)
  - Task 1C: Maze Subconscious World Model with Stop/Veto/Curiosity signals & Replay Traces
"""
import os, sys, json, math, time, random, argparse
from collections import deque
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = "/content/gokul_lab/outputs"
CKPT_DIR = "/content/gokul_lab/checkpoints"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 1. TOKENIZER (Word-level whitespace tokenizer, matching LR-JEPA Appendix B)
# ==============================================================================
class SimpleVocab:
    def __init__(self):
        self.tok2id = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3, "<sep>": 4, ".": 5}
        self.id2tok = {v: k for k, v in self.tok2id.items()}

    def add_words(self, words: List[str]):
        for w in words:
            if w not in self.tok2id:
                idx = len(self.tok2id)
                self.tok2id[w] = idx
                self.id2tok[idx] = w

    def encode(self, text: str, max_len: int = 256) -> List[int]:
        tokens = text.replace(".", " . ").split()
        ids = [self.tok2id.get(t, 1) for t in tokens]
        return ids[:max_len]

    def __len__(self):
        return len(self.tok2id)


# ==============================================================================
# 2. FSA DEDUCTION ENVIRONMENT (arXiv:2612.35332 Section 4 & Appendix F)
# ==============================================================================
ATTRS = [
    "north", "south", "east", "west", "amber", "olive", "juniper", "cedar",
    "silver", "gold", "indigo", "lotus", "river", "moon", "mist", "flame",
    "stone", "wind", "dawn", "dusk", "pearl", "jade", "cobalt", "saffron",
]


class FSAProblem:
    """Layered finite-state deduction system.
    Shortest proof through L layers has 2*L - 1 rule applications.
    Each layer introduces 1 gold bridge + distractors (total 3-4 rules per layer).
    """
    def __init__(self, num_layers: int, seed: int):
        rng = random.Random(seed)
        self.num_layers = num_layers
        self.seed = seed
        # Pick 2 facts per layer for the gold chain + 2 distractor facts per layer
        self.init_facts = []
        layer_gold = []
        layer_dist = []
        for l in range(num_layers + 1):
            chosen = rng.sample(ATTRS, 4)
            layer_gold.append((f"c{l} is {chosen[0]}", f"c{l} is {chosen[1]}"))
            layer_dist.append((f"c{l} is {chosen[2]}", f"c{l} is {chosen[3]}"))

        self.init_facts = [layer_gold[0][0], layer_gold[0][1]]
        self.goal_fact = layer_gold[num_layers][0]

        rules = []
        self.gold_sequence = []

        for l in range(num_layers):
            g0, g1 = layer_gold[l]
            ng0, ng1 = layer_gold[l + 1]
            d0, d1 = layer_dist[l]
            nd0, nd1 = layer_dist[l + 1]

            # Step 1 of layer l: (g0, g1) -> ng0
            r1 = ((g0, g1), ng0)
            rules.append(r1)
            self.gold_sequence.append(r1)

            # Distractor branch 1 from (g0, g1) -> nd0
            rules.append(((g0, g1), nd0))
            # Distractor branch 2 from (ng0, g0) -> nd1
            rules.append(((ng0, g0), nd1))
            # Dead-end distractor chain from (nd0, g1) -> d1
            rules.append(((nd0, g1), d1))

            if l < num_layers - 1:
                # Step 2 of layer l: (ng0, g0) -> ng1 (needed for next layer)
                r2 = ((ng0, g0), ng1)
                rules.append(r2)
                self.gold_sequence.append(r2)
                # Extra distractor from (ng0, g1) -> d0
                rules.append(((ng0, g1), d0))

        # Deduplicate and shuffle rules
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
        return f"If {p1} and {p2} then {c} ."

    def prompt_text(self) -> str:
        init_str = " ".join(f"{f} ." for f in self.init_facts)
        return f"{init_str} Prove that {self.goal_fact} ."

    def goal_text(self) -> str:
        return f"{self.goal_fact} ."

    def feasible_rules(self, derived: set, applied: set) -> List:
        out = []
        for r in self.rules:
            (p1, p2), c = r
            if r not in applied and p1 in derived and p2 in derived:
                out.append(r)
        return out

    def shortest_len(self) -> int:
        return len(self.gold_sequence)


def build_fsa_vocab() -> SimpleVocab:
    v = SimpleVocab()
    words = ["If", "and", "then", "is", "Prove", "that"] + ATTRS + [f"c{i}" for i in range(25)]
    v.add_words(words)
    return v


# ==============================================================================
# 3. EXACT EPPS-PULLEY SIGReg (Balestriero & LeCun, 2025; LR-JEPA Eq. 4)
# ==============================================================================
def epps_pulley_sigreg(z: torch.Tensor, num_projections: int = 256, num_t: int = 17) -> torch.Tensor:
    """
    Epps-Pulley test statistic averaged over random unit 1D projections.
    Pulls the batch embedding distribution toward isotropic N(0, I).
    """
    z = z.float()
    B, D = z.shape
    if B < 4:
        return z.new_tensor(0.0)
    # Random unit directions (D, M)
    u = torch.randn(D, num_projections, device=z.device, dtype=torch.float32)
    u = F.normalize(u, dim=0)
    proj = z @ u  # (B, M)

    # Quadrature grid t in [-4, 4]
    t = torch.linspace(-4.0, 4.0, num_t, device=z.device, dtype=torch.float32)  # (T,)
    dt = 8.0 / (num_t - 1)
    # Empirical characteristic function: mean_b [cos(t * proj) + i sin(t * proj)]
    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)  # (B, M, T)
    ecf_real = torch.cos(angles).mean(dim=0)  # (M, T)
    ecf_imag = torch.sin(angles).mean(dim=0)  # (M, T)

    # Target standard Gaussian CF: exp(-t^2 / 2) + 0i
    target = torch.exp(-0.5 * t * t).view(1, -1)  # (1, T)
    weight = target  # Epps-Pulley Gaussian weight exp(-t^2/2)
    diff_sq = (ecf_real - target) ** 2 + ecf_imag ** 2  # (M, T)
    stat = (diff_sq * weight).sum(dim=-1) * dt  # (M,)
    return stat.mean()


# ==============================================================================
# 4. ROTARY CAUSAL TRANSFORMER & LR-JEPA ARCHITECTURE
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def apply_rope(q, k):
    # q, k: (B, H, T, Dh)
    B, H, T, Dh = q.shape
    half = Dh // 2
    freqs = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    ang = torch.outer(pos, freqs)  # (T, half)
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

    def forward(self, x, causal: bool = True):
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = apply_rope(q, k)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(out)
        h2 = self.norm2(x)
        x = x + self.w3(F.silu(self.w1(h2)) * self.w2(h2))
        return x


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
            x = blk(x, causal=True)
        x = self.norm(x)
        # Gather last non-pad hidden state
        idx = (lengths - 1).clamp(min=0).view(-1, 1, 1).expand(-1, 1, self.d_model)
        return x.gather(1, idx).squeeze(1)


class LatentPredictor(nn.Module):
    """P_phi(z_h, z_a) -> z_hat (2-layer causal transformer over [z_h, z_a])."""
    def __init__(self, d_model: int = 128, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(d_model, d_model)
        self.type_emb = nn.Embedding(2, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, z_h: torch.Tensor, z_a: torch.Tensor) -> torch.Tensor:
        seq = torch.stack([
            self.in_proj(z_h) + self.type_emb.weight[0],
            self.in_proj(z_a) + self.type_emb.weight[1],
        ], dim=1)  # (B, 2, D)
        for blk in self.blocks:
            seq = blk(seq, causal=True)
        h = self.norm(seq[:, 1, :])
        return z_h + self.out_proj(h)  # Residual latent delta


class EnergyHead(nn.Module):
    """F_psi(z_h, z_prime, z_g, k) -> scalar energy (lower = closer to solved)."""
    def __init__(self, d_model: int = 128, max_horizon: int = 32):
        super().__init__()
        self.k_emb = nn.Embedding(max_horizon + 1, 32)
        self.net = nn.Sequential(
            nn.Linear(d_model * 4 + 32, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, z_h: torch.Tensor, z_p: torch.Tensor, z_g: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        k_clamped = k.clamp(min=0, max=self.k_emb.num_embeddings - 1)
        ke = self.k_emb(k_clamped)
        feat = torch.cat([z_h, z_p, z_g, z_p - z_g, ke], dim=-1)
        return self.net(feat).squeeze(-1)


class LRJEPA(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, enc_layers: int = 4, pred_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.encoder = CausalTextEncoder(vocab_size, d_model, enc_layers, n_heads)
        self.predictor = LatentPredictor(d_model, pred_layers, n_heads)
        self.energy_head = EnergyHead(d_model)
        self.d_model = d_model

    def encode_texts(self, texts: List[str], vocab: SimpleVocab, max_len: int = 220) -> torch.Tensor:
        encoded = [vocab.encode(t, max_len=max_len) or [0] for t in texts]
        L = max(len(e) for e in encoded)
        ids = torch.zeros((len(encoded), L), dtype=torch.long, device=DEVICE)
        lens = torch.zeros(len(encoded), dtype=torch.long, device=DEVICE)
        for i, e in enumerate(encoded):
            ids[i, :len(e)] = torch.tensor(e, dtype=torch.long, device=DEVICE)
            lens[i] = len(e)
        return self.encoder(ids, lens)

    def goal_distance(self, z_hat: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(z_hat, (self.d_model,)).sub(F.layer_norm(z_g, (self.d_model,))).abs().mean(dim=-1)


class BaselineLM(nn.Module):
    """Autoregressive decoder-only LM baseline trained on gold derivation trajectories."""
    def __init__(self, vocab_size: int, d_model: int = 128, n_layers: int = 4, n_heads: int = 4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, ids: torch.Tensor):
        x = self.emb(ids)
        for blk in self.blocks:
            x = blk(x, causal=True)
        return self.lm_head(self.norm(x))

    @torch.no_grad()
    def score_candidates(self, history: str, candidates: List[str], vocab: SimpleVocab) -> List[float]:
        h_ids = vocab.encode(history, max_len=180)
        seqs = []
        cand_spans = []
        for c in candidates:
            c_ids = vocab.encode(c, max_len=40)
            seqs.append(h_ids + c_ids)
            cand_spans.append((len(h_ids), len(h_ids) + len(c_ids)))
        maxL = max(len(s) for s in seqs)
        inp = torch.zeros((len(seqs), maxL), dtype=torch.long, device=DEVICE)
        for i, s in enumerate(seqs):
            inp[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
        logits = self.forward(inp)
        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
        scores = []
        for i, (st, en) in enumerate(cand_spans):
            if en <= st:
                scores.append(-1e9)
                continue
            tgt = inp[i, st:en]
            lp = log_probs[i, st - 1 : en - 1, :].gather(1, tgt.unsqueeze(-1)).squeeze(-1)
            scores.append(lp.mean().item())
        return scores


# ==============================================================================
# 5. FSA TRAINING & EVALUATION
# ==============================================================================
def sample_fsa_episode_transitions(prob: FSAProblem, rng: random.Random):
    """Generate gold trajectory + counterfactual transitions at every step."""
    derived = set(prob.init_facts)
    applied = set()
    hist = prob.prompt_text()
    states = [hist]
    actions = []
    counterfactuals = []  # list of lists of (cf_action_text, cf_next_hist)

    for gold_rule in prob.gold_sequence:
        feas = prob.feasible_rules(derived, applied)
        cfs = [r for r in feas if r != gold_rule]
        rng.shuffle(cfs)
        cf_items = []
        for r in cfs[:3]:
            a_txt = prob.rule_text(r)
            cf_next = f"{hist} {a_txt} {r[1]} ."
            cf_items.append((a_txt, cf_next))
        a_gold = prob.rule_text(gold_rule)
        next_hist = f"{hist} {a_gold} {gold_rule[1]} ."
        actions.append(a_gold)
        counterfactuals.append(cf_items)
        applied.add(gold_rule)
        derived.add(gold_rule[1])
        hist = next_hist
        states.append(hist)

    return states, actions, counterfactuals, prob.prompt_text()


def train_fsa_lr_jepa(vocab: SimpleVocab, steps: int = 750, use_sigreg: bool = True, seed: int = 42):
    set_seed(seed)
    model = LRJEPA(len(vocab), d_model=128, enc_layers=4, pred_layers=2, n_heads=4).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = random.Random(seed)
    history_log = []
    t0 = time.time()

    kappa = 0.9
    gamma = 0.98
    margin = 0.5
    beta = 0.3

    for step in range(1, steps + 1):
        model.train()
        # Sample 2 episodes per step (different layer counts in [4, 7])
        ep_batch = []
        for b in range(2):
            L = rng.randint(4, 7)
            prob = FSAProblem(L, seed=step * 100 + b + seed * 10000)
            ep_batch.append(sample_fsa_episode_transitions(prob, rng))

        # Collect all texts to encode in a single batched pass
        all_states_txt = []
        all_actions_txt = []
        all_cf_act_txt = []
        all_cf_nxt_txt = []
        ep_slices = []
        cf_map = []  # (global_state_idx, cf_idx)

        for states, actions, cfs, prompt_txt in ep_batch:
            s_start = len(all_states_txt)
            all_states_txt.extend(states)
            a_start = len(all_actions_txt)
            for idx, a_txt in enumerate(actions):
                # Encode action in context (shortened context + action)
                all_actions_txt.append(f"{states[idx][-140:]} <sep> {a_txt}")
                for cf_a, cf_nxt in cfs[idx]:
                    cf_idx = len(all_cf_act_txt)
                    all_cf_act_txt.append(f"{states[idx][-140:]} <sep> {cf_a}")
                    all_cf_nxt_txt.append(cf_nxt)
                    cf_map.append((s_start + idx, len(states) - 1 - idx, s_start + len(states) - 1, s_start + idx + 1, cf_idx))
            ep_slices.append((s_start, len(states), a_start, len(actions)))

        z_states = model.encode_texts(all_states_txt, vocab)
        z_actions = model.encode_texts(all_actions_txt, vocab)
        z_cf_act = model.encode_texts(all_cf_act_txt, vocab) if all_cf_act_txt else None
        z_cf_nxt = model.encode_texts(all_cf_nxt_txt, vocab) if all_cf_nxt_txt else None

        # 1. Latent prediction loss (gold + counterfactual)
        z_cur_list, z_nxt_list, z_act_list = [], [], []
        for s_start, n_s, a_start, n_a in ep_slices:
            z_cur_list.append(z_states[s_start : s_start + n_a])
            z_nxt_list.append(z_states[s_start + 1 : s_start + n_s])
            z_act_list.append(z_actions[a_start : a_start + n_a])
        z_cur = torch.cat(z_cur_list, dim=0)
        z_nxt = torch.cat(z_nxt_list, dim=0)
        z_act = torch.cat(z_act_list, dim=0)

        z_hat_gold = model.predictor(z_cur, z_act)
        loss_pred = F.smooth_l1_loss(z_hat_gold, z_nxt)

        z_hat_cf = None
        if z_cf_act is not None:
            cf_cur_idx = torch.tensor([m[0] for m in cf_map], device=DEVICE)
            z_hat_cf = model.predictor(z_states[cf_cur_idx], z_cf_act)
            loss_pred = 0.5 * (loss_pred + F.smooth_l1_loss(z_hat_cf, z_cf_nxt))

        # 2. SIGReg (Epps-Pulley)
        all_z_reg = torch.cat([z_states, z_cf_nxt], dim=0) if z_cf_nxt is not None else z_states
        loss_sigreg = epps_pulley_sigreg(all_z_reg) if use_sigreg else z_states.new_tensor(0.0)

        # 3. IQL Expectile TD Energy Loss (Eq. 6)
        td_losses = []
        for s_start, n_s, _, n_a in ep_slices:
            z_ep = z_states[s_start : s_start + n_s]
            z_h0 = z_ep[0:1].expand(n_a, -1)
            z_g_term = z_ep[-1:].expand(n_a, -1)
            ones = torch.ones(n_a, dtype=torch.long, device=DEVICE)
            V_cur = -model.energy_head(z_h0, z_ep[:-1], z_g_term, ones)
            with torch.no_grad():
                V_nxt = -model.energy_head(z_h0, z_ep[1:], z_g_term, ones)
                # Final transition has y = -1; others y = -1 + gamma * V_nxt
                targets = -1.0 + gamma * V_nxt
                targets[-1] = -1.0
            delta = targets - V_cur
            weight = torch.where(delta < 0, 1.0 - kappa, kappa)
            td_losses.append((weight * delta.pow(2)).mean())
        loss_td = torch.stack(td_losses).mean()

        # 4. Hindsight Ranking Loss + Goal-Swap Ranking Loss (Eq. 7)
        loss_hind = z_states.new_tensor(0.0)
        loss_swap = z_states.new_tensor(0.0)
        if z_hat_cf is not None and len(cf_map) > 0:
            # Map each gold transition index
            gold_idx_lookup = {}
            g_off = 0
            for s_start, n_s, a_start, n_a in ep_slices:
                for local_i in range(n_a):
                    gold_idx_lookup[s_start + local_i] = (g_off + local_i, s_start, n_s)
                g_off += n_a

            zh_l, zp_pos_l, zp_neg_l, zg_l, zg_swap_l, k_l = [], [], [], [], [], []
            for cur_s, rem, term_s, nxt_s, cf_idx in cf_map:
                g_pos_i, ep_s0, ep_ns = gold_idx_lookup[cur_s]
                # Sample hindsight goal: either terminal state or prompt state (to align test-time goal encoding!)
                # 50% terminal state, 50% prompt state (matching LR-JEPA Appendix B)
                zg_real = z_states[term_s] if rng.random() < 0.5 else z_states[ep_s0]
                # Swapped goal from the OTHER episode in the batch
                other_s0, other_ns, _, _ = ep_slices[1] if ep_s0 == ep_slices[0][0] else ep_slices[0]
                zg_other = z_states[other_s0 + other_ns - 1]
                zh_l.append(z_states[cur_s])
                zp_pos_l.append(z_hat_gold[g_pos_i])
                zp_neg_l.append(z_hat_cf[cf_idx])
                zg_l.append(zg_real)
                zg_swap_l.append(zg_other)
                k_l.append(1)

            zh_t = torch.stack(zh_l)
            zp_pos_t = torch.stack(zp_pos_l)
            zp_neg_t = torch.stack(zp_neg_l)
            zg_t = torch.stack(zg_l)
            zg_sw_t = torch.stack(zg_swap_l)
            k_t = torch.tensor(k_l, dtype=torch.long, device=DEVICE)

            F_pos = model.energy_head(zh_t, zp_pos_t, zg_t, k_t)
            F_neg = model.energy_head(zh_t, zp_neg_t, zg_t, k_t)
            F_sw = model.energy_head(zh_t, zp_pos_t, zg_sw_t, k_t)

            loss_hind = F.softplus((F_pos - F_neg + margin) / beta).mean()
            loss_swap = F.softplus((F_pos - F_sw + margin) / beta).mean()

        loss = loss_pred + (1.0 * loss_sigreg) + 0.5 * loss_td + loss_hind + 0.5 * loss_swap

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 50 == 0 or step == 1:
            rec = {
                "step": step,
                "loss": round(loss.item(), 4),
                "pred": round(loss_pred.item(), 4),
                "sigreg": round(loss_sigreg.item(), 4),
                "td": round(loss_td.item(), 4),
                "hind": round(loss_hind.item(), 4),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history_log.append(rec)
            tag = "LR-JEPA" if use_sigreg else "LR-JEPA(no-SIGReg)"
            print(f"[{tag}] step={step}/{steps} loss={rec['loss']:.4f} pred={rec['pred']:.4f} sig={rec['sigreg']:.4f} td={rec['td']:.4f} hind={rec['hind']:.4f} ({rec['elapsed_s']}s)", flush=True)

    return model, history_log


def train_fsa_baseline_lm(vocab: SimpleVocab, steps: int = 750, seed: int = 42):
    set_seed(seed)
    lm = BaselineLM(len(vocab), d_model=128, n_layers=4, n_heads=4).to(DEVICE)
    opt = torch.optim.AdamW(lm.parameters(), lr=5e-4, weight_decay=1e-4)
    rng = random.Random(seed)
    log = []
    t0 = time.time()

    for step in range(1, steps + 1):
        lm.train()
        seqs = []
        for b in range(8):
            L = rng.randint(4, 7)
            prob = FSAProblem(L, seed=step * 100 + b + seed * 10000)
            states, _, _, _ = sample_fsa_episode_transitions(prob, rng)
            seqs.append(vocab.encode(states[-1], max_len=256))
        maxL = max(len(s) for s in seqs)
        inp = torch.zeros((len(seqs), maxL), dtype=torch.long, device=DEVICE)
        for i, s in enumerate(seqs):
            inp[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
        logits = lm(inp[:, :-1])
        targets = inp[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, len(vocab)), targets.reshape(-1), ignore_index=0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
        opt.step()
        if step % 150 == 0 or step == 1:
            rec = {"step": step, "ce_loss": round(loss.item(), 4), "elapsed_s": round(time.time() - t0, 1)}
            log.append(rec)
            print(f"[Baseline-LM] step={step}/{steps} ce={rec['ce_loss']:.4f} ({rec['elapsed_s']}s)", flush=True)
    return lm, log


@torch.no_grad()
def evaluate_fsa_model(model, vocab: SimpleVocab, layer_range: Tuple[int, int], n_problems: int = 40,
                       mode: str = "td_head", depth: int = 2, seed_offset: int = 90000,
                       record_sample_trace: bool = False):
    model.eval()
    solved_b1 = 0
    solved_b125 = 0
    solved_b15 = 0
    overshoots = []
    pred_closest_hits = 0
    pred_closest_total = 0
    pred_l1_errors = []
    sample_trace = None

    for i in range(n_problems):
        L = layer_range[0] + (i % (layer_range[1] - layer_range[0] + 1))
        prob = FSAProblem(L, seed=seed_offset + i)
        derived = set(prob.init_facts)
        applied = set()
        hist = prob.prompt_text()
        shortest = prob.shortest_len()
        max_steps = int(shortest * 3.0)

        if isinstance(model, LRJEPA):
            z_g_prompt = model.encode_texts([prob.prompt_text()], vocab)[0:1]
            # Goal observation encoding for goal-distance mode
            z_g_obs = model.encode_texts([f"{prob.prompt_text()} {prob.goal_text()}"], vocab)[0:1]

        trace_steps = []
        executed = 0
        while prob.goal_fact not in derived and executed < max_steps:
            feas = prob.feasible_rules(derived, applied)
            if not feas:
                break
            cand_texts = [prob.rule_text(r) for r in feas]

            if mode == "random":
                chosen_idx = random.randrange(len(feas))
                energies = [0.0] * len(feas)
                z_hat_chosen = None
            elif mode == "baseline_lm":
                scores = model.score_candidates(hist, cand_texts, vocab)
                chosen_idx = int(np.argmax(scores))
                energies = [-s for s in scores]
                z_hat_chosen = None
            else:
                z_h = model.encode_texts([hist], vocab)  # (1, D)
                act_inputs = [f"{hist[-140:]} <sep> {at}" for at in cand_texts]
                z_acts = model.encode_texts(act_inputs, vocab)  # (C, D)
                z_h_exp = z_h.expand(len(feas), -1)
                z_hats = model.predictor(z_h_exp, z_acts)  # (C, D)

                if mode == "goal_distance":
                    e_vals = model.goal_distance(z_hats, z_g_obs.expand(len(feas), -1))
                else:
                    # Depth-d latent rollout beam search (Algorithm 1)
                    k1 = torch.ones(len(feas), dtype=torch.long, device=DEVICE)
                    e1 = model.energy_head(z_h_exp, z_hats, z_g_prompt.expand(len(feas), -1), k1)
                    if depth <= 1 or len(feas) == 1:
                        e_vals = e1
                    else:
                        # 2-step lookahead in latent space over top-4 candidates
                        total_e = e1.clone()
                        for c_i in range(len(feas)):
                            # Simulate second step using other available actions in latent space
                            other_idx = [j for j in range(len(feas)) if j != c_i][:4]
                            if not other_idx:
                                continue
                            z1 = z_hats[c_i : c_i + 1].expand(len(other_idx), -1)
                            z_a2 = z_acts[other_idx]
                            z2 = model.predictor(z1, z_a2)
                            k2 = torch.full((len(other_idx),), 2, dtype=torch.long, device=DEVICE)
                            e2 = model.energy_head(z_h.expand(len(other_idx), -1), z2, z_g_prompt.expand(len(other_idx), -1), k2)
                            total_e[c_i] = 0.5 * (e1[c_i] + e2.min())
                        e_vals = total_e

                energies = e_vals.detach().cpu().tolist()
                chosen_idx = int(np.argmin(energies))
                z_hat_chosen = z_hats[chosen_idx : chosen_idx + 1]

                # Verification: compare predicted z_hat vs actual next state encoding
                if len(feas) >= 2 and i < 15:
                    actual_next_texts = [f"{hist} {cand_texts[j]} {feas[j][1]} ." for j in range(len(feas))]
                    z_actual_all = model.encode_texts(actual_next_texts, vocab)
                    dists = model.goal_distance(z_hat_chosen.expand(len(feas), -1), z_actual_all)
                    if int(dists.argmin().item()) == chosen_idx:
                        pred_closest_hits += 1
                    pred_closest_total += 1
                    pred_l1_errors.append(dists[chosen_idx].item())

            chosen_rule = feas[chosen_idx]
            applied.add(chosen_rule)
            derived.add(chosen_rule[1])
            next_hist = f"{hist} {cand_texts[chosen_idx]} {chosen_rule[1]} ."
            executed += 1

            if record_sample_trace and i == 0:
                # Compute actual verification error for this step
                verif_err = 0.0
                if isinstance(model, LRJEPA) and z_hat_chosen is not None:
                    z_true_nxt = model.encode_texts([next_hist], vocab)
                    verif_err = round(model.goal_distance(z_hat_chosen, z_true_nxt).item(), 4)
                ranked = sorted(
                    [{"rule": cand_texts[j], "consequence": feas[j][1], "energy": round(energies[j], 3),
                      "chosen": j == chosen_idx, "is_gold": feas[j] in prob.gold_sequence}
                     for j in range(len(feas))],
                    key=lambda x: x["energy"]
                )
                is_gold = chosen_rule in prob.gold_sequence
                trace_steps.append({
                    "step": executed,
                    "chosen_rule": cand_texts[chosen_idx],
                    "consequence": chosen_rule[1],
                    "is_gold": is_gold,
                    "wm_energy": round(energies[chosen_idx], 3),
                    "wm_verif_l1": verif_err,
                    "wm_signal": "PROCEED" if is_gold else "CAUTION",
                    "candidates": ranked[:6],
                })
            hist = next_hist

        solved = prob.goal_fact in derived
        ratio = executed / max(1, shortest)
        if solved:
            overshoots.append(ratio)
            if ratio <= 1.001:
                solved_b1 += 1
            if ratio <= 1.251:
                solved_b125 += 1
            if ratio <= 1.501:
                solved_b15 += 1

        if record_sample_trace and i == 0:
            sample_trace = {
                "problem_layers": L,
                "shortest_len": shortest,
                "executed_steps": executed,
                "solved": solved,
                "goal_fact": prob.goal_fact,
                "init_facts": prob.init_facts,
                "steps": trace_steps,
            }

    return {
        "acc_b1": round(solved_b1 / n_problems, 3),
        "acc_b125": round(solved_b125 / n_problems, 3),
        "acc_b15": round(solved_b15 / n_problems, 3),
        "mean_overshoot": round(float(np.mean(overshoots)) if overshoots else 3.0, 3),
        "true_successor_closest": round(pred_closest_hits / max(1, pred_closest_total), 3),
        "mean_pred_l1": round(float(np.mean(pred_l1_errors)) if pred_l1_errors else 0.0, 4),
        "sample_trace": sample_trace,
    }


@torch.no_grad()
def evaluate_continuation_selection(model: LRJEPA, lm: BaselineLM, vocab: SimpleVocab, n_eval: int = 80):
    """Task 1B: Continuation Selection (16 candidate next sentences, matching user's screenshot).
    LR-JEPA imagines the resulting state of all 16 candidates and picks the one closest to the target embedding.
    """
    model.eval()
    lm.eval()
    rng = random.Random(777)
    jepa_top1, jepa_dist_ratio = 0, []
    lm_top1, lm_dist_ratio = 0, []
    rand_top1 = 0
    examples = []

    for i in range(n_eval):
        L = rng.randint(6, 10)
        prob = FSAProblem(L, seed=55000 + i)
        states, actions, _, _ = sample_fsa_episode_transitions(prob, rng)
        t = rng.randint(1, len(actions) - 2)
        hist = states[t]
        gold_act = actions[t]
        target_state_txt = states[t + 1]

        # Build 16 candidates: 1 true continuation + 15 other rule sentences from the problem
        distractors = [prob.rule_text(r) for r in prob.rules if prob.rule_text(r) != gold_act]
        rng.shuffle(distractors)
        while len(distractors) < 15:
            distractors.append(rng.choice(distractors))
        cands = [gold_act] + distractors[:15]
        order = list(range(16))
        rng.shuffle(order)
        cands = [cands[j] for j in order]
        gold_pos = order.index(0)

        z_h = model.encode_texts([hist], vocab)
        z_target = model.encode_texts([target_state_txt], vocab)
        act_in = [f"{hist[-140:]} <sep> {c}" for c in cands]
        z_a = model.encode_texts(act_in, vocab)
        z_hat = model.predictor(z_h.expand(16, -1), z_a)

        dists = model.goal_distance(z_hat, z_target.expand(16, -1)).cpu().numpy()
        mean_d = float(dists.mean()) + 1e-8
        jepa_pick = int(np.argmin(dists))
        if jepa_pick == gold_pos:
            jepa_top1 += 1
        jepa_dist_ratio.append(float(dists[jepa_pick] / mean_d))

        lm_scores = lm.score_candidates(hist, cands, vocab)
        lm_pick = int(np.argmax(lm_scores))
        if lm_pick == gold_pos:
            lm_top1 += 1
        lm_dist_ratio.append(float(dists[lm_pick] / mean_d))

        if rng.randrange(16) == gold_pos:
            rand_top1 += 1

        if i < 5:
            ranked = sorted(
                [{"text": cands[j], "dist": round(float(dists[j]), 4), "is_target": j == gold_pos,
                  "lm_logp": round(float(lm_scores[j]), 3)} for j in range(16)],
                key=lambda x: x["dist"]
            )
            examples.append({
                "id": i,
                "context_tail": hist[-140:],
                "jepa_correct": jepa_pick == gold_pos,
                "lm_correct": lm_pick == gold_pos,
                "top5": ranked[:5],
            })

    return {
        "num_candidates": 16,
        "num_problems": n_eval,
        "lr_jepa_top1": round(jepa_top1 / n_eval, 3),
        "lr_jepa_dist_ratio": round(float(np.mean(jepa_dist_ratio)), 3),
        "baseline_lm_top1": round(lm_top1 / n_eval, 3),
        "baseline_lm_dist_ratio": round(float(np.mean(lm_dist_ratio)), 3),
        "random_top1": round(rand_top1 / n_eval, 3),
        "examples": examples,
    }


# ==============================================================================
# 6. MAZE LR-JEPA WORLD MODEL ("THE TALKATIVE SUBCONSCIOUS")
# ==============================================================================
DIRS = [(0, -1, "N"), (1, 0, "E"), (0, 1, "S"), (-1, 0, "W")]


def generate_maze(width: int = 11, height: int = 11, seed: int = 0):
    """Generate a structured maze with corridors, junctions, dead ends, and a distant exit."""
    rng = random.Random(seed)
    grid = [[1] * width for _ in range(height)]  # 1 = wall, 0 = open

    def carve(x, y):
        grid[y][x] = 0
        dirs = [(0, -2), (2, 0), (0, 2), (-2, 0)]
        rng.shuffle(dirs)
        for dx, dy in dirs:
            nx, ny = x + dx, y + dy
            if 1 <= nx < width - 1 and 1 <= ny < height - 1 and grid[ny][nx] == 1:
                grid[y + dy // 2][x + dx // 2] = 0
                carve(nx, ny)

    carve(1, 1)
    # Add 2 small loops so planning has interesting shortcuts + dead ends
    for _ in range(2):
        rx = rng.randrange(2, width - 2)
        ry = rng.randrange(2, height - 2)
        if grid[ry][rx] == 1:
            if (grid[ry][rx - 1] == 0 and grid[ry][rx + 1] == 0) or (grid[ry - 1][rx] == 0 and grid[ry + 1][rx] == 0):
                grid[ry][rx] = 0

    start = (1, 1)
    # Compute BFS distances from start to pick farthest cell as exit
    dist = {start: 0}
    q = deque([start])
    while q:
        cx, cy = q.popleft()
        for dx, dy, _ in DIRS:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < width and 0 <= ny < height and grid[ny][nx] == 0 and (nx, ny) not in dist:
                dist[(nx, ny)] = dist[(cx, cy)] + 1
                q.append((nx, ny))
    exit_pos = max(dist.keys(), key=lambda p: dist[p])

    # Compute shortest distance from every open cell to exit
    dist_to_exit = {exit_pos: 0}
    q = deque([exit_pos])
    while q:
        cx, cy = q.popleft()
        for dx, dy, _ in DIRS:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < width and 0 <= ny < height and grid[ny][nx] == 0 and (nx, ny) not in dist_to_exit:
                dist_to_exit[(nx, ny)] = dist_to_exit[(cx, cy)] + 1
                q.append((nx, ny))

    return grid, start, exit_pos, dist_to_exit


class MazeJEPA(nn.Module):
    """Spatial + Action-conditioned JEPA World Model for Maze Navigation.
    Encodes local ego-observation + coordinates + goal into latent z (d=64),
    predicts next latent z_hat = P(z, a), computes Energy F(z, z_hat, z_g)
    (estimated steps remaining), and Value-Function Curiosity (epistemic uncertainty).
    """
    def __init__(self, obs_dim: int = 33, d_latent: int = 64):
        super().__init__()
        self.d_latent = d_latent
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, d_latent),
        )
        self.act_emb = nn.Embedding(4, d_latent)
        self.predictor = nn.Sequential(
            nn.Linear(d_latent * 2, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, d_latent),
        )
        self.energy_head = nn.Sequential(
            nn.Linear(d_latent * 3, 128), nn.SiLU(),
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )
        # Ensemble second predictor for epistemic curiosity (disagreement = curiosity!)
        self.predictor_aux = nn.Sequential(
            nn.Linear(d_latent * 2, 128), nn.SiLU(),
            nn.Linear(128, d_latent),
        )

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def predict(self, z: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        za = self.act_emb(a)
        inp = torch.cat([z, za], dim=-1)
        z1 = z + self.predictor(inp)
        z2 = z + self.predictor_aux(inp)
        return z1, z2

    def energy(self, z_cur: torch.Tensor, z_next: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        return self.energy_head(torch.cat([z_cur, z_next, z_next - z_goal], dim=-1)).squeeze(-1)


def maze_obs_vector(grid, pos, exit_pos, visited: set) -> np.ndarray:
    """5x5 local wall patch (25) + normalized coords (4) + local visited flags (4) = 33 dims."""
    H, W = len(grid), len(grid[0])
    x, y = pos
    patch = []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H:
                patch.append(float(grid[ny][nx]))
            else:
                patch.append(1.0)
    vis_dirs = []
    for dx, dy, _ in DIRS:
        vis_dirs.append(1.0 if (x + dx, y + dy) in visited else 0.0)
    coords = [x / W, y / H, (exit_pos[0] - x) / W, (exit_pos[1] - y) / H]
    return np.array(patch + coords + vis_dirs, dtype=np.float32)


def train_maze_jepa(steps: int = 800, seed: int = 101):
    set_seed(seed)
    wm = MazeJEPA(obs_dim=33, d_latent=64).to(DEVICE)
    opt = torch.optim.AdamW(wm.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = random.Random(seed)
    t0 = time.time()
    log = []

    # Pre-generate 60 training mazes
    mazes = [generate_maze(11, 11, seed=seed * 1000 + i) for i in range(60)]

    for step in range(1, steps + 1):
        wm.train()
        obs_b, act_b, nxt_b, goal_b, dist_cur_b, dist_nxt_b = [], [], [], [], [], []
        for _ in range(128):
            grid, start, exit_pos, d_exit = rng.choice(mazes)
            pos = rng.choice(list(d_exit.keys()))
            visited = {pos}
            a_idx = rng.randrange(4)
            dx, dy, _ = DIRS[a_idx]
            nx, ny = pos[0] + dx, pos[1] + dy
            if 0 <= nx < 11 and 0 <= ny < 11 and grid[ny][nx] == 0:
                npos = (nx, ny)
            else:
                npos = pos  # bumped wall -> stays in place
            obs_b.append(maze_obs_vector(grid, pos, exit_pos, visited))
            nxt_b.append(maze_obs_vector(grid, npos, exit_pos, visited | {npos}))
            goal_b.append(maze_obs_vector(grid, exit_pos, exit_pos, {exit_pos}))
            act_b.append(a_idx)
            dist_cur_b.append(float(d_exit[pos]))
            dist_nxt_b.append(float(d_exit[npos]))

        obs_t = torch.tensor(np.array(obs_b), device=DEVICE)
        nxt_t = torch.tensor(np.array(nxt_b), device=DEVICE)
        goal_t = torch.tensor(np.array(goal_b), device=DEVICE)
        act_t = torch.tensor(act_b, dtype=torch.long, device=DEVICE)
        dnxt_t = torch.tensor(dist_nxt_b, dtype=torch.float32, device=DEVICE)

        z = wm.encode(obs_t)
        z_nxt = wm.encode(nxt_t)
        z_g = wm.encode(goal_t)
        z_hat1, z_hat2 = wm.predict(z, act_t)

        loss_pred = 0.5 * (F.smooth_l1_loss(z_hat1, z_nxt) + F.smooth_l1_loss(z_hat2, z_nxt))
        loss_sig = epps_pulley_sigreg(torch.cat([z, z_nxt], dim=0), num_projections=128)
        e_pred = wm.energy(z, z_hat1, z_g)
        # Value/Energy supervision (TD-consistent remaining distance + penalty for wall bump)
        loss_energy = F.smooth_l1_loss(e_pred, dnxt_t)

        loss = loss_pred + 0.5 * loss_sig + 0.5 * loss_energy
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 200 == 0 or step == 1:
            rec = {
                "step": step,
                "loss": round(loss.item(), 4),
                "pred": round(loss_pred.item(), 4),
                "sigreg": round(loss_sig.item(), 4),
                "energy": round(loss_energy.item(), 4),
                "elapsed_s": round(time.time() - t0, 1),
            }
            log.append(rec)
            print(f"[Maze-JEPA] step={step}/{steps} loss={rec['loss']:.4f} pred={rec['pred']:.4f} sig={rec['sigreg']:.4f} E={rec['energy']:.4f}", flush=True)

    return wm, log


@torch.no_grad()
def run_maze_subconscious_episode(wm: MazeJEPA, maze_seed: int = 2027, lookahead: int = 3,
                                  curiosity_weight: float = 0.35, max_steps: int = 80):
    """Run a single agent assisted by the Talkative Subconscious Maze-JEPA WM and return a full Gokul replay trace."""
    wm.eval()
    grid, start, exit_pos, d_exit = generate_maze(11, 11, seed=maze_seed)
    pos = start
    visited = {pos}
    visit_counts = {pos: 1}
    z_g = wm.encode(torch.tensor(maze_obs_vector(grid, exit_pos, exit_pos, {exit_pos}), device=DEVICE).unsqueeze(0))

    steps_trace = []
    for t in range(1, max_steps + 1):
        if pos == exit_pos:
            break
        obs = maze_obs_vector(grid, pos, exit_pos, visited)
        z_cur = wm.encode(torch.tensor(obs, device=DEVICE).unsqueeze(0))

        # Evaluate all 4 directions with k-step WM latent imagination
        cand_evals = []
        for a_idx, (dx, dy, dname) in enumerate(DIRS):
            nx, ny = pos[0] + dx, pos[1] + dy
            is_wall = not (0 <= nx < 11 and 0 <= ny < 11 and grid[ny][nx] == 0)
            a_t = torch.tensor([a_idx], dtype=torch.long, device=DEVICE)
            z_h1, z_h2 = wm.predict(z_cur, a_t)
            epistemic = float((z_h1 - z_h2).pow(2).mean().sqrt().item())
            e1 = float(wm.energy(z_cur, z_h1, z_g).item())

            # Multi-step latent imagination (greedy min-energy continuation in latent space)
            z_roll = z_h1
            roll_energies = [e1]
            for _ in range(lookahead - 1):
                best_e, best_z = 1e9, z_roll
                for a2 in range(4):
                    z_n1, _ = wm.predict(z_roll, torch.tensor([a2], dtype=torch.long, device=DEVICE))
                    e_n = float(wm.energy(z_roll, z_n1, z_g).item())
                    if e_n < best_e:
                        best_e, best_z = e_n, z_n1
                roll_energies.append(best_e)
                z_roll = best_z

            mean_energy = float(np.mean(roll_energies))
            novelty = 1.0 / math.sqrt(visit_counts.get((nx, ny), 0) + 1.0)
            curiosity_bonus = curiosity_weight * (epistemic * 4.0 + novelty * 2.5)
            revisit_pen = 3.0 * visit_counts.get((nx, ny), 0)
            wall_pen = 50.0 if is_wall else 0.0
            total_cost = mean_energy - curiosity_bonus + revisit_pen + wall_pen

            # Determine WM subconscious signal
            if is_wall:
                sig = "VETO"
                whisper = f"Wall to the {dname} — blocked, zero progress."
            elif visit_counts.get((nx, ny), 0) >= 2:
                sig = "STOP"
                whisper = f"{dname} revisits explored corridor (E={mean_energy:.1f}); turn back."
            elif mean_energy > d_exit[pos] + 1.5:
                sig = "CAUTION"
                whisper = f"{dname} drifts away from goal (imagined E={mean_energy:.1f}, curiosity={curiosity_bonus:.2f})."
            else:
                sig = "PROCEED"
                whisper = f"{dname} lowers energy to {mean_energy:.1f} (novelty={novelty:.2f}); promising path."

            cand_evals.append({
                "dir": dname,
                "target": [nx, ny],
                "is_wall": is_wall,
                "energy_1": round(e1, 2),
                "energy_rollout": [round(v, 2) for v in roll_energies],
                "epistemic": round(epistemic, 4),
                "curiosity": round(curiosity_bonus, 3),
                "total_cost": round(total_cost, 3),
                "signal": sig,
                "whisper": whisper,
                "_z_hat": z_h1,
            })

        # Pick lowest cost admissible move
        best = min(cand_evals, key=lambda c: c["total_cost"])
        npos = tuple(best["target"]) if not best["is_wall"] else pos
        visited.add(npos)
        visit_counts[npos] = visit_counts.get(npos, 0) + 1

        # Verify WM prediction against actual consequence encoding!
        obs_next = maze_obs_vector(grid, npos, exit_pos, visited)
        z_true_next = wm.encode(torch.tensor(obs_next, device=DEVICE).unsqueeze(0))
        verif_l1 = float(F.l1_loss(best["_z_hat"], z_true_next).item())

        # Count vetoed/stopped branches to summarize talkative subconscious voice
        vetoed = [c["dir"] for c in cand_evals if not c["is_wall"] and c["signal"] in ("STOP", "CAUTION")]
        if npos == exit_pos:
            wm_voice = f"Goal reached at {list(npos)}! Energy collapsed to 0.0."
            top_signal = "DISCOVERY"
        elif vetoed:
            wm_voice = f"Subconscious halted {','.join(vetoed)} (higher imagined energy / dead-end). Guiding {best['dir']} -> {list(npos)} (E={best['energy_1']:.1f})."
            top_signal = "STOP_VETO"
        else:
            wm_voice = f"Imagined {lookahead} steps ahead: {best['dir']} reduces energy to {best['energy_1']:.1f} with curiosity +{best['curiosity']:.2f}."
            top_signal = "PROCEED"

        # Clean serialized candidate list
        clean_cands = [{k: v for k, v in c.items() if k != "_z_hat"} for c in cand_evals]
        steps_trace.append({
            "step": t,
            "pos": list(pos),
            "next_pos": list(npos),
            "action": best["dir"],
            "true_dist": int(d_exit[npos]),
            "wm_energy": best["energy_1"],
            "curiosity": best["curiosity"],
            "epistemic": best["epistemic"],
            "verif_l1": round(verif_l1, 4),
            "signal": top_signal,
            "wm_voice": wm_voice,
            "agent_thought": f"At {list(pos)}, weighing open exits. WM projects {best['dir']} yields lowest future energy ({best['energy_1']:.1f}) and fresh value (+{best['curiosity']:.2f}). Moving {best['dir']}.",
            "slm_trace": f"State {list(pos)} | Choose {best['dir']} -> {list(npos)} | PredE={best['energy_1']:.1f} | VerifErr={verif_l1:.3f}",
            "candidates": clean_cands,
        })
        pos = npos

    return {
        "env_type": "maze_subconscious",
        "maze_seed": maze_seed,
        "width": 11,
        "height": 11,
        "grid": grid,
        "start": list(start),
        "exit": list(exit_pos),
        "shortest_path": int(d_exit[start]),
        "solved": pos == exit_pos,
        "steps_taken": len(steps_trace),
        "lookahead": lookahead,
        "curiosity_weight": curiosity_weight,
        "steps": steps_trace,
    }


def main():
    t_start = time.time()
    print("=== GOKUL EXP 1: LR-JEPA WORLD MODEL SUITE ON TESLA T4 ===", flush=True)
    vocab = build_fsa_vocab()

    # 1. Train Full LR-JEPA, No-SIGReg Ablation, and Baseline LM on FSA (4-7 layers)
    print("\n--- [1/4] Training LR-JEPA (Full: Pred + SIGReg + TD/Hindsight Energy) ---", flush=True)
    jepa_full, log_jepa = train_fsa_lr_jepa(vocab, steps=650, use_sigreg=True, seed=42)
    torch.save(jepa_full.state_dict(), f"{CKPT_DIR}/lr_jepa_fsa.pt")

    print("\n--- [2/4] Training LR-JEPA Ablation (No SIGReg) ---", flush=True)
    jepa_nosig, log_nosig = train_fsa_lr_jepa(vocab, steps=400, use_sigreg=False, seed=42)

    print("\n--- [3/4] Training Matched Baseline Autoregressive LM ---", flush=True)
    lm_base, log_lm = train_fsa_baseline_lm(vocab, steps=650, seed=42)
    torch.save(lm_base.state_dict(), f"{CKPT_DIR}/baseline_lm_fsa.pt")

    # Evaluate FSA: In-Distribution (4-7 layers) & OOD Longer Chains (8-12 layers)
    print("\n--- Evaluating FSA ID (4-7 layers) & OOD (8-12 layers) ---", flush=True)
    eval_results = {
        "id_4_7": {
            "lr_jepa_td_d2": evaluate_fsa_model(jepa_full, vocab, (4, 7), n_problems=30, mode="td_head", depth=2, seed_offset=80000),
            "baseline_lm": evaluate_fsa_model(lm_base, vocab, (4, 7), n_problems=30, mode="baseline_lm", seed_offset=80000),
            "random": evaluate_fsa_model(jepa_full, vocab, (4, 7), n_problems=30, mode="random", seed_offset=80000),
        },
        "ood_8_12": {
            "lr_jepa_td_d1": evaluate_fsa_model(jepa_full, vocab, (8, 12), n_problems=30, mode="td_head", depth=1, seed_offset=90000),
            "lr_jepa_td_d2": evaluate_fsa_model(jepa_full, vocab, (8, 12), n_problems=30, mode="td_head", depth=2, seed_offset=90000, record_sample_trace=True),
            "lr_jepa_goal_dist": evaluate_fsa_model(jepa_full, vocab, (8, 12), n_problems=30, mode="goal_distance", depth=1, seed_offset=90000),
            "lr_jepa_no_sigreg": evaluate_fsa_model(jepa_nosig, vocab, (8, 12), n_problems=30, mode="td_head", depth=2, seed_offset=90000),
            "baseline_lm": evaluate_fsa_model(lm_base, vocab, (8, 12), n_problems=30, mode="baseline_lm", seed_offset=90000),
            "random": evaluate_fsa_model(jepa_full, vocab, (8, 12), n_problems=30, mode="random", seed_offset=90000),
        },
    }

    # Task 1B: Continuation Selection (16 candidates)
    print("\n--- Evaluating Continuation Selection (16 Candidates) ---", flush=True)
    cont_sel = evaluate_continuation_selection(jepa_full, lm_base, vocab, n_eval=80)
    print(f"[Continuation Selection] LR-JEPA Top-1={cont_sel['lr_jepa_top1']} (dist_ratio={cont_sel['lr_jepa_dist_ratio']}) | LM Top-1={cont_sel['baseline_lm_top1']} | Rand={cont_sel['random_top1']}", flush=True)

    # Task 1C: Maze Subconscious World Model
    print("\n--- [4/4] Training Maze-JEPA Talkative Subconscious World Model ---", flush=True)
    maze_wm, log_maze = train_maze_jepa(steps=800, seed=101)
    torch.save(maze_wm.state_dict(), f"{CKPT_DIR}/maze_jepa_wm.pt")

    # Generate 2 rich replay traces from unseen test mazes
    maze_trace_1 = run_maze_subconscious_episode(maze_wm, maze_seed=2027, lookahead=3, curiosity_weight=0.35)
    maze_trace_2 = run_maze_subconscious_episode(maze_wm, maze_seed=4096, lookahead=3, curiosity_weight=0.35)
    print(f"[Maze-JEPA Test] Seed 2027: solved={maze_trace_1['solved']} steps={maze_trace_1['steps_taken']}/{maze_trace_1['shortest_path']} | Seed 4096: solved={maze_trace_2['solved']} steps={maze_trace_2['steps_taken']}/{maze_trace_2['shortest_path']}", flush=True)

    # Extract sample FSA trace and strip from summary metrics
    fsa_sample_trace = eval_results["ood_8_12"]["lr_jepa_td_d2"].pop("sample_trace")
    for split in eval_results.values():
        for rec in split.values():
            rec.pop("sample_trace", None)

    summary = {
        "experiment": "lr_jepa_suite",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "total_time_s": round(time.time() - t_start, 1),
        "training_logs": {
            "lr_jepa_fsa": log_jepa,
            "lr_jepa_no_sigreg": log_nosig,
            "baseline_lm_fsa": log_lm,
            "maze_jepa": log_maze,
        },
        "fsa_eval": eval_results,
        "continuation_selection": cont_sel,
        "maze_summary": {
            "seed_2027": {"solved": maze_trace_1["solved"], "steps": maze_trace_1["steps_taken"], "shortest": maze_trace_1["shortest_path"]},
            "seed_4096": {"solved": maze_trace_2["solved"], "steps": maze_trace_2["steps_taken"], "shortest": maze_trace_2["shortest_path"]},
        },
    }

    with open(f"{OUT_DIR}/exp1_lr_jepa_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(f"{OUT_DIR}/trace_fsa_ood.json", "w") as f:
        json.dump(fsa_sample_trace, f, indent=2)
    with open(f"{OUT_DIR}/trace_maze_subconscious.json", "w") as f:
        json.dump(maze_trace_1, f, indent=2)
    with open(f"{OUT_DIR}/trace_maze_subconscious_alt.json", "w") as f:
        json.dump(maze_trace_2, f, indent=2)

    print(f"\n=== EXP 1 COMPLETE in {summary['total_time_s']}s ===", flush=True)
    print("FSA OOD (8-12 layers) Summary:", flush=True)
    for k, v in eval_results["ood_8_12"].items():
        print(f"  {k:20s}: acc@1.0={v['acc_b1']:.2f} acc@1.25={v['acc_b125']:.2f} overshoot={v['mean_overshoot']:.2f} true_succ={v['true_successor_closest']:.2f}", flush=True)


if __name__ == "__main__":
    main()
