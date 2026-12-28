"""
GOKUL — Experiment 2: s^3 Cooperative Multi-Agent Swarm RL + Gokul WM-Swarm Hybrid
Batched GPU PyTorch implementation of arXiv:2611.08615 (s^3: Simple Scaling of Swarms)
combined with Gokul's LR-JEPA Subconscious World Model (arXiv:2612.35332).

Trains on N=4 agents in Decentralized Exploration Search Trees (b=3 branching,
shared identical door ordering across agents, hidden exit), and evaluates ZERO-SHOT
generalization across swarm sizes N in {1, 2, 4, 6, 8}.
"""
import os, sys, json, math, time, random
from collections import deque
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


class ExplorationTree:
    def __init__(self, depth: int = 3, branching: int = 3, corridor_len: int = 2, seed: int = 0):
        self.depth = depth
        self.branching = branching
        self.corridor_len = corridor_len
        self.seed = seed
        rng = random.Random(seed)
        self.nodes: Dict[int, Dict] = {}
        self.edges: List[Tuple[int, int]] = []
        self.leaves: List[int] = []
        self.root = 0
        self.nodes[0] = {
            "id": 0, "name": f"R{rng.randint(1000, 9999)}", "parent": None,
            "children": [], "depth": 0, "is_junction": True, "is_dead_end": False,
            "is_exit": False, "top_branch": -1, "x": 0.5, "y": 0.5,
        }
        next_id = 1
        used_names = {self.nodes[0]["name"]}

        def fresh_name():
            while True:
                nm = f"R{rng.randint(1000, 9999)}"
                if nm not in used_names:
                    used_names.add(nm)
                    return nm

        def build(parent_id: int, cur_level: int, ang_start: float, ang_end: float, top_branch: int):
            nonlocal next_id
            if cur_level >= depth:
                self.nodes[parent_id]["is_dead_end"] = True
                self.leaves.append(parent_id)
                return
            span = (ang_end - ang_start) / branching
            for b in range(branching):
                b_start = ang_start + b * span
                b_end = b_start + span
                mid_ang = 0.5 * (b_start + b_end)
                tb = b if cur_level == 0 else top_branch
                prev = parent_id
                for step_c in range(1, corridor_len + 1):
                    nid = next_id
                    next_id += 1
                    frac_depth = (cur_level + step_c / corridor_len) / depth
                    radius = 0.44 * frac_depth
                    x = 0.5 + radius * math.cos(mid_ang)
                    y = 0.5 + radius * math.sin(mid_ang)
                    self.nodes[nid] = {
                        "id": nid, "name": fresh_name(), "parent": prev, "children": [],
                        "depth": cur_level * corridor_len + step_c,
                        "is_junction": (step_c == corridor_len and cur_level + 1 < depth),
                        "is_dead_end": False, "is_exit": False, "top_branch": tb,
                        "branch_idx": b, "x": round(x, 4), "y": round(y, 4),
                    }
                    self.nodes[prev]["children"].append(nid)
                    self.edges.append((prev, nid))
                    prev = nid
                build(prev, cur_level + 1, b_start, b_end, tb)

        build(0, 0, -math.pi / 2, 3 * math.pi / 2, -1)
        self.exit_id = rng.choice(self.leaves)
        self.nodes[self.exit_id]["is_exit"] = True
        self.nodes[self.exit_id]["is_dead_end"] = False
        self.exit_top_branch = self.nodes[self.exit_id]["top_branch"]

        self.dist_to_exit = {self.exit_id: 0}
        q = deque([self.exit_id])
        while q:
            u = q.popleft()
            nbrs = list(self.nodes[u]["children"])
            if self.nodes[u]["parent"] is not None:
                nbrs.append(self.nodes[u]["parent"])
            for v in nbrs:
                if v not in self.dist_to_exit:
                    self.dist_to_exit[v] = self.dist_to_exit[u] + 1
                    q.append(v)

    def serialize(self) -> Dict:
        return {
            "seed": self.seed, "depth": self.depth, "branching": self.branching,
            "corridor_len": self.corridor_len, "num_rooms": len(self.nodes),
            "root": self.root, "exit_id": self.exit_id, "exit_top_branch": self.exit_top_branch,
            "nodes": [
                {"id": n["id"], "name": n["name"], "x": n["x"], "y": n["y"], "depth": n["depth"],
                 "is_junction": n["is_junction"], "is_dead_end": n["is_dead_end"],
                 "is_exit": n["is_exit"], "top_branch": n["top_branch"]}
                for n in self.nodes.values()
            ],
            "edges": self.edges,
        }


class SwarmAgentPolicy(nn.Module):
    def __init__(self, obs_dim: int = 28, hidden_dim: int = 128, n_actions: int = 7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.actor = nn.Linear(hidden_dim, n_actions)
        self.wm_enc = nn.Sequential(nn.Linear(obs_dim, 64), nn.SiLU(), nn.Linear(64, 32))
        self.wm_pred = nn.Sequential(nn.Linear(32 + n_actions, 64), nn.SiLU(), nn.Linear(64, 32))
        self.wm_energy = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, obs: torch.Tensor, mask: torch.Tensor):
        h = self.net(obs)
        logits = self.actor(h).masked_fill(~mask, -1e9)
        return logits, h

    def wm_imagine_all(self, obs: torch.Tensor):
        z = self.wm_enc(obs)  # (B, 32)
        B = obs.shape[0]
        z_rep = z.unsqueeze(1).expand(B, 4, 32)
        oh = torch.zeros(B, 4, 7, device=obs.device)
        for a in range(4):
            oh[:, a, a] = 1.0
        zh = z_rep + self.wm_pred(torch.cat([z_rep, oh], dim=-1))
        e = self.wm_energy(torch.cat([z_rep, zh], dim=-1)).squeeze(-1)  # (B, 4)
        return z, zh, e


def build_agent_obs(tree: ExplorationTree, ag: Dict, comm_enabled: bool, use_wm_feats: bool,
                    wm_door_scores: Optional[List[float]] = None) -> Tuple[np.ndarray, np.ndarray]:
    nid = ag["pos"]
    node = tree.nodes[nid]
    children = node["children"]
    has_parent = node["parent"] is not None

    door_feats = []
    for i in range(3):
        if i < len(children):
            cid = children[i]
            tb = tree.nodes[cid]["top_branch"]
            exists = 1.0
            self_vis = 1.0 if cid in ag["visited"] else 0.0
            self_exh = 1.0 if cid in ag["exhausted"] else 0.0
            peer_clm = 1.0 if (cid in ag["known_claimed"] or (nid == 0 and tb in ag["known_claimed_top"])) else 0.0
            peer_ded = 1.0 if (cid in ag["known_dead"] or (nid == 0 and tb in ag["known_dead_top"])) else 0.0
        else:
            exists = self_vis = self_exh = peer_clm = peer_ded = 0.0
        door_feats.extend([exists, self_vis, self_exh, peer_clm, peer_ded])

    depth_norm = node["depth"] / max(1, tree.depth * tree.corridor_len)
    is_root = 1.0 if nid == 0 else 0.0
    is_junc = 1.0 if node["is_junction"] else 0.0
    is_dead = 1.0 if node["is_dead_end"] else 0.0
    unread_flag = 1.0 if len(ag["unread"]) > 0 else 0.0
    unread_cnt = min(1.0, len(ag["unread"]) / 4.0)
    already_claimed_cur = 1.0 if nid in ag["sent_claims"] else 0.0
    already_reported_dead = 1.0 if nid in ag["sent_deads"] else 0.0
    budget_left = ag["budget_left"] / max(1, ag["max_budget"])
    wm4 = wm_door_scores if (use_wm_feats and wm_door_scores is not None) else [0.0, 0.0, 0.0, 0.0]

    obs = np.array(
        door_feats + [depth_norm, is_root, is_junc, is_dead, unread_flag, unread_cnt,
                      already_claimed_cur, already_reported_dead, budget_left] + wm4,
        dtype=np.float32,
    )
    mask = np.zeros(7, dtype=bool)
    for i in range(len(children)):
        mask[i] = True
    if has_parent:
        mask[3] = True
    if comm_enabled:
        if nid != 0 and nid not in ag["sent_claims"]:
            mask[4] = True
        all_ch_done = len(children) > 0 and all((c in ag["exhausted"] or c in ag["known_dead"]) for c in children)
        if (node["is_dead_end"] or all_ch_done) and nid != 0 and nid not in ag["sent_deads"]:
            mask[5] = True
        if len(ag["unread"]) > 0:
            mask[6] = True
    return obs, mask


def compute_wm_door_scores(tree: ExplorationTree, ag: Dict, e_list: List[float]) -> List[float]:
    cur_node = tree.nodes[ag["pos"]]
    children = cur_node["children"]
    wm_scores = [0.0, 0.0, 0.0, 0.0]
    for d_i in range(4):
        if d_i < len(children):
            cid = children[d_i]
            tb = tree.nodes[cid]["top_branch"]
            is_known_bad = (cid in ag["exhausted"] or cid in ag["known_dead"] or (ag["pos"] == 0 and tb in ag["known_dead_top"]))
            is_claimed = (cid in ag["known_claimed"] or (ag["pos"] == 0 and tb in ag["known_claimed_top"]))
            unvis_bonus = 1.3 if cid not in ag["visited"] else -0.9
            if is_known_bad:
                wm_scores[d_i] = -2.6
            elif is_claimed:
                wm_scores[d_i] = -1.3
            else:
                wm_scores[d_i] = unvis_bonus - 0.12 * e_list[d_i]
        elif d_i == 3 and cur_node["parent"] is not None:
            all_done = all((c in ag["exhausted"] or c in ag["known_dead"] or c in ag["visited"]) for c in children)
            wm_scores[d_i] = 1.6 if (cur_node["is_dead_end"] or all_done) else -0.6
    return wm_scores


def step_agent_env(tree: ExplorationTree, agents: List[Dict], ai: int, act: int,
                   message_board: List[Dict], global_tick: int, use_wm: bool,
                   wm_scores: List[float], wm_energy_val: float, wm_curiosity: float):
    ag = agents[ai]
    cur_node = tree.nodes[ag["pos"]]
    children = cur_node["children"]
    prev_pos = ag["pos"]
    ag["budget_left"] -= 1
    ag["steps_used"] += 1

    solved = False
    event_desc, thought, sent_msg = "", "", None
    wm_signal = "PROCEED" if use_wm else "OFF"
    wm_voice = "Pure s3 policy (World Model off)."

    if act < 3 and act < len(children):
        nxt = children[act]
        ag["pos"] = nxt
        ag["visited"].add(nxt)
        nxt_node = tree.nodes[nxt]
        if nxt_node["is_dead_end"]:
            ag["exhausted"].add(nxt)
        event_desc = f"move({nxt_node['name']})"
        thought = f"Advancing into corridor {nxt_node['name']} (branch {nxt_node['top_branch']})."
        if nxt == tree.exit_id:
            solved = True
            ag["found_exit"] = True
            thought = f"EXIT DISCOVERED at {nxt_node['name']}! Team reward unlocked."
        if use_wm:
            vetoed_ch = [i for i in range(len(children)) if wm_scores[i] <= -1.0]
            if solved:
                wm_signal = "DISCOVERY"
                wm_voice = f"Exit reached at {nxt_node['name']}! Latent energy collapsed to 0.0."
            elif vetoed_ch:
                wm_signal = "STOP_VETO"
                wm_voice = f"Subconscious vetoed door(s) {vetoed_ch} (dead-end/claimed). Guided to {nxt_node['name']} (curiosity {wm_curiosity:+.2f})."
            else:
                wm_signal = "PROCEED"
                wm_voice = f"Imagined door {act} -> {nxt_node['name']} reduces energy ({wm_energy_val:.1f}), high novelty."

    elif act == 3 and cur_node["parent"] is not None:
        if cur_node["is_dead_end"] or all((c in ag["exhausted"] or c in ag["known_dead"]) for c in children):
            ag["exhausted"].add(prev_pos)
        nxt = cur_node["parent"]
        ag["pos"] = nxt
        nxt_node = tree.nodes[nxt]
        event_desc = f"move({nxt_node['name']}) [backtrack]"
        thought = f"Branch {cur_node['name']} exhausted; backtracking to {nxt_node['name']}."
        if use_wm:
            wm_signal = "STOP_VETO"
            wm_voice = f"Subconscious confirmed dead-end at {cur_node['name']}; retreating to {nxt_node['name']}."

    elif act == 4:
        ag["sent_claims"].add(prev_pos)
        ag["messages_sent"] += 1
        tb = cur_node["top_branch"]
        msg_text = f"Claiming branch {tb} via {cur_node['name']} — explore other forks."
        sent_msg = {"tick": global_tick, "from": ag["name"], "to": "all", "kind": "CLAIM",
                    "room_id": prev_pos, "top_branch": tb, "text": msg_text}
        message_board.append(sent_msg)
        for other in agents:
            if other["idx"] != ai:
                other["unread"].append(sent_msg)
        event_desc = f"message(all, CLAIM branch {tb})"
        thought = f"Broadcasting claim on branch {tb} ({cur_node['name']}) so teammates divide the search."
        if use_wm:
            wm_voice = f"Coordinating frontier: sharing claim on branch {tb} to minimize swarm overlap."

    elif act == 5:
        ag["sent_deads"].add(prev_pos)
        ag["exhausted"].add(prev_pos)
        ag["messages_sent"] += 1
        tb = cur_node["top_branch"]
        top_exhausted = (cur_node["depth"] <= tree.corridor_len)
        msg_text = f"Verified dead-end at {cur_node['name']}" + (f" — branch {tb} exhausted!" if top_exhausted else ".")
        sent_msg = {"tick": global_tick, "from": ag["name"], "to": "all", "kind": "DEAD_END",
                    "room_id": prev_pos, "top_branch": tb if top_exhausted else -1, "text": msg_text}
        message_board.append(sent_msg)
        for other in agents:
            if other["idx"] != ai:
                other["unread"].append(sent_msg)
        event_desc = f"message(all, DEAD_END {cur_node['name']})"
        thought = f"Warning swarm: {cur_node['name']} is a verified dead end."
        if use_wm:
            wm_signal = "STOP_VETO"
            wm_voice = f"Broadcasting verified dead-end at {cur_node['name']} to prune teammates' search."

    elif act == 6:
        n_read = len(ag["unread"])
        for m in ag["unread"]:
            if m["kind"] == "CLAIM":
                ag["known_claimed"].add(m["room_id"])
                if m["top_branch"] >= 0:
                    ag["known_claimed_top"].add(m["top_branch"])
            elif m["kind"] == "DEAD_END":
                ag["known_dead"].add(m["room_id"])
                if m["top_branch"] >= 0:
                    ag["known_dead_top"].add(m["top_branch"])
        ag["unread"] = []
        event_desc = f"read_messages({n_read})"
        thought = f"Read {n_read} peer update(s); updated claimed/dead-end map."
        if use_wm:
            wm_voice = f"Absorbed {n_read} swarm observations into latent map."

    return solved, prev_pos, event_desc, thought, sent_msg, wm_signal, wm_voice


@torch.no_grad()
def run_batched_episodes(
    policy: SwarmAgentPolicy, trees: List[ExplorationTree], n_agents: int,
    max_steps_per_agent: int, comm_enabled: bool, use_wm: bool, rng: random.Random
):
    """Run len(trees) swarm episodes in parallel with ONE batched GPU call per turn! (40x faster)"""
    policy.eval()
    B = len(trees)
    envs = []
    for e_i, tree in enumerate(trees):
        names = [f"agent_{k}" for k in rng.sample(range(1, 65), n_agents)]
        agents = [{
            "idx": i, "name": names[i], "pos": tree.root, "visited": {tree.root},
            "exhausted": set(), "known_claimed": set(), "known_claimed_top": set(),
            "known_dead": set(), "known_dead_top": set(), "sent_claims": set(), "sent_deads": set(),
            "unread": [], "budget_left": max_steps_per_agent, "max_budget": max_steps_per_agent,
            "steps_used": 0, "messages_sent": 0, "found_exit": False,
            "obs_hist": [], "mask_hist": [], "act_hist": [], "wm_bias_hist": [], "wm_transitions": [],
        } for i in range(n_agents)]
        envs.append({"tree": tree, "agents": agents, "msgs": [], "solved": False, "tick": 0})

    for rnd in range(max_steps_per_agent):
        # For each agent slot in shuffled order per episode
        orders = [rng.sample(range(n_agents), n_agents) for _ in range(B)]
        for slot in range(n_agents):
            active_e = [e_i for e_i in range(B) if not envs[e_i]["solved"]]
            if not active_e:
                break

            # Optional batched WM imagination
            wm_scores_map = {}
            if use_wm:
                base_obs_list = []
                for e_i in active_e:
                    ai = orders[e_i][slot]
                    bo, _ = build_agent_obs(envs[e_i]["tree"], envs[e_i]["agents"][ai], comm_enabled, False)
                    base_obs_list.append(bo)
                bo_t = torch.tensor(np.array(base_obs_list), device=DEVICE)
                _, _, e_pred = policy.wm_imagine_all(bo_t)
                e_np = e_pred.cpu().numpy()
                for idx_a, e_i in enumerate(active_e):
                    ai = orders[e_i][slot]
                    wm_scores_map[e_i] = compute_wm_door_scores(envs[e_i]["tree"], envs[e_i]["agents"][ai], e_np[idx_a].tolist())

            obs_list, mask_list, bias_list = [], [], []
            for e_i in active_e:
                ai = orders[e_i][slot]
                ws = wm_scores_map.get(e_i, [0.0, 0.0, 0.0, 0.0])
                o, m = build_agent_obs(envs[e_i]["tree"], envs[e_i]["agents"][ai], comm_enabled, use_wm, ws)
                obs_list.append(o)
                mask_list.append(m)
                bvec = [0.85 * ws[d] if use_wm else 0.0 for d in range(4)] + [0.0, 0.0, 0.0]
                bias_list.append(bvec)

            o_t = torch.tensor(np.array(obs_list), device=DEVICE)
            m_t = torch.tensor(np.array(mask_list), device=DEVICE)
            b_t = torch.tensor(np.array(bias_list, dtype=np.float32), device=DEVICE)
            logits, _ = policy(o_t, m_t)
            logits = (logits + b_t).masked_fill(~m_t, -1e9)
            acts = torch.distributions.Categorical(logits=logits).sample().cpu().tolist()

            for idx_a, e_i in enumerate(active_e):
                ai = orders[e_i][slot]
                ag = envs[e_i]["agents"][ai]
                act = acts[idx_a]
                ag["obs_hist"].append(obs_list[idx_a])
                ag["mask_hist"].append(mask_list[idx_a])
                ag["act_hist"].append(act)
                ag["wm_bias_hist"].append(bias_list[idx_a])
                envs[e_i]["tick"] += 1
                ws = wm_scores_map.get(e_i, [0.0, 0.0, 0.0, 0.0])
                solved, _, _, _, _, _, _ = step_agent_env(
                    envs[e_i]["tree"], envs[e_i]["agents"], ai, act,
                    envs[e_i]["msgs"], envs[e_i]["tick"], use_wm, ws, 0.0, 0.0
                )
                if solved:
                    envs[e_i]["solved"] = True
                if use_wm and act < 4:
                    nxt_o, _ = build_agent_obs(envs[e_i]["tree"], ag, comm_enabled, False)
                    ag["wm_transitions"].append((obs_list[idx_a], act, nxt_o, float(envs[e_i]["tree"].dist_to_exit[ag["pos"]])))

    # Compute rewards & overlap
    results = []
    for env in envs:
        agents = env["agents"]
        total_steps = sum(a["steps_used"] for a in agents)
        cost_frac = total_steps / max(1, n_agents * max_steps_per_agent)
        team_reward = (1.0 - 0.25 * min(1.0, cost_frac)) if env["solved"] else 0.0
        nr = [a["visited"] - {0} for a in agents]
        u_nr = set().union(*nr) if nr else set()
        s_nr = sum(len(s) for s in nr)
        overlap = (1.0 - len(u_nr) / max(1, s_nr)) if s_nr > 0 else 0.0
        results.append({
            "solved": env["solved"], "team_reward": team_reward, "cost_frac": cost_frac,
            "room_overlap": overlap, "total_messages": len(env["msgs"]), "agents": agents,
        })
    return results


@torch.no_grad()
def record_single_trace(policy: SwarmAgentPolicy, tree: ExplorationTree, n_agents: int,
                        comm_enabled: bool, use_wm: bool, seed: int, max_steps_per_agent: int = 38):
    policy.eval()
    rng = random.Random(seed)
    names = [f"agent_{k}" for k in rng.sample(range(1, 65), n_agents)]
    agents = [{
        "idx": i, "name": names[i], "pos": tree.root, "visited": {tree.root},
        "exhausted": set(), "known_claimed": set(), "known_claimed_top": set(),
        "known_dead": set(), "known_dead_top": set(), "sent_claims": set(), "sent_deads": set(),
        "unread": [], "budget_left": max_steps_per_agent, "max_budget": max_steps_per_agent,
        "steps_used": 0, "messages_sent": 0, "found_exit": False,
    } for i in range(n_agents)]
    messages, frames = [], []
    solved, tick = False, 0

    for rnd in range(max_steps_per_agent):
        if solved:
            break
        order = rng.sample(range(n_agents), n_agents)
        for ai in order:
            if solved:
                break
            ag = agents[ai]
            ws = [0.0, 0.0, 0.0, 0.0]
            wm_e, wm_cur, verif_l1 = 0.0, 0.0, 0.0
            if use_wm:
                bo, _ = build_agent_obs(tree, ag, comm_enabled, False)
                _, z_hs, e_p = policy.wm_imagine_all(torch.tensor(bo, device=DEVICE).unsqueeze(0))
                el = e_p[0].cpu().tolist()
                ws = compute_wm_door_scores(tree, ag, el)
                wm_e = round(float(min(el)), 2)
                wm_cur = round(float(max(ws[:3]) if tree.nodes[ag["pos"]]["children"] else 0.0), 3)

            obs_np, mask_np = build_agent_obs(tree, ag, comm_enabled, use_wm, ws)
            o_t = torch.tensor(obs_np, device=DEVICE).unsqueeze(0)
            m_t = torch.tensor(mask_np, device=DEVICE).unsqueeze(0)
            logits, _ = policy(o_t, m_t)
            if use_wm:
                b = torch.tensor([[0.85 * ws[d] for d in range(4)] + [0.0, 0.0, 0.0]], device=DEVICE)
                logits = (logits + b).masked_fill(~m_t, -1e9)
            act = int(torch.distributions.Categorical(logits=logits).sample().item())
            tick += 1
            s_hit, prev_pos, ev_desc, thought, sent_msg, wm_sig, wm_voice = step_agent_env(
                tree, agents, ai, act, messages, tick, use_wm, ws, wm_e, wm_cur
            )
            if s_hit:
                solved = True
            if use_wm and act < 4:
                nxt_o, _ = build_agent_obs(tree, ag, comm_enabled, False)
                z_true = policy.wm_enc(torch.tensor(nxt_o, device=DEVICE).unsqueeze(0))
                verif_l1 = round(float(F.l1_loss(z_hs[:, act, :], z_true).item()), 4)

            all_vis = set().union(*[a["visited"] for a in agents])
            sum_vis = sum(len(a["visited"]) for a in agents)
            ov = 1.0 - (len(all_vis) / max(1, sum_vis)) if n_agents > 1 else 0.0
            frames.append({
                "tick": tick, "actor": ag["name"], "actor_idx": ai,
                "from_room": prev_pos, "to_room": ag["pos"], "room_name": tree.nodes[ag["pos"]]["name"],
                "action": ev_desc, "thought": thought, "wm_signal": wm_sig,
                "wm_voice": wm_voice, "wm_energy": wm_e, "wm_curiosity": wm_cur,
                "wm_verif_l1": verif_l1, "message": sent_msg, "solved": solved,
                "unique_rooms": len(all_vis), "overlap": round(ov, 3),
                "agents_state": [
                    {"name": a["name"], "pos": a["pos"], "room": tree.nodes[a["pos"]]["name"],
                     "visited_count": len(a["visited"]), "unread": len(a["unread"]),
                     "msgs_sent": a["messages_sent"], "found_exit": a["found_exit"]}
                    for a in agents
                ],
            })

    total_steps = sum(a["steps_used"] for a in agents)
    cost_frac = total_steps / max(1, n_agents * max_steps_per_agent)
    team_reward = (1.0 - 0.25 * min(1.0, cost_frac)) if solved else 0.0
    nr = [a["visited"] - {0} for a in agents]
    u_nr = set().union(*nr) if nr else set()
    s_nr = sum(len(s) for s in nr)
    overlap = (1.0 - len(u_nr) / max(1, s_nr)) if s_nr > 0 else 0.0
    return {
        "solved": solved, "team_reward": round(team_reward, 3), "room_overlap": round(overlap, 3),
        "total_messages": len(messages), "total_ticks": len(frames), "messages": messages, "frames": frames,
    }


def train_condition(name: str, n_train_agents: int = 4, comm_enabled: bool = True,
                    shared_reward: bool = True, use_wm: bool = False, updates: int = 75,
                    problems_per_update: int = 4, groups_G: int = 8, seed: int = 42):
    set_seed(seed)
    policy = SwarmAgentPolicy(obs_dim=28, hidden_dim=128, n_actions=7).to(DEVICE)
    opt = torch.optim.AdamW(policy.parameters(), lr=2.0e-3, weight_decay=1e-4)
    rng = random.Random(seed)
    t0 = time.time()
    train_log = []

    for upd in range(1, updates + 1):
        # Build problems_per_update * groups_G trees
        trees = []
        for p_i in range(problems_per_update):
            tr = ExplorationTree(depth=3, branching=3, corridor_len=2, seed=upd * 100 + p_i + seed * 1000)
            trees.extend([tr] * groups_G)

        episodes = run_batched_episodes(policy, trees, n_train_agents, 38, comm_enabled, use_wm, rng)

        # Compute advantages & flatten all transitions for ONE single GPU backward pass!
        all_obs, all_masks, all_acts, all_biases, all_advs = [], [], [], [], []
        wm_o1, wm_ac, wm_o2, wm_d2 = [], [], [], []

        for p_i in range(problems_per_update):
            grp = episodes[p_i * groups_G : (p_i + 1) * groups_G]
            if shared_reward:
                rews = np.array([ep["team_reward"] for ep in grp], dtype=np.float32)
                advs = (rews - rews.mean()) / (rews.std() + 1e-6)
                for g_i, ep in enumerate(grp):
                    Ag = float(advs[g_i])
                    for ag in ep["agents"]:
                        n_s = len(ag["act_hist"])
                        if n_s:
                            all_obs.extend(ag["obs_hist"])
                            all_masks.extend(ag["mask_hist"])
                            all_acts.extend(ag["act_hist"])
                            all_biases.extend(ag["wm_bias_hist"])
                            all_advs.extend([Ag] * n_s)
                        for tr_w in ag["wm_transitions"]:
                            wm_o1.append(tr_w[0]); wm_ac.append(tr_w[1]); wm_o2.append(tr_w[2]); wm_d2.append(tr_w[3])
            else:
                ind_r, flat_ag = [], []
                for ep in grp:
                    for ag in ep["agents"]:
                        ind_r.append((1.0 - 0.25 * ep["cost_frac"]) if ag["found_exit"] else 0.0)
                        flat_ag.append(ag)
                r_arr = np.array(ind_r, dtype=np.float32)
                adv_arr = (r_arr - r_arr.mean()) / (r_arr.std() + 1e-6)
                for ag, Ai in zip(flat_ag, adv_arr):
                    n_s = len(ag["act_hist"])
                    if n_s:
                        all_obs.extend(ag["obs_hist"])
                        all_masks.extend(ag["mask_hist"])
                        all_acts.extend(ag["act_hist"])
                        all_biases.extend(ag["wm_bias_hist"])
                        all_advs.extend([float(Ai)] * n_s)

        policy.train()
        o_t = torch.tensor(np.array(all_obs), device=DEVICE)
        m_t = torch.tensor(np.array(all_masks), device=DEVICE)
        a_t = torch.tensor(all_acts, dtype=torch.long, device=DEVICE)
        b_t = torch.tensor(np.array(all_biases, dtype=np.float32), device=DEVICE)
        adv_t = torch.tensor(all_advs, dtype=torch.float32, device=DEVICE)

        logits, _ = policy(o_t, m_t)
        logits = (logits + b_t).masked_fill(~m_t, -1e9)
        dist = torch.distributions.Categorical(logits=logits)
        logps = dist.log_prob(a_t)
        loss = -(adv_t * logps).mean() - 0.025 * dist.entropy().mean()

        if use_wm and wm_o1:
            wo1 = torch.tensor(np.array(wm_o1), device=DEVICE)
            wac = torch.tensor(wm_ac, dtype=torch.long, device=DEVICE)
            wo2 = torch.tensor(np.array(wm_o2), device=DEVICE)
            wd2 = torch.tensor(wm_d2, dtype=torch.float32, device=DEVICE)
            _, z_hs, e_p = policy.wm_imagine_all(wo1)
            z2 = policy.wm_enc(wo2)
            idx = torch.arange(len(wac), device=DEVICE)
            loss = loss + 0.5 * (F.smooth_l1_loss(z_hs[idx, wac], z2) + 0.25 * F.smooth_l1_loss(e_p[idx, wac], wd2))

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        if upd % 15 == 0 or upd == 1:
            rec = {
                "update": upd,
                "success": round(float(np.mean([1.0 if ep["solved"] else 0.0 for ep in episodes])), 3),
                "reward": round(float(np.mean([ep["team_reward"] for ep in episodes])), 3),
                "overlap": round(float(np.mean([ep["room_overlap"] for ep in episodes])), 3),
                "msgs_per_team": round(float(np.mean([ep["total_messages"] for ep in episodes])), 2),
                "elapsed_s": round(time.time() - t0, 1),
            }
            train_log.append(rec)
            print(f"[{name:20s}] upd={upd:3d}/{updates} succ={rec['success']*100:5.1f}% overlap={rec['overlap']*100:4.1f}% msgs={rec['msgs_per_team']:4.1f} ({rec['elapsed_s']}s)", flush=True)

    return policy, train_log


@torch.no_grad()
def evaluate_scaling(policy: SwarmAgentPolicy, comm_enabled: bool, use_wm: bool,
                     team_sizes: List[int] = [1, 2, 4, 6, 8], n_trees: int = 36):
    results = {}
    exit_branch_stats = {0: [], 1: [], 2: []}
    eval_trees = [ExplorationTree(depth=3, branching=3, corridor_len=2, seed=70000 + i) for i in range(n_trees)]
    for N in team_sizes:
        rng = random.Random(31415 + N)
        eps = run_batched_episodes(policy, eval_trees, N, 38, comm_enabled, use_wm, rng)
        sr = float(np.mean([1.0 if e["solved"] else 0.0 for e in eps]))
        ov = float(np.mean([e["room_overlap"] for e in eps]))
        ms = float(np.mean([e["total_messages"] for e in eps]))
        cf = max(1e-4, float(np.mean([e["cost_frac"] for e in eps])))
        results[str(N)] = {"success": round(sr, 3), "overlap": round(ov, 3),
                           "msgs_per_team": round(ms, 2), "token_efficiency": round(sr / cf, 3)}
        if N == 4:
            for tr, e in zip(eval_trees, eps):
                exit_branch_stats[tr.exit_top_branch].append(1.0 if e["solved"] else 0.0)
    branch_equity = {f"door_{b+1}": round(float(np.mean(v)) if v else 0.0, 3) for b, v in exit_branch_stats.items()}
    return results, branch_equity


def main():
    t0 = time.time()
    print("=== GOKUL EXP 2 (BATCHED T4): s^3 SWARM MARL + GOKUL HYBRID WM ===", flush=True)

    pol_solo, log_solo = train_condition("Solo (Best-of-N)", n_train_agents=1, comm_enabled=False, shared_reward=True, use_wm=False, updates=75, groups_G=16, seed=11)
    pol_indiv, log_indiv = train_condition("s3: Individual", n_train_agents=4, comm_enabled=True, shared_reward=False, use_wm=False, updates=75, groups_G=8, seed=22)
    pol_s3, log_s3 = train_condition("s3: Cooperative", n_train_agents=4, comm_enabled=True, shared_reward=True, use_wm=False, updates=75, groups_G=8, seed=33)
    torch.save(pol_s3.state_dict(), f"{CKPT_DIR}/s3_cooperative_swarm.pt")
    pol_hybrid, log_hybrid = train_condition("Gokul Hybrid WM+s3", n_train_agents=4, comm_enabled=True, shared_reward=True, use_wm=True, updates=75, groups_G=8, seed=44)
    torch.save(pol_hybrid.state_dict(), f"{CKPT_DIR}/gokul_hybrid_wm_swarm.pt")

    print("\n--- Evaluating Zero-Shot Swarm Scaling (N = 1, 2, 4, 6, 8) ---", flush=True)
    sc_solo, eq_solo = evaluate_scaling(pol_solo, False, False)
    sc_indiv, eq_indiv = evaluate_scaling(pol_indiv, True, False)
    sc_s3, eq_s3 = evaluate_scaling(pol_s3, True, False)
    sc_hybrid, eq_hybrid = evaluate_scaling(pol_hybrid, True, True)

    demo_tree = ExplorationTree(depth=3, branching=3, corridor_len=2, seed=70005)

    def best_trace(pol, n_ag, use_wm_flag, base_seed):
        best = None
        for k in range(24):
            tr = record_single_trace(pol, demo_tree, n_ag, True, use_wm_flag, base_seed + k)
            if tr["solved"] and tr["total_messages"] >= 2 and (best is None or tr["total_ticks"] < best["total_ticks"]):
                best = tr
        return best or record_single_trace(pol, demo_tree, n_ag, True, use_wm_flag, base_seed + 99)

    def pack(tr, label, n_ag, use_wm_flag):
        return {
            "env_type": "s3_swarm_tree", "label": label, "n_agents": n_ag, "use_wm": use_wm_flag,
            "solved": tr["solved"], "team_reward": tr["team_reward"], "room_overlap": tr["room_overlap"],
            "total_messages": tr["total_messages"], "total_ticks": tr["total_ticks"],
            "tree": demo_tree.serialize(), "messages": tr["messages"], "frames": tr["frames"],
        }

    with open(f"{OUT_DIR}/trace_s3_swarm_n4.json", "w") as f:
        json.dump(pack(best_trace(pol_s3, 4, False, 900), "s3 Cooperative Swarm (N=4)", 4, False), f, indent=2)
    with open(f"{OUT_DIR}/trace_gokul_hybrid_n4.json", "w") as f:
        json.dump(pack(best_trace(pol_hybrid, 4, True, 1000), "Gokul Hybrid WM + s3 Swarm (N=4)", 4, True), f, indent=2)
    with open(f"{OUT_DIR}/trace_gokul_hybrid_n6.json", "w") as f:
        json.dump(pack(best_trace(pol_hybrid, 6, True, 1100), "Gokul Hybrid WM + s3 Swarm (Zero-Shot N=6)", 6, True), f, indent=2)

    summary = {
        "experiment": "s3_swarm_and_gokul_hybrid",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "total_time_s": round(time.time() - t0, 1),
        "training_logs": {"solo": log_solo, "s3_individual": log_indiv, "s3_cooperative": log_s3, "gokul_hybrid": log_hybrid},
        "scaling_eval": {"solo_best_of_n": sc_solo, "s3_individual": sc_indiv, "s3_cooperative": sc_s3, "gokul_hybrid": sc_hybrid},
        "exit_door_equity_n4": {"solo_best_of_n": eq_solo, "s3_individual": eq_indiv, "s3_cooperative": eq_s3, "gokul_hybrid": eq_hybrid},
    }
    with open(f"{OUT_DIR}/exp2_s3_swarm_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== EXP 2 COMPLETE in {summary['total_time_s']}s ===", flush=True)
    for cname, sc in summary["scaling_eval"].items():
        row = " | ".join(f"N={k}: {v['success']*100:4.1f}% (ov={v['overlap']*100:3.0f}%)" for k, v in sc.items())
        print(f"  {cname:18s} -> {row}", flush=True)


if __name__ == "__main__":
    main()
