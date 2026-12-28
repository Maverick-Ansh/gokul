# Gokul

A quiet, ink-on-paper research sanctuary and Android companion for **multi-agent swarms ($s^3$) guided by Latent World Models (LR-JEPA)** — built so you can watch every thought, peer message, execution step, and world-model judgment sequentially or jump through time.

- **Latest Release & Android APK:** [GitHub Releases](https://github.com/Maverick-Ansh/gokul/releases)
- **Checkpoints, Metrics & Traces (Hugging Face):** [`AnshVivek/gokul-sanctuary`](https://huggingface.co/datasets/AnshVivek/gokul-sanctuary)

---

## Core Papers Implemented

1. **LR-JEPA** (`arXiv:2612.35332`) — *Language-Reasoning JEPA: A Latent World Model for Planning over Language*  
   TD / hindsight energy heads, Epps-Pulley SIGReg collapse prevention, 16-candidate Continuation Selection, and Maze-JEPA subconscious steering.
2. **$s^3$ Swarms** (`arXiv:2611.08615`) — *Simple Scaling of Swarms via Cooperative Multi-Agent RL*  
   Decentralized asynchronous peer messaging trained with Team-Relative GRPO (no central leader) and zero-shot scaling to larger teams.

---

## Repository Structure

```text
gokul/
├── backend/
│   └── server.py                # Local HTTP server (port 7777): runs, replay API, live T4 proxy, APK route
├── frontend/                    # BattleWorld-inspired ink-on-paper web UI (Night / White / Sepia)
│   ├── index.html
│   ├── styles.css
│   ├── app.js                   # Story / Timeline / Comms / World Model + -5/+5 time jump + direct talk
│   └── assets/                  # iA Writer Quattro & Mono fonts
├── mobile/                      # Capacitor 6 Android app (Gokul-v1.0.apk)
│   ├── www/                     # Sequential time-step UI + bundled offline T4 runs
│   ├── android/                 # Native Android project (SDK 34, JDK 17)
│   └── bundle_data.py           # Bundles data/metrics + traces + runs into www/bundled_data.js
├── colab_scripts/               # Tesla T4 training & inference scripts
│   ├── t4_engine.py             # Live Qwen/Qwen3-0.6B + LR-JEPA engine
│   ├── train_lr_jepa_v2.py      # Exp 1: FSA OOD, Continuation Selection, Maze-JEPA
│   ├── train_s3_swarm_v2.py     # Exp 2: s^3 Swarms + Gokul Hybrid WM-Swarm
│   └── train_s3_qwen3_lora.py   # Exp 3: Real Qwen/Qwen3-0.6B s^3 LoRA Team-Relative GRPO
├── data/
│   ├── metrics/                 # JSON results for Exp 1, 2, 3
│   ├── traces/                  # Replayable T4 experiment traces
│   └── runs/                    # Saved live Qwen3-0.6B multi-agent runs
├── CHANGELOG.md
└── VERSION
```

---

## Tesla T4 Benchmark Summary (`v1.0.0`)

| Experiment | Model / Setup | Headline Result |
|---|---|---|
| **Exp 1 — LR-JEPA** | FSA OOD (7–10 layers) & 16-cand Selection | LR-JEPA TD (`d=2`) lowest overshoot **`2.144×`** & **`70.0%`** (`d=1`) / **`62.0%`** (`d=2`) true-successor latent acc vs No-SIGReg `45.9%` and Baseline LM `2.413×` (`0%` OOD). Continuation Selection **`45.0%`** Top-1 (`7.2×` random). |
| **Exp 2 — $s^3$ + Hybrid WM** | Decentralized Swarm + LR-JEPA Subconscious | Solo Best-of-N flat at `25.0%` (`0%` Door-3 equity, `87%` overlap at `N=8`). **Gokul Hybrid** hits **`50.0%`** at `N=4` (`72.7%` Door-3 equity) and **`58.3%`** zero-shot at `N=8` (`41%` overlap). |
| **Exp 3 — `Qwen3-0.6B` $s^3$ LoRA** | Real LLM Team-Relative GRPO on T4 (`244s`) | Base `Qwen3-0.6B`: `60.0%` (`N=4`) → `87.5%` (`N=6`). **`s³` LoRA:** **`80.0%`** (`N=4`, `+20%`) → **`100.0%`** zero-shot (`N=6`) with `4.0` msgs/team (`100%` 1-broadcast/agent). |

---

## Quickstart

### 1. Run Desktop Sanctuary Locally
```bash
python backend/server.py
# Open http://127.0.0.1:7777
```

### 2. Rebuild Android APK (for new Gokul versions)
```bash
python mobile/bundle_data.py
cd mobile
npm install
npx cap sync android
cd android
./gradlew assembleDebug
# Output: mobile/android/app/build/outputs/apk/debug/app-debug.apk
```

### 3. Versioning Workflow
Bump `VERSION`, update `CHANGELOG.md`, commit, tag, and publish a GitHub Release with the newly built APK:
```bash
git tag -a v1.1.0 -m "Gokul v1.1.0"
git push origin main --tags
gh release create v1.1.0 dist/Gokul-v1.1.apk --title "Gokul v1.1.0" --notes-file CHANGELOG.md
```
