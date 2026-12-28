# Changelog

All notable versions of **Gokul** are documented here and tagged as GitHub Releases (`vX.Y.Z`) with matching Android APK builds.

## [1.0.0] - 2026-12-28

### Added
- **Desktop Sanctuary (`backend/server.py` + `frontend/`)**: Clean ink-on-paper UI (Night / White / Sepia) with `iA Writer Quattro` & `Mono`, persistent saved runs sidebar, direct agent messaging (`to all` / `to agent_X`), side-by-side agent columns with per-token surprise shading, LR-JEPA World Model subconscious inspector, and `Story / Timeline / Comms / World Model` views with `−5 / +5` jump-ahead replay.
- **Android Mobile App (`mobile/` -> `Gokul-v1.0.apk`)**: Capacitor 6 Android app with sequential time-step view (`t = 1..T`), peer-to-peer comms log, timestamps, LR-JEPA WM verdicts, thumb-friendly time-travel (`−5`, `◀`, `Play`, `▶`, `+5`, `End`, `Next Msg`, `Next WM`), offline bundled T4 runs, Hugging Face sync, and live T4 dispatch.
- **Live Tesla T4 Engine (`colab_scripts/t4_engine.py`)**: Real `Qwen/Qwen3-0.6B` + LR-JEPA latent world model running on Colab Tesla T4 with per-token logprobs/surprise and 16-candidate continuation scoring.
- **Paper Reproductions on Tesla T4**:
  - **Exp 1 (`train_lr_jepa_v2.py`)**: LR-JEPA (`arXiv:2612.35332`) FSA OOD planning, 16-candidate Continuation Selection, and Maze-JEPA subconscious navigation.
  - **Exp 2 (`train_s3_swarm_v2.py`)**: $s^3$ Swarms (`arXiv:2611.08615`) cooperative multi-agent RL + Gokul Hybrid WM-Swarm zero-shot scaling (`N=1..8`).
  - **Exp 3 (`train_s3_qwen3_lora.py`)**: Real `Qwen/Qwen3-0.6B` $s^3$ LoRA Team-Relative GRPO (`60% -> 80%` at `N=4`, `87.5% -> 100.0%` zero-shot at `N=6`), weights backed up to Hugging Face (`AnshVivek/gokul-sanctuary`).
