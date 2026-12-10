<div align="center">

# Can It Play DOOM?

### *Zero-Shot, Coordinate-Free Deep RL Agent for Unseen Procedural Worlds*

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ViZDoom](https://img.shields.io/badge/ViZDoom-1.3.3-8B0000?style=for-the-badge)](https://vizdoom.cs.put.edu.pl/)
[![Eval Score](https://img.shields.io/badge/Eval%20Score-1440.45%20(4.18%C3%97)-2ea44f?style=for-the-badge)](eval_results_baseline.json)
[![Latency](https://img.shields.io/badge/1--CPU%20Latency-1.80%20ms-00b4d8?style=for-the-badge)](validate.py)

<br/>

| **100% Coordinate-Free** | **Self-Evolving Curriculum** | **Edge-Ready Inference** |
| :---: | :---: | :---: |
| Never sees world `(x, y, z)`. Purely ego-centric rays, scan-matched grid & vitals. | Procedural 4-tier UDMF maps + PLR + CreoAI LLM Coach online adaptation. | **1.80 ms/step** on **1 CPU thread**, ~120 MB VRAM, ~180 MB RAM. |

</div>

---

## Live Gameplay — Zero-Shot on Unseen Maps

All clips below show `submission/weights/best_agent.pt` playing **unseen WADs** on **1 CPU thread**. Each frame pairs the **First-Person RGB View** with the agent's live **360° Polar Ray Radar** (`White = Wall`, `Yellow = Door`, `Red = Locked`, `Green = Enemy`, `Cyan = Item`), **32×32 Egocentric Occupancy Grid**, and **9-Action Policy Bars**:

### Tier 1 Combat & Exit — `t1_seed1001.wad` *(5 Kills → Exit Reached)*
![Tier 1 Combat](docs/images/clip_tier1_combat.gif)

### Tier 2 Multi-Room Door & Exit — `t2_seed1002.wad` *(4 Kills → Exit Reached · Score 114.6)*
![Tier 2 Exit](docs/images/clip_tier2_exit.gif)

### Tier 4 Full Gauntlet — `t4_seed1008.wad` *(8 Kills in Multi-Lock Arena)*
![Tier 4 Gauntlet](docs/images/clip_tier4_gauntlet.gif)

<details>
<summary><b>More Clips: Tier 3 Keycard Maze & Two-Room Baseline</b></summary>

#### Tier 3 Keycard & Locked-Door Maze — `t3_seed1019.wad` *(4 Kills · Score 93.8)*
![Tier 3 Maze](docs/images/clip_tier3_maze.gif)

#### Two-Room Baseline — `two_rooms.wad` *(Door `USE` + Exit in 90 Steps)*
![Two Rooms](docs/images/clip_two_rooms.gif)

</details>

---

## Held-Out Benchmark & Progression

Evaluated across **27 unseen maps** ([training/scorer/eval_suite.json](training/scorer/eval_suite.json): 24 procedural Tier 1–4 WADs + 3 `freedoom2.wad` maps) under strict **1-CPU-thread** enforcement:

![Held-Out Benchmark Chart](docs/images/benchmark_chart.png)

| Checkpoint | Total Score | Exit Rate | Tier 1 | Tier 2 | Tier 3 | Tier 4 | Mean / p99 `act()` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Baseline | `0.00` | `0.0%` | `0.0` | `0.0` | `0.0` | `0.0` | `10.0 ms / —` |
| Early PPO (`77.8k` steps) | `344.28` | `3.7%` | `19.03` | `6.17` | `11.72` | `14.98` | `3.28 / 18.74 ms` |
| **Final PPO + PLR + RND + LLM Coach (`377.9k` steps)** | **`1,440.45`** | **`14.8%`** | **`39.70`** | **`42.36`** | **`63.43`** | **`65.96`** | **`1.80 / 12.61 ms`** |

- **`validate.py`:** **PASSED** (`Initialization: 0.9s`, `two_rooms.wad:MAP01` solved in **345 steps**, `p50: 2.2 ms`, `p99: 4.1 ms`, repo `8.6 MB / 1.0 GB`).

---

## Architecture

```mermaid
flowchart LR
    A["4-Tier UDMF MapGen"] -->|WAD + Seed| B["VecDoomEnv"]
    B -->|Ego-centric obs| C["Scan-Matched OdomGrid"]
    C -->|Rays + Grid + Vitals| D["HybridDoomNet (CNN + RayConv + GRU + 4x8 Slots)"]
    D -->|Policy + Value + 8-Sector Compass| E["Recurrent PPO (BPTT-32 + RND)"]
    E -->|GAE & Staleness| F["PLR Buffer"]
    F -->|Metrics| G["CreoAI LLM Coach"]
    G -->|Difficulty Knobs| A
```

<details>
<summary><b>Technical Deep-Dive: Observation Tensors, HybridDoomNet & Reward Shaping</b></summary>

### Observation Tensor Bundle
| Signal | Shape | Description |
| :--- | :--- | :--- |
| `rays` | `(8, 64)` | 8-channel ego-centric depth & hit-type raycasts (360° FOV) |
| `vitals` | `(36,)` | Normalized health, armor, ammo, keys, weapon & tick state |
| `grid` | `(6, 32, 32)` | Scan-matched ego-centric semantic occupancy grid |
| `visible_entities` | `(32, 5)` | Relative bearing, distance, and type of visible actors/items |
| `rgb` / `depth` | `(48, 64, 3)` / `(48, 64)` | Downsampled visual & depth buffers (`p=0.25` dropout in training) |
| `action_mask` | `(9,)` | Legal action mask (`USE` cooldown & empty-ammo `ATTACK` gating) |

### Coordinate-Free Dense Reward Shaping (`training/rewards.py`)
| Event | Reward | Purpose |
| :--- | :---: | :--- |
| **Exit Reached** | `+15.0 + 3.0 × time_frac` | Primary objective + speed bonus |
| **Locked Door Unlocked** | `+5.0` | Keycard → door progression |
| **Keycard Pickup** | `+4.0` | Long-horizon subgoal discovery |
| **Enemy Killed** | `+1.0` | Combat survival |
| **Door Opened / New Sector** | `+0.60` / `+0.40` | Exploration without spinning |
| **Damage / Death / Wall-Scrape** | `-0.02/HP` / `-4.0` / `-0.02` | Survival & clean navigation |

</details>

---

## Quickstart

```bash
# 1. Install dependencies (Python 3.13 + uv)
uv sync

# 2. Validate submission contract & 1-CPU latency
uv run python validate.py

# 3. Score on the 27-map held-out suite
uv run python -m training.scorer.score_checkpoint \
  --checkpoint submission/weights/best_agent.pt \
  --suite training/scorer/eval_suite.json \
  --device cpu
```

<details>
<summary><b>Training, Replay Rendering & Repository Layout</b></summary>

### Train & Render
```bash
# Offline smoke test (no API key required)
CREO_API_KEY="" uv run python -m training.ppo \
  --config training/configs/ppo_curriculum.yaml \
  --max-steps 500

# Full training with live CreoAI LLM Coach
CREO_API_KEY="<your-key>" uv run python -m training.ppo \
  --config training/configs/ppo_curriculum.yaml \
  --use-llm-coach \
  --best-out submission/weights/best_agent.pt

# Render a 3-panel Brain-View MP4 replay
uv run python -m training.scorer.render_replay \
  --wad maps/heldout/t2_seed1002.wad \
  --checkpoint submission/weights/best_agent.pt \
  --output replay.mp4

# Live 4-panel pygame spectator
uv run python -m training.visualize_obs

# Run test suite
uv run pytest
```

### Repository Layout
```text
env/                      # doom_env — ViZDoom Gymnasium wrapper (spaces, sensors, limits)
training/
  ├── configs/            # YAML configs (ppo_curriculum.yaml, ppo_staged.yaml, bc.yaml, eval.yaml)
  ├── mapgen/             # 4-tier procedural UDMF map generator & verifier
  ├── bc/                 # Optional behavioural cloning warmstart
  ├── scorer/             # Held-out evaluation suite, checkpoint scorer, replay renderer
  ├── model.py            # HybridDoomNet (RayCircularEncoder, GRU, ObjectiveSlots, Value Compass)
  ├── preprocessing.py    # Ego-centric preprocessing, ActionMask, ModelInputs
  ├── odometry_grid.py    # Coordinate-free scan-matched occupancy grid
  ├── rewards.py          # Coordinate-free sector-based reward shaper
  ├── curriculum_plr.py   # Prioritized Level Replay (PLR) buffer
  ├── envs.py             # VecDoomEnv multiprocessing wrapper
  ├── rnd.py              # Random Network Distillation curiosity + grid novelty
  ├── llm_coach.py        # CreoAI curriculum coach with deterministic offline fallback
  └── ppo.py              # Recurrent PPO + GAE + BPTT training entrypoint
submission/
  ├── agent.py            # DoomAgent evaluation entrypoint (act / reset, 1-thread guard)
  └── weights/            # Trained weights tracked via Git LFS (best_agent.pt)
tests/                    # Unit, integration, and E2E test suite
maps/                     # Test map (two_rooms.wad) + 32 held-out evaluation WADs
docs/                     # Contract, rules, submission guide, evaluation spec, media assets
validate.py               # Pre-submission validator (contract, latency, RAM/VRAM)
PROJECT_BRIEF.pdf         # 2-page technical brief
```

</details>
