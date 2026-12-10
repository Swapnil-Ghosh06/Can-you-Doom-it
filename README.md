<div align="center">

# Can It Play DOOM? — Zero-Shot Ego-Centric Deep RL Agent

**DevForge × Scaler Hackathon 2026 · Track 1: Deep RL**

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ViZDoom](https://img.shields.io/badge/ViZDoom-1.3.3-8B0000)](https://vizdoom.cs.put.edu.pl/)
[![Eval Score](https://img.shields.io/badge/Held--Out%20Score-1440.45%20(4.18%C3%97)-gold)](eval_results_baseline.json)
[![Inference](https://img.shields.io/badge/1--CPU%20Latency-1.80%20ms%2Fstep-brightgreen)](validate.py)
[![Rule Compliant](https://img.shields.io/badge/Coordinate--Free-100%25%20Neural-blue)](docs/RULES.md)

> **A zero-shot DOOM agent that self-evolves on procedurally generated maps — no hardcoded world coordinates, no `A*` pathfinding, no memorized button sequences.**

</div>

---

## Live Gameplay & Brain-View Clips (Zero-Shot on Unseen Maps)

Every clip below is rendered live from `submission/weights/best_agent.pt` running **zero-shot on unseen WADs** under strict **1 CPU thread** evaluation limits. Each frame shows **4 synchronized views**:

1. **Left — First-Person RGB + HUD:** Live ViZDoom view, HP, step counter, and active MultiBinary actions.
2. **Center — 360° Polar Ray Radar:** 64-ray ego-centric LiDAR (`White = Wall`, `Yellow = Door`, `Red = Locked Door`, `Green = Enemy`, `Cyan = Item`).
3. **Right — 32×32 Egocentric Occupancy Grid:** Scan-matched neural spatial memory (`Dark Blue = Visited`) that rotates/translates with the agent.
4. **Bottom — Live Policy Probabilities:** Real-time Bernoulli action probabilities (`FWD`, `BACK`, `STRAFE_L/R`, `TURN_L/R`, `ATTACK`, `USE`, `WEAPON`).

### 1. Two-Room Baseline (`two_rooms.wad`) — Door `USE` & Exit
![Two Rooms Gameplay](docs/images/clip_two_rooms.gif)

### 2. Tier 1: Combat & Survival (`heldout/t1_seed1001.wad` — 3 Kills + Exit)
![Tier 1 Combat Gameplay](docs/images/clip_tier1_combat.gif)

### 3. Tier 2: Multi-Room Door & Exit (`heldout/t2_seed1002.wad` — 2 Kills + Exit, Score 114.6)
![Tier 2 Exit Gameplay](docs/images/clip_tier2_exit.gif)

### 4. Tier 3: Keycard & Locked-Door Maze (`heldout/t3_seed1019.wad` — Score 93.8)
![Tier 3 Maze Gameplay](docs/images/clip_tier3_maze.gif)

### 5. Tier 4: Full Gauntlet Arena (`heldout/t4_seed1012.wad` — 6 Kills, Score 133.8)
![Tier 4 Gauntlet Gameplay](docs/images/clip_tier4_gauntlet.gif)

---

## Why It Generalizes Zero-Shot

Standard RL bots overfit to fixed `(x, y)` coordinates, wall textures, or memorized routes and fail the moment a wall moves. Our agent generalizes across completely unseen layouts by combining:

- **100% Coordinate-Free Perception** — World `(x, y, z)` never enters the network. Everything is relative to the agent's current heading: 64-ray depth/hit-type raycasts, yaw-delta scan-matching, entity bearings, and a `32×32` local occupancy grid.
- **HybridDoomNet + 8-Sector Value Compass** — Fuses a **Circular 1-D Ray Conv**, **Masked Entity Self-Attention**, **Depthwise RGB+D CNN** (`p=0.25` modality dropout), **256-d GRU**, and **4 × 8-d Objective Memory Slots**, trained with an **8-Sector Value Compass** auxiliary head (*"which direction is reward in?"*).
- **Self-Evolving Curriculum (PLR + LLM Coach)** — **Prioritized Level Replay (PLR)** over a 4-tier procedural UDMF map generator (`MapGen.sample(tier, seed)`) discards mastered maps and promotes high-GAE / stale maps, while the **CreoAI LLM Coach** (`@cf/openai/gpt-oss-120b`) adapts difficulty knobs (`num_rooms`, `enemies_per_room`, `ammo_mult`) online with deterministic offline fallback.
- **Strict Evaluation Envelope** — **~120 MB VRAM**, **~180 MB RAM**, **1 CPU thread** (`torch.set_num_threads(1)`), and **1.80 ms/step** mean latency (22× faster than the 40 ms/step budget).

---

## System Architecture

```mermaid
flowchart TD
    A["Procedural UDMF MapGen (Tiers 1–4)"] -->|WAD + Seed| B["VecDoomEnv (Multiprocess ViZDoom)"]
    B -->|Ego-centric obs dict| C["Preprocessing & Scan-Matched OdomGridState"]
    C -->|rays, vitals, grid, action_mask| D["HybridDoomNet (CNN + Circular RayConv + GRU + 4x8 Slots)"]
    D -->|logits, value, 8-sector Value Compass, h_next| E["Recurrent PPO + GAE + BPTT-32"]
    E -->|RND curiosity + Grid novelty| F["PLR Buffer (Staleness & GAE-weighted)"]
    F -->|Live telemetry| G["LLM Curriculum Coach (CreoAI / Offline Fallback)"]
    G -->|Updated tier & difficulty knobs| A
```

---

## Observation Space & Reward Shaping

### Ego-Centric Observation Tensor Bundle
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

---

## Held-Out Benchmark & Validation Results

Evaluated on [training/scorer/eval_suite.json](training/scorer/eval_suite.json) (**24 disjoint procedural WADs + 3 `freedoom2.wad` maps**) under strict 1-thread CPU enforcement (see [eval_results_baseline.json](eval_results_baseline.json)):

| Configuration / Checkpoint | Total Score | Exit Rate | Tier 1 Avg | Tier 2 Avg | Tier 3 Avg | Tier 4 Avg | Mean / p99 `act()` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Baseline (`init_baseline`) | `0.00` | `0.0%` | `0.0` | `0.0` | `0.0` | `0.0` | `10.0 ms / —` |
| Early Checkpoint (`best.pt`, 77.8k steps) | `344.28` | `3.7%` | `19.03` | `6.17` | `11.72` | `14.98` | `3.28 / 18.74 ms` |
| **Full `HybridDoomNet` + PLR + RND + LLM Coach (377.9k)** | **`1,440.45`** | **`14.8%`** | **`39.70`** | **`42.36`** | **`63.43`** | **`65.96`** | **`1.80 / 12.61 ms`** |

- **`validate.py` Status:** **PASSED** (`Initialization: 0.9s`, `two_rooms.wad:MAP01` solved in **345 steps**, `p50: 2.2 ms`, `p99: 4.1 ms`, repo size `8.6 MB / 1.0 GB`).

---

## Quickstart

### 1. Install (`uv` + Python 3.13)

```bash
uv sync
```

<details>
<summary>Alternative: Docker or standard pip</summary>

```bash
# Docker (matches Linux evaluation sandbox)
docker build -t devforge-doom .
python validate.py --docker --image devforge-doom

# Standard pip
pip install -e env/
pip install -r submission/requirements.txt
```

</details>

### 2. Train

```bash
# Offline smoke test (no API key required)
CREO_API_KEY="" uv run python -m training.ppo \
  --config training/configs/ppo_curriculum.yaml \
  --max-steps 500

# Full training with live CreoAI LLM Curriculum Coach
CREO_API_KEY="<your-key>" uv run python -m training.ppo \
  --config training/configs/ppo_curriculum.yaml \
  --use-llm-coach \
  --best-out submission/weights/best_agent.pt
```

### 3. Score, Render Replays & Validate

```bash
# Score on the 27-map held-out suite
uv run python -m training.scorer.score_checkpoint \
  --checkpoint submission/weights/best_agent.pt \
  --suite training/scorer/eval_suite.json \
  --device cpu

# Render a 3-panel Brain-View MP4 replay
uv run python -m training.scorer.render_replay \
  --wad maps/heldout/t2_seed1002.wad \
  --checkpoint submission/weights/best_agent.pt \
  --output replay.mp4

# Watch the agent live (4-panel pygame spectator)
uv run python -m training.visualize_obs

# Run official pre-submission validator & unit tests
uv run python validate.py
uv run pytest
```

---

## Repository Layout

```text
env/                      # doom_env — official ViZDoom Gymnasium wrapper (spaces, sensors, limits)
training/                 # Deep RL training pipeline
  ├── configs/            # YAML configs (ppo_curriculum.yaml, ppo_staged.yaml, bc.yaml, eval.yaml)
  ├── mapgen/             # 4-tier procedural UDMF map generator & verifier
  ├── bc/                 # Optional behavioural cloning warmstart
  ├── scorer/             # Heldout evaluation suite, checkpoint scorer, replay renderer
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
  ├── requirements.txt    # Extra pinned pip packages for the evaluation container
  └── weights/            # Trained weights tracked via Git LFS (best_agent.pt)
tests/                    # Unit, integration, and E2E test suite
maps/                     # Test map (two_rooms.wad) + 32 heldout evaluation WADs (maps/heldout/)
docs/                     # Contract, rules, submission guide, evaluation spec, gameplay GIF clips
validate.py               # Pre-submission validator (contract, latency, RAM/VRAM)
PROJECT_BRIEF.pdf         # Final 2-page Project Brief PDF
```

---

## Team

- **Vedesh** — RL / PPO (`envs.py`, `ppo.py`, `rnd.py`, `llm_coach.py`, `bc/`)
- **Aryan** — Model / Scorer (`model.py`, `preprocessing.py`, `odometry_grid.py`, `submission/agent.py`, `scorer/`)
- **Aman** — MapGen / Rewards (`mapgen/`, `rewards.py`, `curriculum_plr.py`)
- **Swapnil** — Training / Docs (training runs, `README.md`, documentation)
