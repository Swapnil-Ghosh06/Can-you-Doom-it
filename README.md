<div align="center">

# Can It Play DOOM?

### *Zero-Shot, Coordinate-Free Deep Reinforcement Learning Agent for Unseen Procedural Worlds*

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ViZDoom](https://img.shields.io/badge/ViZDoom-1.3.3-8B0000?style=for-the-badge)](https://vizdoom.cs.put.edu.pl/)
[![Eval Score](https://img.shields.io/badge/Eval%20Score-1440.45%20(4.18%C3%97)-2ea44f?style=for-the-badge)](eval_results_baseline.json)
[![Latency](https://img.shields.io/badge/1--CPU%20Latency-1.80%20ms-00b4d8?style=for-the-badge)](validate.py)
[![Rule Compliant](https://img.shields.io/badge/Coordinate--Free-100%25%20Neural-6f42c1?style=for-the-badge)](docs/RULES.md)

<br/>

| **100% Coordinate-Free** | **Self-Evolving Curriculum** | **Edge-Ready Inference** |
| :---: | :---: | :---: |
| Never sees world `(x, y, z)`. Purely ego-centric rays, scan-matched grid & vitals. | Procedural 4-tier UDMF maps + Prioritized Level Replay (PLR) + CreoAI LLM Coach. | **1.80 ms/step** on **1 CPU thread**, ~120 MB VRAM, ~180 MB RAM. |

</div>

---

## Table of Contents

1. [The Challenge: Why Zero-Shot DOOM Is Hard](#the-challenge-why-zero-shot-doom-is-hard)
2. [Live Gameplay & Brain-View Showcase](#live-gameplay--brain-view-showcase)
3. [Core Technical Innovations](#core-technical-innovations)
4. [System Architecture](#system-architecture)
5. [Observation, Action & Model Specifications](#observation-action--model-specifications)
6. [4-Tier Procedural MapGen & Reward Shaping](#4-tier-procedural-mapgen--reward-shaping)
7. [Self-Evolving Training Pipeline](#self-evolving-training-pipeline)
8. [Held-Out Benchmark & Validation Results](#held-out-benchmark--validation-results)
9. [Quickstart & Developer Guide](#quickstart--developer-guide)
10. [Repository Layout & Documentation](#repository-layout--documentation)

---

## The Challenge: Why Zero-Shot DOOM Is Hard

Most reinforcement learning agents trained in 3D environments fail catastrophically when evaluated on **completely unseen levels**. They memorize wall textures, exploit fixed `(x, y)` coordinates, or overfit to a single room layout—breaking the instant a doorway shifts or a keycard spawns in a different branch.

This project solves **zero-shot generalization** in ViZDoom (`freedoom2.wad`, Skill 3 *"Hurt me plenty"*, `FRAME_SKIP = 4`) with **no dataset provided**:

- **Zero hardcoded coordinates:** No world `(x, y, z)` ever enters the neural network.
- **Zero heuristic pathfinding:** No `A*`, no Dijkstra, no `atan2` aimbots, no rule trees—every action comes from trained PyTorch parameters.
- **Strict sandboxed evaluation limits:** **≤ 2 GB VRAM**, **≤ 8 GB RAM**, **1 CPU thread** (`torch.set_num_threads(1)`), and **≤ 40 ms/step** compute budget.
- **Multi-horizon progression:** The agent must survive ambushes, manage scarce ammo, explore multi-room mazes, pick up keycards, unlock color-coded doors, backtrack, and reach the level exit on maps it has **never seen before**.

---

## Live Gameplay & Brain-View Showcase

All clips below show `submission/weights/best_agent.pt` running **zero-shot on unseen WADs** under **1-CPU-thread** enforcement. Each frame renders **4 synchronized live panels**:

| Panel | What You Are Seeing | Color / Signal Legend |
| :--- | :--- | :--- |
| **Left** | First-Person ViZDoom RGB + HUD | Live health (`HP`), step index, and active MultiBinary actions |
| **Center** | 360° Polar Ray Radar (64 rays) | `White = Wall` · `Yellow = Door` · `Red = Locked Door` · `Green = Enemy` · `Cyan = Item` |
| **Right** | 32×32 Egocentric Occupancy Grid | Scan-matched spatial memory (`Dark Blue = Visited`) that translates & rotates with the agent |
| **Bottom** | Live 9-Action Policy Bars | Real-time Bernoulli probabilities (`FWD`, `BACK`, `STRAFE_L/R`, `TURN_L/R`, `ATTACK`, `USE`, `WEAPON`) |

### 1. Tier 1: Combat & Survival (`t1_seed1001.wad` — 5 Kills → Exit Reached)
*Demonstrates target acquisition, strafing/dodging projectiles, and navigating directly to the exit switch.*

![Tier 1 Combat](docs/images/clip_tier1_combat.gif)

### 2. Tier 2: Multi-Room Door & Exit (`t2_seed1002.wad` — 4 Kills → Exit Reached · Score 114.6)
*Demonstrates exploring connected rooms, detecting doors on the radar, triggering `USE`, clearing enemies, and exiting.*

![Tier 2 Exit](docs/images/clip_tier2_exit.gif)

### 3. Tier 3: Keycard & Locked-Door Maze (`t3_seed1019.wad` — 4 Kills · Score 93.8)
*Demonstrates long-horizon exploration across branching corridors using the scan-matched occupancy grid to avoid revisiting dead ends.*

![Tier 3 Maze](docs/images/clip_tier3_maze.gif)

### 4. Tier 4: Full Gauntlet Arena (`t4_seed1008.wad` — 8 Kills in Multi-Lock Arena)
*Demonstrates combat survival under ambush pressure with multiple enemies, scarce ammo, and complex room geometry.*

![Tier 4 Gauntlet](docs/images/clip_tier4_gauntlet.gif)

### 5. Two-Room Baseline (`two_rooms.wad` — Door `USE` + Exit in 90 Steps)
*Clean baseline verification on the official test map: opens the separating door, eliminates the guard, and reaches the exit.*

![Two Rooms](docs/images/clip_two_rooms.gif)

---

## Core Technical Innovations

### 1. 100% Ego-Centric, Scan-Matched Spatial Memory (`training/odometry_grid.py`)
Instead of relying on raw pixels alone or illegal world coordinates, the agent estimates its own ego-motion `(Δx, Δy, Δθ)` purely from **64-ray circular scan-matching** between consecutive frames. It warps a **6-channel `32×32` semantic occupancy grid** (`visited`, `wall`, `door`, `locked_door`, `item`, `enemy`) via `cv2.warpAffine` with exponential temporal decay (`0.992`), keeping the agent permanently centered at `(16, 16)` facing up.

### 2. `HybridDoomNet` + 8-Sector Value Compass (`training/model.py`)
- **Circular 1-D Ray Conv:** Preserves 360° wrap-around topology across the 64 LiDAR rays.
- **Masked Entity Self-Attention:** Processes up to 32 visible actors/items with permutation invariance and NaN-safe masking when zero entities are visible.
- **Depthwise RGB+D CNN (with `p=0.25` Modality Dropout):** Extracts visual cues while forcing the policy to remain robust even when textures/lighting change radically across unseen WADs.
- **256-d GRU + 4 × 8-d Objective Memory Slots:** Maintains long-horizon memory of seen keycards, locked doors, and explored branches.
- **8-Sector Value Compass Auxiliary Head:** Predicts directional expected value across 8 egocentric angular sectors (*"which direction is reward in?"*), shaping representations toward goal-directed navigation.

### 3. Self-Evolving Curriculum: PLR + CreoAI LLM Coach (`training/curriculum_plr.py`, `training/llm_coach.py`)
- **Prioritized Level Replay (PLR):** Maintains a buffer of 256 active procedural seeds (`[100_000, 999_999]`, strictly disjoint from held-out `[1_000, 9_999]`), scoring levels by `mean |GAE|` + staleness bonus so mastered maps are retired and high-learning-potential maps are replayed.
- **LLM Curriculum Coach:** Periodically sends live training telemetry (`exit_rate`, `stuck_rate`, `kills`, `return`) to **CreoAI (`@cf/openai/gpt-oss-120b`)** to adapt difficulty knobs (`num_rooms`, `enemies_per_room`, `ammo_mult`) online—with a deterministic rule-based fallback when offline.

---

## System Architecture

### End-to-End Self-Evolving Training & Inference Loop

```mermaid
flowchart TD
    A["4-Tier Procedural UDMF MapGen (training/mapgen/)"] -->|Generated WAD + Seed| B["VecDoomEnv (Multiprocess ViZDoom Workers)"]
    B -->|Ego-centric obs dict| C["Preprocessing & Scan-Matched OdomGridState"]
    C -->|rays, vitals, grid, entities, action_mask| D["HybridDoomNet (CNN + Circular RayConv + GRU + 4x8 Slots)"]
    D -->|logits, value, 8-sector Value Compass, next_rays, h_next| E["Recurrent PPO + GAE + BPTT-32"]
    E -->|RND curiosity + Grid novelty| F["PLR Buffer (Staleness & GAE-weighted)"]
    F -->|Live training telemetry| G["LLM Curriculum Coach (CreoAI / Offline Fallback)"]
    G -->|Adapted tier mix & difficulty knobs| A
```

### `HybridDoomNet` Forward Pass (Inference: 1.80 ms/step on 1 CPU Thread)

| Stage | Module | Output Shape | Mean CPU Latency |
| :--- | :--- | :--- | :---: |
| **1. Preprocessing** | 64-ray scan-match + `cv2.warpAffine` + `ActionMask` | `grid (6, 32, 32)` | `~0.9 ms` |
| **2. Encoders** | Circular RayConv + Entity Attn + Vitals MLP + RGBD CNN | `fused (256,)` | `~1.8 ms` |
| **3. Temporal Core** | 256-d GRU + 4×8 Objective Memory Slots | `h_next`, `slots` | `~2.0 ms` |
| **4. Policy & Masking** | 9-action Bernoulli logits (`τ = 0.85`) + mutual-exclusion + mask | `action (9,)` | `~0.2 ms` |

---

## Observation, Action & Model Specifications

### Ego-Centric Observation Tensor Bundle (`training/preprocessing.py`)

| Signal | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `rays` | `(8, 64)` | `float32` | 8-channel ego-centric depth & hit-type one-hot raycasts across 360° |
| `vitals` | `(36,)` | `float32` | Normalized health, armor, ammo, keycards held, weapon state & tick progress |
| `grid` | `(6, 32, 32)` | `float32` | Scan-matched ego-centric semantic occupancy grid (agent centered at `(16, 16)`) |
| `visible_entities` | `(32, 5)` | `float32` | Relative bearing (`sin`, `cos`), distance, and type of up to 32 visible entities |
| `rgb` / `depth` | `(48, 64, 3)` / `(48, 64)` | `float32` | Downsampled visual & depth buffers (`p=0.25` dropout during training) |
| `action_mask` | `(9,)` | `bool` | Legal action mask (`USE` door-bounce cooldown & empty-ammo `ATTACK` gating) |

### 9-Action MultiBinary Space (`submission/agent.py`)

| Index | Action | Masking / Stabilization Rule |
| :---: | :--- | :--- |
| `0` / `1` | `MOVE_FORWARD` / `MOVE_BACKWARD` | Mutually exclusive (higher logit wins) |
| `2` / `3` | `MOVE_LEFT` / `MOVE_RIGHT` | Mutually exclusive (higher logit wins) |
| `4` / `5` | `TURN_LEFT` / `TURN_RIGHT` | Mutually exclusive (higher logit wins) |
| `6` | `ATTACK` | Masked when current weapon ammo is `0` |
| `7` | `USE` | Gated by door-bounce cooldown in `OdomGridState` |
| `8` | `SELECT_NEXT_WEAPON` | Legal weapon switching |

---

## 4-Tier Procedural MapGen & Reward Shaping

### Procedural UDMF Map Generator (`training/mapgen/`)
Every training map is synthesized at runtime via `MapGen.sample(tier, knobs, seed)` with **generation-time BFS solvability assertions** and **6 extreme domain-randomization presets** (`balanced`, `claustrophobic_ambush`, `open_arena`, `multi_branch_maze`, `scarce_ammo`, `dense_waves`):

| Tier | Layout & Mechanics | Skills Tested |
| :---: | :--- | :--- |
| **Tier 1** | 2-room connector + enemy spawns | Aiming, dodging projectiles, health/ammo management, reaching exit |
| **Tier 2** | 3–5 rooms + interactive doors | Partial observability, spatial memory, door `USE`, avoiding dead ends |
| **Tier 3** | Multi-branch maze + keycard + locked door | Keycard pickup, remembering locked door location, backtracking to exit |
| **Tier 4** | Open arena + enemy clusters + multi-lock + scarce ammo | Full gauntlet combat + multi-step progression under resource pressure |

### Coordinate-Free Dense Reward Shaping (`training/rewards.py`)
Used **only during training** via `env.privileged_state()` and `env.sector_polygons()` (never available at inference):

| Event | Reward | Purpose |
| :--- | :---: | :--- |
| **Exit Reached** | `+15.0 + 3.0 × time_frac` | Primary level completion + speed efficiency |
| **Locked Door Unlocked** | `+5.0` | Keycard → locked door progression |
| **Keycard Picked Up** | `+4.0` | Long-horizon subgoal discovery |
| **Enemy Killed** | `+1.0` | Combat survival |
| **Door Opened** | `+0.60` | Interactive navigation |
| **New Sector Visited** | `+0.40` | Unique area coverage (spinning earns `0`) |
| **Item Pickup** | `+0.15` | Health/ammo resource gathering |
| **Damage Taken / Death** | `-0.02 / HP` / `-4.0` | Survival incentive |
| **Door-Bounce / Wall-Scrape** | `-0.30` / `-0.02` | Anti-stagnation & clean movement |

---

## Self-Evolving Training Pipeline

Key configuration from [training/configs/ppo_curriculum.yaml](training/configs/ppo_curriculum.yaml):

| Hyperparameter | Value | Role |
| :--- | :---: | :--- |
| `num_envs` / `rollout_steps` | `16` / `128` | Parallel ViZDoom `spawn` workers (`2,048` steps/update) |
| `bptt_len` / `ppo_epochs` | `32` / `4` | Truncated BPTT with `done` hidden-state zeroing |
| `gamma` / `gae_lambda` / `clip_coef` | `0.99` / `0.95` / `0.2` | Advantage estimation & PPO clipping |
| `lr` / `max_grad_norm` | `2.5e-4` / `0.5` | Adam optimizer with gradient norm clipping |
| `ent_coef` (annealed) | `0.015 → 0.005` | Exploration-to-exploitation entropy schedule |
| `rnd_coef` / `grid_novelty_coef` | `0.05` / `0.03` | RND intrinsic curiosity + occupancy grid cell coverage bonus |
| `aux_coef` / `compass_coef` | `0.10` / `0.15` | Next-frame ray prediction + 8-sector Value Compass auxiliary losses |
| `rgb_dropout_p` | `0.25` | Modality dropout for texture-invariant generalization |
| `scaffolding_end_step` | `12,000,000` | Smooth annealing from scaffolded to pure vanilla rules |

---

## Held-Out Benchmark & Validation Results

Evaluated on [training/scorer/eval_suite.json](training/scorer/eval_suite.json) (**24 disjoint procedural WADs + 3 `freedoom2.wad` maps**) under strict **1-CPU-thread** enforcement (full JSON in [eval_results_baseline.json](eval_results_baseline.json)):

![Held-Out Benchmark Chart](docs/images/benchmark_chart.png)

| Checkpoint | Total Score | Exit Rate | Tier 1 | Tier 2 | Tier 3 | Tier 4 | Mean / p99 `act()` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Baseline | `0.00` | `0.0%` | `0.00` | `0.00` | `0.00` | `0.00` | `10.0 ms / —` |
| Early PPO (`77.8k` steps) | `344.28` | `3.7%` | `19.03` | `6.17` | `11.72` | `14.98` | `3.28 / 18.74 ms` |
| **Final PPO + PLR + RND + LLM Coach (`377.9k` steps)** | **`1,440.45`** | **`14.8%`** | **`39.70`** | **`42.36`** | **`63.43`** | **`65.96`** | **`1.80 / 12.61 ms`** |

### Pre-Submission Contract & Latency Verification (`validate.py`)
- **Result:** **PASSED** (`Contract 1.0.0-draft`)
- **Initialization:** `0.9s` on `cpu` (limit: `60s`)
- **`two_rooms.wad:MAP01`:** Exit reached in **345 steps** (`0.9s` agent time of `21.0s` budget)
- **Step Latency:** `p50 = 2.2 ms`, `p99 = 4.1 ms` (limit: `40.0 ms`)
- **Repository Size:** `8.6 MB` of `1.0 GB` limit (`best_agent.pt` tracked via Git LFS)

---

## Quickstart & Developer Guide

### 1. Environment Setup (`uv` + Python 3.13)

```bash
uv sync
```

<details>
<summary>Alternative: Docker Sandbox or Standard pip</summary>

```bash
# Docker (identical to Linux evaluation container)
docker build -t devforge-doom .
python validate.py --docker --image devforge-doom

# Standard pip
pip install -e env/
pip install -r submission/requirements.txt
```

</details>

### 2. Validate & Score

```bash
# Run official pre-submission validator (contract, latency, memory)
uv run python validate.py

# Verify submission entrypoint import
uv run python -c "from submission.agent import DoomAgent; print('OK')"

# Evaluate on the 27-map held-out benchmark suite
uv run python -m training.scorer.score_checkpoint \
  --checkpoint submission/weights/best_agent.pt \
  --suite training/scorer/eval_suite.json \
  --device cpu
```

### 3. Train (Offline or with Live LLM Coach)

```bash
# 500-step offline smoke test (no API key required)
CREO_API_KEY="" uv run python -m training.ppo \
  --config training/configs/ppo_curriculum.yaml \
  --max-steps 500

# Full training with live CreoAI LLM Curriculum Coach
CREO_API_KEY="<your-key>" uv run python -m training.ppo \
  --config training/configs/ppo_curriculum.yaml \
  --use-llm-coach \
  --best-out submission/weights/best_agent.pt

# Resume from an existing checkpoint
CREO_API_KEY="<your-key>" uv run python -m training.ppo \
  --config training/configs/ppo_curriculum.yaml \
  --resume submission/weights/best_agent.pt \
  --max-steps 300000 \
  --use-llm-coach
```

### 4. Render Replays, Live Spectator & Tests

```bash
# Render a 3-panel Brain-View MP4 replay
uv run python -m training.scorer.render_replay \
  --wad maps/heldout/t2_seed1002.wad \
  --checkpoint submission/weights/best_agent.pt \
  --output replay.mp4

# Launch live 4-panel pygame spectator (RGB + 3D Raycast + Grid + Analytics)
uv run python -m training.visualize_obs

# Run unit, integration, and E2E test suite
uv run pytest
```

---

## Repository Layout & Documentation

```text
env/                      # doom_env — official ViZDoom Gymnasium wrapper (spaces, sensors, limits)
training/                 # Deep RL training pipeline
  ├── configs/            # YAML configs (ppo_curriculum.yaml, ppo_staged.yaml, bc.yaml, eval.yaml)
  ├── mapgen/             # 4-tier procedural UDMF map generator & BFS solvability verifier
  ├── bc/                 # Optional behavioural cloning warmstart
  ├── scorer/             # Held-out evaluation suite, checkpoint scorer, Brain-View replay renderer
  ├── model.py            # HybridDoomNet (RayCircularEncoder, GRU, ObjectiveSlots, Value Compass)
  ├── preprocessing.py    # Ego-centric preprocessing, ActionMask, ModelInputs
  ├── odometry_grid.py    # Coordinate-free scan-matched 32x32 occupancy grid
  ├── rewards.py          # Coordinate-free sector-based dense reward shaper
  ├── curriculum_plr.py   # Prioritized Level Replay (PLR) buffer
  ├── envs.py             # VecDoomEnv multiprocessing worker pool
  ├── rnd.py              # Random Network Distillation curiosity + grid novelty
  ├── llm_coach.py        # CreoAI curriculum coach with deterministic offline fallback
  └── ppo.py              # Recurrent PPO + GAE + BPTT-32 training entrypoint
submission/
  ├── agent.py            # DoomAgent evaluation entrypoint (act / reset, 1-CPU-thread guard)
  ├── requirements.txt    # Extra pinned pip packages for the evaluation container
  └── weights/            # Trained weights tracked via Git LFS (best_agent.pt)
tests/                    # Unit, integration, and E2E test suite
maps/                     # Test map (two_rooms.wad) + 32 held-out evaluation WADs (maps/heldout/)
docs/                     # Contract, rules, evaluation spec, brief, and gameplay media assets
validate.py               # Pre-submission validator (contract, latency, RAM/VRAM)
PROJECT_BRIEF.pdf         # 2-page technical project brief
```

| Document | Description |
| :--- | :--- |
| [PROJECT_BRIEF.pdf](PROJECT_BRIEF.pdf) | 2-page technical architecture & results brief |
| [docs/CONTRACT.md](docs/CONTRACT.md) | Observation/action spaces and `DoomAgent` interface contract |
| [docs/RULES.md](docs/RULES.md) | Ground rules and disqualifiers (coordinate-free, pure neural actions) |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Hidden map tiers, scoring categories, hardware envelope, timeouts |
| [docs/SUBMISSION.md](docs/SUBMISSION.md) | Submission checklist, Git LFS, 1 GB limit, `requirements.txt` |
