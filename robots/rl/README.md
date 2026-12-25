# RUA-Harness & Simulator Services (`robots/rl`)

`robots/rl` implements **RUA-Harness** and the disaggregated simulation, evaluation, and physical deployment stack for **RUA-R1** in **[RPent](https://github.com/RLinf/RPent)**. It exposes a single canonical robot-interaction interface across eight simulation environments (`libero`, `robolab`, `maniskill`, `metaworld`, `robopaint`, `robotwin`, `robodojo`, `robouniverse`) and physical Franka FR3 / ARX X5 stations, pairing with **[`RLinf:reproduce/rua-r1`](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1)** for asynchronous multi-environment RL training.

## RUA-Harness Interface

RUA-Harness keeps deterministic 3D projective geometry, coordinate canonicalization, and low-level motion tracking inside verified primitives so the VLM policy focuses on active perception, spatial reasoning, and closed-loop recovery:

- **Canonical Coordinate & TCP Contract**: Maps every embodiment into a right-handed mounting-base frame (`+X` forward, `+Y` left, `+Z` up) with inner-pad grasp-center TCPs, normalized gripper openings in `[0, 1]` with `jaw_mm` clearance feedback, and structured execution receipts.
- **Minimal Tool Surface**:
  - **Active Information Acquisition**: `view_env` (explicit RGB-D capture), `segment` (frozen SAM 3 instance masks), and `back_project` (depth unprojection to 3D surface quantiles and object yaw).
  - **Chunked Physical Control**: `execute_actions` dispatches ordered motion/gripper chunks with contact-non-blocking grasp handling and selective post-chunk view capture.
- **Bounded Dynamic Context**: Pins the opening `step=0` views while compacting older visual and reasoning turns once the active context exceeds the token budget.

## Directory Layout

| Path | Responsibility |
| :--- | :--- |
| `robots/rl/envs/` | Unified environment registry and per-simulator / physical robot adapters. |
| `robots/rl/protocol/` | Lightweight HTTP session client, schema validation, and dynamic conversation compaction. |
| `robots/rl/pool/` | Warm multi-GPU simulator workers, pool server, router, and VRAM admission control. |
| `robots/rl/deploy/` | Multi-node pool supervisor (`serve.py`) and YAML deployment templates for Stage 1 / Stage 2 clusters. |
| `robots/rl/eval/` | Frozen 9-benchmark evaluation manifests (`benchmarks/tier1/`) and async rollout runner ([`eval/README.md`](eval/README.md)). |
| `robots/rl/real_robot/` | Zero-shot physical robot launch scripts for Franka FR3 and ARX X5. |
| `robots/rl/reward/` & `robots/rl/robouniverse/` | RoboPaint visual scoring service and RoboUniverse OpenUSD runtime. |
| `robots/rl/prompts/`, `configs/`, `requirements/` | Unified prompts, real-robot YAML templates, and per-simulator dependency manifests. |

## Quick Start

### 1. Start Disaggregated Simulator Pools (for RL Training)

Copy a deployment template from `robots/rl/deploy/` (for example `sim_services.example.yaml` for a single 8-GPU node, or `sim_services_stage1_5env_h100.example.yaml` / `sim_services_stage2_7env_h100.example.yaml` for multi-node H100 training) and launch the supervisor:

```bash
python -m robots.rl.deploy.serve --config /path/to/sim_services.yaml

# Verify pool health (adjust port to match your YAML)
curl -s http://127.0.0.1:28561/health
```

For multi-node setups, front per-node pools with `python -m robots.rl.pool.server router` (`robots/rl/deploy/sim_routers_7env.example.yaml`), then launch RL training from the paired **`RLinf:reproduce/rua-r1`** checkout (`examples/agent/rpent/README.md`).

### 2. Run 9-Benchmark Simulation Evaluation

Follow [`robots/rl/eval/README.md`](eval/README.md) to evaluate checkpoints across all nine simulation benchmarks (`2,464` valid episodes, including zero-shot `LIBERO-PRO` and `RoboUniverse`).

### 3. Deploy Zero-Shot on Physical Robots

- **Franka FR3 / Panda (single & dual arm)**: quickstart in [`real_robot/real_franka/README.md`](real_robot/real_franka/README.md); calibration and troubleshooting in [`REAL_FRANKA_GUIDE.md`](REAL_FRANKA_GUIDE.md).
- **ARX X5 (single & dual arm)**: quickstart in [`real_robot/real_arx/README.md`](real_robot/real_arx/README.md) ([中文指南](real_robot/real_arx/README.zh-CN.md)); calibration and recovery reference in [`REAL_ARX_GUIDE.md`](REAL_ARX_GUIDE.md).

### 4. Run Unit Tests

```bash
pytest \
  tests/unit_tests/robots/rl/test_rl_core.py \
  tests/unit_tests/robots/rl/test_metaworld_episode.py \
  tests/unit_tests/robots/rl/test_maniskill_episode.py \
  tests/unit_tests/robots/robolab/ -q
```

---

## Reference

<details>
<summary>Per-Simulator Runtime Prerequisites</summary>

Each simulation engine runs in its own isolated Python environment to avoid physics/rendering dependency conflicts:

| Simulator | Dependency Manifest | Key Environment Variables / Notes |
| :--- | :--- | :--- |
| **LIBERO / LIBERO-PRO** | Standard RPent LIBERO env | Headless EGL (`MUJOCO_GL=egl`). |
| **Meta-World** | [`requirements/rl-metaworld.txt`](requirements/rl-metaworld.txt) | Python 3.11 with `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl`. |
| **ManiSkill 3** | [`requirements/rl-maniskill.txt`](requirements/rl-maniskill.txt) | Linux CUDA + Vulkan, `MS_ASSET_DIR`, plus a running SAM 3 endpoint. |
| **RoboLab-120** | [`requirements/rl-robolab.txt`](requirements/rl-robolab.txt) | Python 3.11 + Isaac Sim / `NVlabs/RoboLab`, `OMNI_KIT_ACCEPT_EULA=Y`; task catalog at [`robots/robolab/task_catalog.json`](../robolab/task_catalog.json). |
| **RoboTwin 2.0** | Standard RPent RoboTwin env | SAPIEN + cuRobo with SAM 3 endpoint. |
| **RoboDojo** | Standard RPent RoboDojo env | Isaac Sim 5.1 + cuRobo with `OMNI_KIT_ACCEPT_EULA=Y`. |
| **RoboPaint** | [`requirements/rl-robopaint.txt`](requirements/rl-robopaint.txt) + `.[robopaint-reward]` | Unity player (`AGENTARK_ENV_PATH`), dataset (`ROBOPAINT_DATASET_ROOT`), headless Xorg display, and the frozen DINOv2 + SigLIP visual reward server (`python -m robots.rl.reward.server`). |
| **RoboUniverse** *(OOD eval)* | [`requirements/rl-robouniverse.txt`](requirements/rl-robouniverse.txt) | Isaac Sim 5.1 with `ROBOUNIVERSE_RLINF_ROOT`, `ROBOUNIVERSE_SIM_PYTHON`, `ROBOUNIVERSE_DATA_ROOT`, and `RPENT_ROBOUNIVERSE_ASSET_CACHE`. |

</details>

## Explore RPent & RLinf

- **[RPent (`main`)](https://github.com/RLinf/RPent)** — Service-oriented, composable agentic infrastructure for the physical world ([Docs](https://rpent.readthedocs.io/en/latest/) · [Leaderboard](https://rpent.readthedocs.io/en/latest/rst_source/leaderboard/index.html) · [Harness VLA](https://arxiv.org/abs/2607.08448) · [Lento 1.0](https://arxiv.org/abs/2612.18627)).
- **[RLinf (`main`)](https://github.com/RLinf/RLinf)** — Open-source RL infrastructure for Embodied and Agentic AI ([Docs](https://rlinf.readthedocs.io/en/latest/) · [Paper](https://arxiv.org/abs/2509.15965) · [RUA-R1 Training Branch](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1)).
