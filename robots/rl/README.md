# RUA-R1 Simulator Setup

[RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) runs the robot tools and simulator workers. [RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) sends tasks to those workers and trains the model. [Set up the shared workspace](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md) first. Mount `RPENT_ROOT` at the same absolute path on all nodes.

To try [Stage 1](https://huggingface.co/RLinf/RUA-R1-Stage1) or [Stage 2](https://huggingface.co/RLinf/RUA-R1), [run two LIBERO episodes](eval/README.md#quick-start) on one dedicated eight-GPU node. The evaluation runner starts its own simulators.

## Multi-Node Training

Both 27B configurations use 128 H100s on 16 training nodes and 64 H100s on eight simulator nodes. Run the pools on the simulator nodes and one router per environment on the training head. Keep the services on a private network.

| Training stage | Simulator template | Environment ports | RoboPaint Xorg GPUs |
| --- | --- | --- | --- |
| 1 · steps 1–65 | [Five simulators](deploy/sim_services_stage1_5env_h100.example.yaml) | LIBERO 28561, RoboLab 28564, Meta-World 28565, RoboPaint 28566, ManiSkill 28567 | 6, 7 |
| 2 · steps 66–200 | [Seven simulators](deploy/sim_services_stage2_7env_h100.example.yaml) | Stage 1 plus RoboTwin 28562 and RoboDojo 28563 | 5, 6, 7 |

### Required Assets

Store assets in `$RPENT_ROOT/assets/`. For Stage 1 (218 tasks, 7,650 scenarios), complete the common installation, both Stage 1 sections and image generation. Stage 2 expands the training set to 332 tasks and 13,890 scenarios.

| Stage | What to prepare |
| --- | --- |
| 1 | Request access to [SAM 3](https://huggingface.co/facebook/sam3) and download the Isaac Sim 5.0 asset pack below (about 150 GB plus space for extraction). |
| 1 | Install the AgentArk player and mod, then [generate the RoboPaint training set](#robopaint-training-images). Stage 1 reads 400 references. Stage 2 adds 500 references with masks. |
| 2 | Install [RoboTwin](#robotwin) and [RoboDojo](#stage-2). Supply `robotwin/train_seeds.json` separately. The [evaluation guide](eval/README.md#four-benchmark-evaluation) uses the bundled test splits. |

<details>
<summary>Download the three Isaac Sim 5.0 archives once on shared storage</summary>

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
mkdir -p "$RPENT_ROOT/assets/isaac_nucleus"
cd "$RPENT_ROOT/assets/isaac_nucleus"
wget -c https://download.isaacsim.omniverse.nvidia.com/isaac-sim-assets-complete-5.0.0.zip.{001,002,003}
cat isaac-sim-assets-complete-5.0.0.zip.{001,002,003} > isaac-sim-assets-complete-5.0.0.zip
unzip -qn isaac-sim-assets-complete-5.0.0.zip
test -d Assets/Isaac/5.0/Isaac && test -d Assets/Isaac/5.0/NVIDIA
```

</details>

### Prepare the Simulator Nodes

On every simulator node, install the NVIDIA driver, EGL, Vulkan, Xorg, a C++ compiler and CUDA with NVCC. Match NVCC to the workers' PyTorch builds. The [RoboLab environment](requirements/rl-robolab.txt) uses CUDA 12.8, while the RLinf training environment uses CUDA 13. Check the templates' `/usr/local/cuda/lib64` and `/etc/vulkan/icd.d/nvidia_icd.json` paths against the simulator hosts.

Run the following installations **once** on shared storage in a fresh Bash shell with Git LFS, [uv](https://docs.astral.sh/uv/getting-started/installation/) and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). Review the Isaac Sim license and privacy settings in the templates first. Run each installation block from the RPent checkout unless it changes directories.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
export LIBERO_CONFIG_PATH="$RPENT_ROOT/assets/libero-config"
mkdir -p "$LIBERO_CONFIG_PATH" "$RPENT_ROOT/envs"
hf auth login
hf download facebook/sam3 sam3.pt --local-dir "$RPENT_ROOT/assets"
./rpent-install.sh install model-sam3 --venv "$RPENT_ROOT/envs/sam3"
./rpent-install.sh install robot-libero --venv "$RPENT_ROOT/envs/libero"
"$RPENT_ROOT/envs/libero/bin/liberopro-download-assets" --skip-existing
```

The [LIBERO-PRO runtime](https://rpent.readthedocs.io/en/latest/rst_source/simulators/libero.html) serves the standard suites and their perturbations. For evaluation only, install the selected simulators and skip the training pools and routers.

<details>
<summary>Stage 1 · RoboLab, Meta-World and ManiSkill</summary>

The [RoboLab installer](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/requirements/install.sh) pins the revision used by the [120-task catalog](../robolab/task_catalog.json). Install the [system dependencies](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robolab.html) on every simulator node before using `--no-root`.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RLinf"
UV_TORCH_BACKEND=cu128 bash requirements/install.sh embodied \
  --env robolab --torch 2.7.0 --install-rlinf --no-root --venv "$RPENT_ROOT/envs/robolab"
git -C "${ROBOLAB_PATH:-$RPENT_ROOT/envs/robolab/robolab}" lfs pull
cd "$RPENT_ROOT/repos/RPent"
uv pip install --python "$RPENT_ROOT/envs/robolab/bin/python" \
  -e . pydantic-ai-slim==2.53.0 fastapi uvicorn httpx==0.28.1 jsonschema scipy pillow
```

Skip the following block if you only need the four core benchmarks.

```bash
for name in metaworld maniskill; do
  uv venv --python 3.11 "$RPENT_ROOT/envs/$name"
  uv pip install --python "$RPENT_ROOT/envs/$name/bin/python" \
    -r "robots/rl/requirements/rl-$name.txt" pydantic-ai-slim==2.53.0 fastapi uvicorn httpx==0.28.1 jsonschema scipy pillow
done
export MS_ASSET_DIR="$RPENT_ROOT/assets/maniskill"
"$RPENT_ROOT/envs/maniskill/bin/python" -m mani_skill.utils.download_asset all -y
```

The last command downloads the full ManiSkill asset collection. For a smaller installation, [download task-specific assets](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/quickstart.html) for the 22 tasks in [the manifest](eval/benchmarks/tier1/maniskill_220.jsonl).

</details>

<details>
<summary>Stage 1 · RoboPaint worker and scoring service</summary>

The paper calls RoboPaint **ArkPaint**. Install the [Linux player](https://huggingface.co/datasets/P90-RushB/AgentArk/tree/main/artifacts/envs/1.0.5/linux) and [task 107](https://huggingface.co/datasets/P90-RushB/AgentArk/tree/main/artifacts/tasks/0100-0199/0107-RobotPainting/task-v1/env-1.0.5/linux) together. The player and mod supply the simulator. Generate the training references in the next step.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
paint="$RPENT_ROOT/assets/robopaint"
player="artifacts/envs/1.0.5/linux/AgentArk-env-1.0.5-linux.zip"
mod="artifacts/tasks/0100-0199/0107-RobotPainting/task-v1/env-1.0.5/linux/RobotPainting-task-v1-env-1.0.5-linux.zip"
hf download P90-RushB/AgentArk "$player" "$mod" --repo-type dataset --local-dir "$paint"
unzip -qn "$paint/$player" -d "$paint"
ln -sT "$paint/AgentArk-env-1.0.5-linux" "$paint/runtime"
chmod +x "$paint/runtime/AgentArk.x86_64"
unzip -qn "$paint/$mod" -d "$paint/runtime/AgentArk_Data/Resources/Mods/all_tasks/RobotPainting"
```

Use the [Python 3.10.12 worker](requirements/rl-robopaint.txt) for Unity. A separate service scores the canvas with DINOv2 and SigLIP. The training head uses the same `robopaint-reward` interpreter for its routers.

```bash
uv venv --python 3.10.12 "$RPENT_ROOT/envs/robopaint"
uv pip install --python "$RPENT_ROOT/envs/robopaint/bin/python" \
  -r robots/rl/requirements/rl-robopaint.txt
uv venv --python 3.11 "$RPENT_ROOT/envs/robopaint-reward"
uv pip install --python "$RPENT_ROOT/envs/robopaint-reward/bin/python" \
  -e . pydantic-ai-slim==2.53.0 fastapi uvicorn httpx==0.28.1 jsonschema scipy \
  pillow==13.0.0 python-multipart torch torchvision transformers

models="$RPENT_ROOT/assets/robopaint/models"
hf download facebook/dinov2-base config.json preprocessor_config.json model.safetensors \
  --revision f9e44c814b77203eaa57a6bdbbd535f21ede1415 \
  --local-dir "$models/dinov2-base"
hf download google/siglip-so400m-patch14-384 config.json preprocessor_config.json model.safetensors \
  --revision 9fdffc58afc957d1a03a25b10dba0329ab15c2a3 \
  --local-dir "$models/siglip-so400m-patch14-384"
```

</details>

### RoboPaint Training Images

If you already have the paper catalog and images in `$RPENT_ROOT/assets/robopaint/robopaint-20261202-v2/`, skip this step. Otherwise, install Cairo (`libcairo2` on Ubuntu) and run this once with Git, curl and uv. Image generation uses only the CPU.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
uv pip install --python "$RPENT_ROOT/envs/robopaint-reward/bin/python" cairosvg==2.8.2
bash robots/rl/deploy/prepare_robopaint.sh
```

The [script](deploy/prepare_robopaint.sh) runs the [RPent generator](https://github.com/RLinf/RPent/blob/f05c757eb09656842585c15624b29d829455b533/tools/rl/jobs/build_robopaint_dataset.py) with seed 107, the scorer's palette, DejaVu Sans Bold, Noto Sans CJK SC Bold and Twemoji v14.0.2. Check `build-report.json` for **900 references and 500 masks**. The generator omits the unused photo tier, so `asset_set_complete` is false. The checksums in the catalog verify the rebuilt images. We have not compared them with the original training files.

### Start the Pools

On each simulator node, check that the displays for your stage are free. Store logs by hostname and keep the Isaac Sim cache and Unity temporary files on local storage. When switching to Stage 2, stop the Stage 1 supervisors and release their displays, then repeat with `stage=2`.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
stage=1
deploy=robots/rl/deploy
if [ "$stage" = 1 ]; then
  template=sim_services_stage1_5env_h100.example.yaml
  displays="6 7"
else
  template=sim_services_stage2_7env_h100.example.yaml
  displays="5 6 7"
fi
node_dir="$RPENT_ROOT/logs/$(hostname)"
scratch="${TMPDIR:-/tmp}/rua-r1-$USER"
mkdir -p "$node_dir" "$scratch/isaac_caches" "$scratch/tmp_robopaint"
sed -e "s|/path/to/rpent_ppo/logs|$node_dir|g" \
    -e "s|/path/to/rpent_ppo/isaac_caches|$scratch/isaac_caches|g" \
    -e "s|/path/to/rpent_ppo/tmp_robopaint|$scratch/tmp_robopaint|g" \
    -e "s|/path/to/rpent_ppo|$RPENT_ROOT|g" \
    "$deploy/$template" > "$node_dir/pools.yaml"
bash "$deploy/start_headless_xorg.sh" start "$displays" 100
"$RPENT_ROOT/envs/libero/bin/python" -m robots.rl.deploy.serve --config "$node_dir/pools.yaml"
```

Wait for `Sam3Pool ready` and `ALL SERVICES READY`. Leave the supervisor running. From a second shell on each node, verify SAM 3 over RPC and the reward service over HTTP. Check `$RPENT_ROOT/logs/` if a service fails.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
"$RPENT_ROOT/envs/libero/bin/python" - <<'PY'
from rpent.utils.rpc import make_rpc_client
client = make_rpc_client("http://127.0.0.1:28520")
assert client.call("healthz", timeout_s=5)["status"] == "ok"
client.close()
print("SAM 3 ready")
PY
curl -fsS http://127.0.0.1:28569/health
```

### Start the Routers and Check Capacity

On the training head, save the eight simulator nodes' private IPs in `$RPENT_ROOT/sim-nodes.txt`, one per line. Generate the [router configuration](deploy/sim_routers_7env.example.yaml) using the `robopaint-reward` interpreter above. Set `stage=2` when switching to the seven pools.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
stage=1
py="$RPENT_ROOT/envs/robopaint-reward/bin/python"
"$py" - "$stage" <<'PY'
import os, sys, yaml
from pathlib import Path

root = Path(os.environ["RPENT_ROOT"])
hosts = (root / "sim-nodes.txt").read_text().split()
assert len(hosts) == len(set(hosts)) == 8
template = Path("robots/rl/deploy/sim_routers_7env.example.yaml")
config = yaml.safe_load(template.read_text().replace("/path/to/rpent_ppo", str(root)))
if sys.argv[1] == "1":
    for name in ("robotwin", "robodojo"):
        del config["routers"][name]
for router in config["routers"].values():
    router["backends"] = [f"http://{host}:{router['port']}" for host in hosts]
(root / "routers.yaml").write_text(yaml.safe_dump(config))
PY
"$py" -m robots.rl.deploy.serve --config "$RPENT_ROOT/routers.yaml"
```

Run the check below in a second shell on the training head. Expect one line per environment (five in Stage 1, seven in Stage 2). Each router must see eight backends and all configured workers.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
"$RPENT_ROOT/envs/robopaint-reward/bin/python" - <<'PY'
import os, httpx, yaml
from pathlib import Path

root = Path(os.environ["RPENT_ROOT"])
for name, router in yaml.safe_load((root / "routers.yaml").read_text())["routers"].items():
    url = f"http://127.0.0.1:{router['port']}/health"
    pool = httpx.get(url, trust_env=False, timeout=30).json()
    assert pool["ok"] and len(pool["backends"]) == 8, pool
    assert pool["workers_total"] == pool["workers_target"] > 0, pool
    print(name, pool["workers_total"])
PY
```

Return to [RLinf to launch training](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#3-start-the-simulators-and-ray). To shut down, press `Ctrl+C` in each supervisor terminal and run `bash "$deploy/start_headless_xorg.sh" stop "$displays" 100` on each simulator node.

### RoboTwin

Install [RoboTwin](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robotwin.html) for the [four-benchmark evaluation](eval/README.md#four-benchmark-evaluation) or Stage 2 training. Keep the asset directory writable during the first launch so cuRobo can resolve absolute paths.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
./rpent-install.sh install robot-robotwin --torch-backend cu128 --venv "$RPENT_ROOT/envs/robotwin"
"$RPENT_ROOT/envs/robotwin/bin/robotwin-download-assets" --output "$RPENT_ROOT/assets/robotwin"
```

### Stage 2

Install [RoboTwin](#robotwin) first. Supply the separate RoboTwin training split from Table 8 (40 collision-checked seeds per task across 50 tasks, 2,000 cases from seeds 0–1133) in `$RPENT_ROOT/assets/robotwin/train_seeds.json`. The file contains `task_config` and a `tasks` map from each task name to records with `seed` and `task_language`. Preserve any `fallback_seeds`. Use the bundled [test seeds](../../components/sim/robotwin/eval/demo_randomized.json) only for evaluation.

Install [RoboDojo](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robodojo.html) alongside RoboTwin. RLinf reads the 54 task definitions from `task/RoboDojo/config/`.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
./rpent-install.sh install robot-robodojo --torch-backend cu128 --venv "$RPENT_ROOT/envs/robodojo"
git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git "$RPENT_ROOT/assets/robodojo"
hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
  --include 'Assets/**' --local-dir "$RPENT_ROOT/assets/robodojo"
```

## Evaluation and Hardware

- [Run four benchmarks](eval/README.md#four-benchmark-evaluation) or [check the requirements for all nine](eval/README.md#benchmark-coverage).
- [Franka FR3 / Panda](real_robot/real_franka/README.md) · [Calibration and troubleshooting](REAL_FRANKA_GUIDE.md)
- [ARX X5](real_robot/real_arx/README.md) · [中文指南](real_robot/real_arx/README.zh-CN.md) · [Calibration and recovery](REAL_ARX_GUIDE.md)

<details>
<summary>RUA-Harness interface, source layout and tests</summary>

The agent calls `view_env`, `segment` and `back_project` to inspect RGB-D observations and estimate 3D poses. It sends motion and gripper commands through `execute_actions`. All robots use a right-handed base frame (+X forward, +Y left, +Z up) and a grasp center between the gripper pads. Context compaction retains the opening views.

- [Environment adapters](envs/) · [Protocol and context](protocol/) · [Prompts](prompts/) · [Robot configurations](configs/)
- [Worker pools and routers](pool/) · [Deployment templates](deploy/) · [Dependencies](requirements/)
- [RoboPaint reward](reward/) · [RoboUniverse](robouniverse/) · [Physical robots](real_robot/)

```bash
pytest -q tests/unit_tests/robots/rl/test_rl_core.py \
  tests/unit_tests/robots/rl/test_metaworld_episode.py \
  tests/unit_tests/robots/rl/test_maniskill_episode.py \
  tests/unit_tests/robots/robolab/
```

</details>
