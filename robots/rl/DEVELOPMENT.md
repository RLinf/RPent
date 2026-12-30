# Developing and debugging the RUA-R1 simulator integration

[Simulator setup](README.md) · [Evaluation](eval/README.md) · [Evaluation protocol](eval/PROTOCOL.md)

## Perception and control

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

## Running the services

The training head routes each environment to its own pool on each simulator host. [The launch script](deploy/run_services.sh) reads the stage template to select the same environments for the routers and workers. This keeps ports consistent across hosts. It places Isaac Sim caches and Unity temporary files on local storage so the nodes can share model weights without sharing writable caches.

For evaluation the [launcher](eval/run_eval.sh) points the worker environments at the workspace and the rollout client at the RPent checkout. It runs one simulator pool at a time on the evaluation node.

<details>
<summary>Serving and context management</summary>

| Parameter | Value | Notes |
| :--- | :---: | :--- |
| `thinking` / `max_tokens` | `True` / `8192` | `--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder`; `finish_reason="length"` terminates the episode. |
| `context_window` / `compaction_max_tokens` | `131072` / `115000` | Dynamic compaction using the exact Qwen3.8 HF tokenizer. |
| `keep_messages` / `keep_recent_images` / `keep_recent_thinking` | `10` / `4` / `4` | `preserve_opening_images=True` always retains step-0 scene images. |
| `max_parallel_read_calls` / `max_output_retries` | `1` / `1` | The model calls one tool per turn. |
| Serving (`TP=4` H100 SGLang `0.5.22`) | `bfloat16`, FA3, `NEXTN` MTP | `mamba_full_memory_ratio=1.3`, `mamba_radix_cache_strategy=extra_buffer`, `NCCL_NVLS_ENABLE=0`. |

</details>

<details>
<summary>GPU Placement During Evaluation</summary>

The default layout keeps SGLang on GPUs 4–7. The runner reuses the LIBERO pool for LIBERO-PRO and starts one pool at a time for the other benchmarks.

| Simulators | Placement on GPUs 0–3 |
| --- | --- |
| RoboLab, RoboDojo, RoboUniverse | Isaac Sim on 0–2, SAM 3 on 3 |
| RoboPaint | Unity on 3 with Xorg display `:103`, DINOv2 and SigLIP on 2 |
| LIBERO, LIBERO-PRO, Meta-World, ManiSkill, RoboTwin | Headless EGL or Vulkan across 0–3 |

The [runner](eval/scripts/run_tier1_eval.py) sets concurrency per benchmark. If you remap GPUs, keep the inference and simulation lists disjoint and start Xorg on the last simulation GPU with display number `100 + GPU index`.

</details>
