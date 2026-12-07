# Running LIBERO-Pro 80 on RPent (`rpent-port`)

This guide covers running the **LIBERO-Pro 80** evaluation suite (`{libero_spatial, libero_object, libero_goal, libero_10} × {task, swap}`, tasks `0–9`, `seed=0`) using the XR3 stateless code-policy stack ported onto RPent (`--planner stateless --code-api xr3 --pointing-mode molmo`).

---

## 1. Environment Setup

### 1.1 Python Environment & RPent Dependencies

Install the `robot-libero` component (or an editable checkout of this branch with LIBERO-Pro and planner/perception dependencies):

```bash
rpent-install install robot-libero --venv <VENV>
```

For manual/custom environments, ensure `<VENV>` has:
- This repository installed editable (or `PYTHONPATH=<REPO>` and `RPENT_REPO_ROOT=<REPO>` exported at runtime).
- `liberopro` installed from the `rpent` branch of `RLinf/LIBERO-PRO` (which exposes all 16 perturbation suites and reads each BDDL's `:language` tag).
- Planner backend dependencies: `openai-codex` (for `--stateless-backend codex`) and/or `pydantic-ai` (for `--stateless-backend api`).
- Sandbox/math runtime dependencies: `numpy`, `scipy`, `Pillow`, `torch`.

### 1.2 `nono` Sandbox (Required on Linux)

`--planner stateless` runs in `--policy-mode code`, which executes every model-generated Python cell inside a `nono` capability sandbox on Linux (`rpent/code_policy/sandbox.py`).

- Install `nono` (tested with `nono >= 0.82.0`) and ensure `nono` is on `PATH`.
- Verify before running:

```bash
which nono && nono --version
```

### 1.3 LIBERO-Pro HuggingFace Dataset Overlay

The upstream `LIBERO-PRO` git repository ships incomplete or zero-byte `.pruned_init` / BDDL files for several perturbation suites. Download the authoritative dataset snapshot from HuggingFace (`zhouxueyang/LIBERO-Pro`):

```bash
<VENV>/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='zhouxueyang/LIBERO-Pro',
    repo_type='dataset',
    local_dir='/path/to/liberopro_hf',
    allow_patterns=['bddl_files/**', 'init_files/**'],
)
"
```

Create a config directory (e.g., `/path/to/libero_pro_config`) containing a `config.yaml` whose `bddl_files` and `init_states` entries point to `/path/to/liberopro_hf/bddl_files` and `/path/to/liberopro_hf/init_files` (with `benchmark_root` and `assets` pointing at your `liberopro` installation), then export `LIBERO_CONFIG_PATH=/path/to/libero_pro_config` and `LIBERO_TYPE=pro`.

Verify benchmark loading and perturbed language tags:

```bash
LIBERO_TYPE=pro LIBERO_CONFIG_PATH=/path/to/libero_pro_config \
  <VENV>/bin/python -c "import liberopro.liberopro.benchmark as b; print(b.get_benchmark('libero_spatial_task')().get_task(0).language)"
```

### 1.4 Headless EGL & Loopback Proxy Hygiene

For headless Linux GPU servers, export:

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0   # match the EGL device for your target GPU
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy=127.0.0.1,localhost,::1
```

> Always keep `NO_PROXY=127.0.0.1,localhost,::1` set so local RPC calls to `env_server`, Molmo, and FastPerception never traverse an outbound HTTP/SOCKS proxy.

---

## 2. Perception Services (Molmo & FastPerception)

Under `--code-api xr3 --pointing-mode molmo`, two GPU perception services are used:

### 2.1 Molmo Server (Required for `--pointing-mode molmo`)

Launch one or more shared Molmo HTTP RPC servers (`components/models/molmo/server.py`):

```bash
MOLMO_CHECKPOINT_PATH=/path/to/Molmo2-8B \
PYTHONPATH=<REPO> RPENT_REPO_ROOT=<REPO> \
<MOLMO_VENV>/bin/python -m components.models.molmo.server \
  --transport http \
  --host 127.0.0.1 \
  --port 28320 \
  --cuda-device 0
```

Pass its URL via `--molmo-endpoint http://127.0.0.1:28320`. (For multi-GPU evaluation, run additional instances on separate ports/GPUs and distribute episodes across them.)

### 2.2 FastPerception Server (FastSAM-x + SigLIP2 Semantic Map)

The semantic map is **enabled by default** under `--code-api xr3` (`--map`; pass `--no-map` to disable for ablations). If `--semantic-map-endpoint` is omitted, RPent spawns a per-episode local server automatically; running a single shared server avoids duplicating GPU weights across concurrent lanes:

```bash
PYTHONPATH=<REPO> RPENT_REPO_ROOT=<REPO> \
<VENV>/bin/python -m components.models.fast_perception.server \
  --transport http \
  --host 127.0.0.1 \
  --port 28322 \
  --cuda-device 0 \
  --detector-checkpoint /path/to/FastSAM-x.pt \
  --matcher-checkpoint /path/to/siglip2-base-patch16-224
```

Pass its URL via `--semantic-map-endpoint http://127.0.0.1:28322`. (When using auto-spawn instead of a shared server, checkpoint paths can be overridden via `--fastsam-checkpoint` and `--siglip2-checkpoint`.)

---

## 3. Running LIBERO-Pro 80

The 80-task matrix consists of 8 suites × 10 tasks (`--task 0` through `--task 9`) at `--seed 0`:

- `libero_spatial_task`, `libero_spatial_swap`
- `libero_object_task`, `libero_object_swap`
- `libero_goal_task`, `libero_goal_swap`
- `libero_10_task`, `libero_10_swap`

### 3.1 Mode A: Codex Backend (`gpt-6-astra`, `high`)

Uses local Codex CLI OAuth authentication from `$CODEX_HOME` (defaults to `~/.codex`). Keep outbound HTTPS proxy variables if required by your network, while keeping `NO_PROXY` set for loopback services.

```bash
NO_PROXY=127.0.0.1,localhost,::1 no_proxy=127.0.0.1,localhost,::1 \
LIBERO_TYPE=pro LIBERO_CONFIG_PATH=/path/to/libero_pro_config \
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 \
PYDANTIC_AI_NO_BANNER=1 PYTHONPATH=<REPO> RPENT_REPO_ROOT=<REPO> \
<VENV>/bin/python -u -m rpent.cli.main \
  --robot libero \
  --libero-type pro \
  --suite libero_spatial_task \
  --task 0 \
  --seed 0 \
  --output-dir <OUT_DIR>/libero_spatial_task_t0_s0 \
  --planner stateless \
  --stateless-backend codex \
  --code-api xr3 \
  --pointing-mode molmo \
  --model gpt-6-astra \
  --reasoning-effort high \
  --max-episode-steps 6000 \
  --max-cells 120 \
  --code-max-calls 32 \
  --code-timeout-s 600.0 \
  --max-input-tokens 300000 \
  --planner-timeout-s 600 \
  --planner-wall-timeout-s 7080 \
  --no-am \
  --molmo-endpoint http://127.0.0.1:28320 \
  --semantic-map-endpoint http://127.0.0.1:28322
```

### 3.2 Mode B: OpenAI-Compatible API Endpoint (`--stateless-backend api`)

Prefix the model name with `openai-chat:` and supply `--base-url` and `OPENAI_API_KEY`:

```bash
OPENAI_API_KEY="$OPENAI_API_KEY" \
NO_PROXY=127.0.0.1,localhost,::1 no_proxy=127.0.0.1,localhost,::1 \
LIBERO_TYPE=pro LIBERO_CONFIG_PATH=/path/to/libero_pro_config \
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 \
PYDANTIC_AI_NO_BANNER=1 PYTHONPATH=<REPO> RPENT_REPO_ROOT=<REPO> \
<VENV>/bin/python -u -m rpent.cli.main \
  --robot libero \
  --libero-type pro \
  --suite libero_spatial_task \
  --task 0 \
  --seed 0 \
  --output-dir <OUT_DIR>/libero_spatial_task_t0_s0 \
  --planner stateless \
  --stateless-backend api \
  --code-api xr3 \
  --pointing-mode molmo \
  --model "openai-chat:<MODEL_NAME>" \
  --base-url "https://<YOUR_API_HOST>/v1" \
  --max-tokens 8192 \
  --reasoning-effort high \
  --max-episode-steps 6000 \
  --max-cells 120 \
  --code-max-calls 32 \
  --code-timeout-s 600.0 \
  --max-input-tokens 300000 \
  --planner-timeout-s 600 \
  --planner-wall-timeout-s 7080 \
  --no-am \
  --molmo-endpoint http://127.0.0.1:28320 \
  --semantic-map-endpoint http://127.0.0.1:28322
```

Optional API controls:
- `--model-settings '<json>'` or `--model-settings @settings.json`: passes provider settings (`temperature`, `top_p`, `presence_penalty`, `seed`, `parallel_tool_calls`, `extra_body`, `omit_reasoning_effort`).
- `--stateless-tool-choice {auto,required,python}`: defaults to `auto` for Qwen models and `python` otherwise.
- `--code-explanation` / `--no-code-explanation`: defaults to enabled for non-Qwen models and disabled for Qwen models.

---

## 4. XR3 ↔ RPent Flag Mapping (`xr3-eval80` Profile)

The table below aligns the `xr3-eval80` evaluation budget and runtime options between XR3 and RPent:

| Setting | XR3 CLI / Config | RPent CLI / Behavior | `xr3-eval80` Value |
| :--- | :--- | :--- | :--- |
| Env step budget | `--max-steps` | `--max-episode-steps` (with `ignore_done=True`, not clipped at native horizon) | `6000` |
| Max Python cells | `--max-decisions` | `--max-cells` | `120` |
| Max ACT / primitive calls per cell | `--max-act-calls` | `--code-max-calls` | `32` |
| Per-cell execution timeout | `--program-timeout` | `--code-timeout-s` | `600.0` s |
| Per-turn planner timeout | `--planner-timeout` | `--planner-timeout-s` | `600` s |
| Episode wall-clock timeout | Outer 7200 s cap | `--planner-wall-timeout-s` (clean stop with `wall_budget_exhausted`) | `7080` s (under 7200 s outer cap) |
| Pre-request input token cap | `--max-input-tokens` | `--max-input-tokens` | `300000` |
| Max output tokens (API mode) | `--api-max-output-tokens` | `--max-tokens` | `8192` |
| Reasoning effort | `--reasoning-effort` | `--reasoning-effort` | `high` |
| Observation resolution | 512×512 boundary RGB-D | Built into `--code-api xr3` (`DEFAULT_IMAGE_SIZE = 512`) | `512 px` |
| Feedback / history mode | `--history-mode full_feedback` | Built into `--planner stateless` (full structured cell feedback) | `full_feedback` |
| Teacher explanations on `robo.*` | `--python-explanation` / `--no-python-explanation` | `--code-explanation` / `--no-code-explanation` (auto-on for non-Qwen, auto-off for Qwen) | On (`gpt-6-astra`) |
| Visual grounding | Molmo surface pointing | `--pointing-mode molmo --molmo-endpoint <URL>` (or `--pointing-mode pixel`) | `molmo` |
| Semantic map | FastSAM-x + SigLIP2 | Enabled by default under `--code-api xr3` (`--map`, `--semantic-map-endpoint <URL>`); `--no-map` disables | Enabled |
| Action model (VLA / WAM / auto-pick) | Disabled (5 XR3 primitives) | `--no-am` (`--code-api xr3` exposes `move_pose`, `move_delta`, `set_gripper`, `ground`, `finish` only) | Disabled |
| Reset protocol | XR3 main `pruned_init` reset | `--reset-protocol xr3` (default when `--code-api xr3` is set; protocol ID `xr3_v3_reset_seed_v1`) | `xr3` (**see note below**) |

### Reset Protocol Note

- `--reset-protocol xr3` (automatically selected under `--code-api xr3`) idempotently reproduces **XR3 main's `pruned_init` reset sequence** (`components/sim/libero/reset_seed.py`).
- Other modes available via CLI are `upstream` (global default under `--code-api default`) and `seeded` (v2 hard-reset sampler reseeding).
- **TODO**: The authors' **native reset** variant (distinct from XR3 main's `pruned_init` path) is **not yet wired** into `components/sim/libero/reset_seed.py`.

---

## 5. Codex Transport Note (WebSocket → HTTP)

On our Linux evaluation hosts, Codex CLI WebSocket streams periodically stalled for **280–590 s** before falling back to HTTP. To eliminate these stalls without editing `$CODEX_HOME/config.toml`:

- `CodexStatelessBackend` (`rpent/stateless/backends.py`) injects a runtime provider override (`model_provider="rpent_openai"`, `requires_openai_auth=true`, **`supports_websockets=false`**) when using ChatGPT OAuth (`base_url is None`), forcing direct HTTP SSE transport.
- Internal Codex SDK retries default to `0` (`--codex-stream-max-retries 0`; pass `-1` to restore SDK defaults) so transient failures, capacity backoffs, and `--planner-wall-timeout-s` budgets are controlled uniformly by RPent's turn-level retry loop (`--planner-turn-retries`, `--planner-turn-retry-backoff-s`, `--planner-capacity-retries`).
- **Prompt cache note**: On the Codex backend, prompt-cache hits are bounded by per-turn ephemeral threads (capped around ~10,496 tokens), so the prefix-cache reuse gains of `full_feedback.history_first.v1` primarily apply to OpenAI-compatible API / vLLM endpoints.

---

## 6. Output Artifacts & Trajectory Export Compatibility

Each episode writes the following artifacts under `<output-dir>`:

- `result.json`: authoritative environment outcome (`solved`), planner finish verdict, and structured `stop_info` (`robots/libero/result.py`).
- `stateless/report.json`: episode summary (`stop_reason`, `stop_info`, cell/turn/call counts, token usage, retry counts, elapsed wall time, backend, model).
- `stateless/system_prompt.txt`: exact rendered system prompt.
- `stateless/turn_NNNN.json`: per-turn prompt `request_text`, input image metadata and relative paths (`stateless/input-images/turn_NNNN_II_<camera>.png`), submitted Python `code`, `accepted_cell`, token `usage`, reasoning/response observability metadata, retry attempts, and cell execution summary.
- `stateless/codex_input_audit.json` (Codex backend): prompt/template audit record.
- `code_policy/calls.jsonl`: ordered receipt log of every `robo.*` primitive call, including arguments, return payload, and `explanation`.
- Optional `--record-trajectory`: writes RPent's `schema_version: 5` environment trajectory (`trajectory/task.json` plus env action/observation logs).

### Compatibility with XR3 Authors' `exporter/SCHEMA.md`

- **Direct layout**: This branch does **not** write XR3's native `planner/turn_*.json` / `acts.jsonl` layout directly, does **not** bundle XR3's `xr3_python_export.py`, and `StatelessPlanner` does not yet mirror planner turns into `trajectory/planners.jsonl`.
- **Data completeness**: Every pre-cell input required for offline cell-level trajectory/SFT export (rendered system/user prompt text, 512×512 PNG camera frames, submitted Python cell code, ordered `robo.*` primitive call receipts with `explanation`, and the independent environment `result.json` verdict) is persisted on disk under `<output-dir>/stateless/`, `<output-dir>/code_policy/calls.jsonl`, and `<output-dir>/result.json`.
- **Conversion needed**: Exporting RPent runs into a downstream pipeline expecting `exporter/SCHEMA.md` currently requires a lightweight offline field-mapping adapter (no environment re-execution needed).

---

## 7. Known Limitations & TODOs

1. **Authors' native reset**: Not yet implemented; `--code-api xr3` currently defaults to `--reset-protocol xr3` (XR3 main `pruned_init` parity).
2. **Qwen / OpenAI-compatible endpoints**: `--stateless-backend api` supports OpenAI-compatible endpoints (including Qwen-specific defaults for `--stateless-tool-choice auto` and `--no-code-explanation`), but full 80-task validation on Qwen endpoints is still pending.
3. **Trajectory exporter bridge**: Offline adapter from RPent's `stateless/turn_*.json` + `code_policy/calls.jsonl` + `result.json` to the authors' `exporter/SCHEMA.md` (and/or `trajectory/planners.jsonl` capture) is tracked as follow-up work.
4. **Additional benchmarks**: VLABench and RoboPainter ports are not included on this branch (planned for next week).
5. **Prompt baseline**: Prompts are aligned with XR3 `XR3-V3@2a5919c`, including the `full_feedback.history_first.v1` layout (XR3 PR #49). It is automatically enabled under `--code-api xr3`; episode and per-turn artifacts (`stateless/report.json`, `stateless/turn_NNNN.json`) record `full_feedback_layout`, and serialized turns can be restored to structured feedback dicts via `rpent.stateless.restore_full_feedback` (`rpent/stateless/feedback_layout.py`).
