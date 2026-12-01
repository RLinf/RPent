Remote Services and Parallel Runs
=================================

The examples below use LIBERO with Pi0.5 VLA and SAM3. By default, RPent starts
and stops these services and the environment with each run. Configure external
endpoints when services live on different hosts or are reused across tasks.
For WAM worker deployment, see :ref:`action-model-deployment`.

Three flags set the endpoints: ``--env-endpoint`` for the LIBERO
environment, ``--am-endpoint`` for the selected action model, and ``--sam3-endpoint``
for SAM3. Each takes ``[protocol://]HOST:PORT`` — HTTP when the protocol is
omitted, or ``socket://`` for socket RPC.

Dashboard Sessions do not support ``--env-endpoint`` because every TaskRun
uses a fresh environment service. ``--am-endpoint`` and ``--sam3-endpoint``
remain available in Dashboard mode.

LIBERO Environment Service
--------------------------

One environment service is pinned to a suite, task, seed, and max episode
steps; those values must match the RPent client exactly. On the env host,
install ``sim-libero`` in its own environment and start the service:

.. code-block:: bash

   ./rpent-install.sh install sim-libero --venv .venv-sim-libero
   source .venv-sim-libero/bin/activate
   export LIBERO_TYPE=pro
   python -m components.sim.libero.env_server \
     --suite libero_object_swap --task 2 --seed 0 \
     --max-episode-steps 10000 \
     --cuda-device 0 \
     --transport http --host 0.0.0.0 --port ENV_PORT

The environment service is task-bound. To change any of those parameters,
stop the old service and start a new one.

Pi0.5 VLA Service
-----------------

On the VLA host, install the model service in its own environment, then set
the checkpoint path and start the HTTP service:

.. code-block:: bash

   ./rpent-install.sh install model-openpi infra-rlinf --venv .venv-openpi
   source .venv-openpi/bin/activate
   export PI05_CHECKPOINT_PATH=/path/to/rlinf-pi05-libero-130-fullshot-sft
   python -m components.models.openpi.server \
     --embodiment libero \
     --cuda-device 0 \
     --transport http --host 0.0.0.0 --port VLA_PORT

The VLA service loads the model once and can be reused by multiple RPent runs.

.. _apxinf-vla-service-optional:

APXInf VLA Service (Optional)
-----------------------------

Use the APXInf adapter in place of the Pi0.5 service. Follow the
`APXinf-robo installation instructions <https://github.com/RLinf/APXinf-robo#build-apxinf-robo>`_
in an environment with RPent installed. The ``libero`` and ``serve`` extras in
the upstream instructions are not required for this RPent RPC endpoint. The
planner and environment can keep their existing LIBERO installation, including
its OpenPI dependency.

Prepare a compatible Pi0.5 LIBERO checkpoint, SentencePiece tokenizer and
normalization statistics.

Start the service with that environment's Python:

.. code-block:: bash

   python -m components.models.apxinf.server \
     --embodiment libero \
     --model-path /path/to/pi05-libero \
     --tokenizer-path /path/to/tokenizer.model \
     --norm-stats-path /path/to/norm_stats.json \
     --precision bf16 \
     --transport http --host 127.0.0.1 --port 8220

Add ``--am-endpoint http://127.0.0.1:8220`` to the LIBERO command. For remote
access, bind to a reachable interface and use the server's address. Stop this
external service yourself when finished. Omitting the endpoint starts OpenPI.
APXInf-robo's native OpenPI WebSocket server is not an RPent RPC endpoint;
use the adapter above.

The adapter supports eval mode with these checkpoint configurations:

- ``libero``: two views, five flow steps, ten predicted actions; returns the
  first five as float32 in environment units.
- ``dual_franka``: body-frame delta TCP rot6d checkpoint, three views;
  returns 20 absolute-pose actions of width 20.
- ``yam``: delta-joint checkpoint, three views; returns 30 absolute qpos14
  actions. The YAM tool executes five per call.

When changing ``--embodiment``, select the matching APXInf-robo preset, checkpoint
and statistics. Dual-Franka and YAM remain experimental; checkpoint export,
numerical parity and real-robot execution still need validation. The adapter
requires APXInf-compatible weights and does not convert raw RLinf
``actor/model_state_dict/full_weights.pt``. Single-arm ``franka`` is not supported.

SAM3 Service
------------

On the SAM3 host, install ``model-sam3`` in its own environment, set the local
checkpoint path, and start the HTTP service:

.. code-block:: bash

   ./rpent-install.sh install model-sam3 --venv .venv-sam3
   source .venv-sam3/bin/activate
   export SAM3_CHECKPOINT_PATH=/path/to/sam3/sam3.pt
   python -m components.models.sam3.server \
     --cuda-device 0 \
     --transport http --host 0.0.0.0 --port SAM3_PORT

The SAM3 service loads the model once and can be reused by multiple RPent runs.

Connect RPent
-------------

On the machine that runs RPent, point at the three endpoints. Suite, task,
seed, and max episode steps must match the environment service:

.. code-block:: bash

   rpent \
     --robot libero \
     --suite libero_object_swap --task 2 --seed 0 \
     --libero-type pro --max-episode-steps 10000 \
     --env-endpoint http://ENV_HOST:ENV_PORT \
     --am-endpoint http://VLA_HOST:VLA_PORT \
     --sam3-endpoint http://SAM3_HOST:SAM3_PORT \
     --planner claude_code --model claude-opus-4-8

Replace each ``*_HOST`` with a reachable address of the machine that runs
that service, and each ``*_PORT`` with the free port you chose at startup.
Any of the three endpoint flags can be omitted; when one is unset, RPent
spawns that service locally on a free port. All three default to HTTP when
the protocol is omitted, and all three accept ``socket://HOST:PORT``.

.. _action-model-deployment:

Action-Model Deployment and Task Runs
-------------------------------------

Common action-model options, GPU selection, and compatibility aliases are described
in :doc:`cli`. Each standalone worker's ``--help`` lists its own unprefixed
options, such as ``--config`` or ``--predict-future``. For UniWAM deployment on
RoboTwin, see :ref:`uniwam-backend` in :doc:`../simulators/robotwin`.

Start a Standalone Worker
~~~~~~~~~~~~~~~~~~~~~~~~~

For repeated tasks, start a worker once using the commands below, then connect
each RPent run with ``--am-endpoint``. The worker stays loaded when RPent exits;
stop it separately when finished. Alternatively, use the per-run deployment
examples below to let RPent start and stop the worker automatically.

Prepare the official model environment, checkpoint, and auxiliary files first.
Install the RPent runtime dependencies there as well; ``PYTHONPATH`` only makes
the checkout importable and does not install dependencies. Keep the simulator in
the RPent environment. From the provisioned Cosmos source directory:

.. code-block:: bash

   PYTHONPATH=/path/to/RPent /path/to/cosmos/.venv/bin/python \
     -m components.models.cosmos_policy.server \
     --checkpoint /path/to/cosmos-libero --cuda-device 0 --port 8116

The checkpoint directory contains ``Cosmos-Policy-LIBERO-Predict2-2B.pt``,
``libero_dataset_statistics.json``, and ``libero_t5_embeddings.pkl``.
``--dataset-stats`` and ``--text-embeddings`` override the auxiliary paths.
Defaults are five action denoising steps, seed 1, 16 actions per prediction,
and no future-state/value generation. ``--cached-instructions-only`` rejects
uncached instructions; otherwise the official runtime handles uncached text.
``--predict-future`` enables optional outputs, which RPent does not use for planning.

For Fast-WAM, use its provisioned environment. The LIBERO worker requires
RLinf's ``release/v0.4`` Fast-WAM integration and the Fast-WAM revision selected
by RLinf's ``requirements/install.sh`` (verified with
``45d8e1458921d83f8ad6cf9ce993d371208dabd0``). Prepare these together using
RLinf's ``bash requirements/install.sh embodied --model fastwam``; arbitrary
Fast-WAM revisions can have incompatible VAE interfaces. RoboTwin retains its
official Fast-WAM path because this RLinf policy does not implement its
three-camera/qpos14 interface.

.. code-block:: bash

   CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/path/to/RPent \
     /path/to/fast-wam/venv/bin/python \
     -m components.models.fast_wam.server \
     --platform libero --checkpoint /path/to/fast-wam-libero.pt \
     --config /path/to/worker.yaml --dataset-stats /path/to/dataset_stats.json \
     --port 8117

LIBERO uses RLinf's native model YAML. RPent supplies the checkpoint and dataset
statistics paths from the deployment arguments; RLinf composes the official
model/processor configuration and resolves inference options. Match the official
configuration and overrides to the checkpoint; model and processor composition
belongs to ``fastwam.config_dir/config_name/overrides``, and the worker
advertises the loaded policy's executable chunk size.

.. dropdown:: Fast-WAM LIBERO Worker YAML Example

   .. code-block:: yaml

      action_horizon: 32
      num_action_chunks: 10
      num_inference_steps: 20
      binarize_gripper: true
      seed: 1
      fastwam:
        config_dir: /path/to/FastWAM/configs
        config_name: sim_libero
        overrides: []

RoboTwin needs ``--platform robotwin`` with its own checkpoint and configuration.
Its YAML supplies resolved Hydra ``model`` and ``processor`` mappings, with the
processor taken from the official configuration's ``data.train.processor``, plus
``action_horizon``, ``execute_steps``, ``video_size``, and ``concat``.
``inference_options`` are forwarded to the official ``model.infer_action`` and
cannot override encoded observations or ``action_horizon``. Enable the text
encoder in the model configuration for uncached instructions. ``execute_steps``
must be positive, no larger than ``action_horizon``, and is advertised as
executable ``chunk_size``. The worker checks the fixed three-camera layout,
merged state/action keys, and absence of LIBERO gripper binarization at startup.

For Cosmos3, prepare a task-trained Cosmos3 checkpoint in Diffusers component
format and deploy SGLang using RLinf's ``Cosmos3 SGLang Evaluation`` guide.
Use an RLinf checkout containing ``Cosmos3SGLangAdapter`` and its matching
SGLang dependencies. The RPC worker runs in that environment:

.. code-block:: bash

   PYTHONPATH=/path/to/RPent:/path/to/RLinf /path/to/sglang-env/bin/python \
     -m components.models.cosmos3.server \
     --platform libero --checkpoint nvidia/cosmos3-nano-libero10-sdg-export-S2_s43 \
     --config /path/to/cosmos3.yaml \
     --sglang-endpoint http://127.0.0.1:30000 --port 8118

``--checkpoint`` identifies the model served by SGLang; the RPC worker does not
load weights or require them on its host, but it requires the local action
statistics referenced by its configuration. ``cosmos3.yaml`` contains resolved
RLinf configuration without Hydra ``defaults`` composition. Match these settings
and normalization statistics to the checkpoint's training configuration. SGLang
owns the model process and GPU allocation; stopping the RPent worker does not
stop SGLang, and ``--am-cuda-device`` configures only the local RPC worker
process.

.. dropdown:: Cosmos3 LIBERO Worker YAML Example

   For a LIBERO rot6d checkpoint trained with the standard Cosmos3 configuration:

   .. code-block:: yaml

      env:
        eval:
          env_type: libero
      rollout:
        model:
          raw_action_dim: 10
          action_dim: 7
          action_normalization: quantile_rot
          action_stats_path: /path/to/libero_native_frame_wise_relative_rot6d.json
          num_action_chunks: 16
          action_mode: policy
          action_fps: 20.0
          fps: 20
          num_inference_steps: 30
          action_view_point: ego_view
          num_frames: 17
          size: 320x192
        sglang:
          seed: 1
          http_timeout_s: 600
          server:
            batching_max_size: 1

Run Tasks Against an Existing Worker
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

From the RPent simulator environment, after preparing the platform assets and
planner credentials (see :doc:`../simulators/libero`), run any of the examples:

.. code-block:: bash

   # Cosmos worker already running on port 8116.
   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend cosmos-policy --am-endpoint http://127.0.0.1:8116 \
     --memory-profile local --planner api --model openai:gpt-5.5

   # Fast-WAM worker already running on port 8117.
   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend fast-wam --am-endpoint http://127.0.0.1:8117 \
     --memory-profile local --planner api --model openai:gpt-5.5

   # Cosmos3 RPC worker already running on port 8118.
   rpent --robot libero --suite libero_10 --task 0 \
     --am-backend cosmos3 --am-endpoint http://127.0.0.1:8118 \
     --memory-profile local --planner api --model openai:gpt-5.5

Change the task or suite for subsequent runs against the same compatible
worker. Model paths and inference options belong to worker deployment and are
not repeated in these task commands. Choose a planner model configured for
your provider. RoboTwin task commands are in :doc:`../simulators/robotwin`.

Let RPent Start a Worker
~~~~~~~~~~~~~~~~~~~~~~~~

These alternatives start a fresh worker for each RPent run and stop it on exit.
Use the same provisioned environments and model files as in standalone
deployment; RPent does not download weights or install model dependencies.
Replace the example paths with your deployment paths:

.. code-block:: bash

   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend pi05 --am-checkpoint /path/to/pi05-libero \
     --am-python /path/to/pi05-env/bin/python \
     --planner api --model openai:gpt-5.5

   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend cosmos-policy --am-checkpoint /path/to/cosmos-libero \
     --am-python /path/to/cosmos/.venv/bin/python --am-root /path/to/cosmos \
     --memory-profile local --planner api --model openai:gpt-5.5

   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend fast-wam --am-checkpoint /path/to/fast-wam-libero.pt \
     --am-python /path/to/fast-wam/venv/bin/python \
     --fast-wam-config /path/to/worker.yaml \
     --fast-wam-dataset-stats /path/to/dataset_stats.json \
     --memory-profile local --planner api --model openai:gpt-5.5

``--am-endpoint`` and ``--am-checkpoint`` are mutually exclusive. Cosmos
requires ``--am-root``; ``COSMOS_POLICY_PYTHON`` and ``COSMOS_POLICY_ROOT``
provide fallbacks for its Python executable and working directory. Fast-WAM
requires both ``--fast-wam-config`` and ``--fast-wam-dataset-stats``.
Cosmos3 requires ``--cosmos3-config`` and ``--cosmos3-sglang-endpoint``;
this starts the RPC worker against an already running SGLang service.

Custom RLinf Checkout
---------------------

The environment and VLA services import ``rlinf``. When starting them
manually against a development RLinf checkout instead of the installed
package, point ``PYTHONPATH`` at the checkout first:

.. code-block:: bash

   export PYTHONPATH=/path/to/rlinf:$PYTHONPATH

Servers spawned by RPent get this automatically: the checkout is resolved
from ``RPENT_RLINF_ROOT`` (or ``RLINF_REPO_PATH``), falling back to the
``rlinf`` directory next to the RPent checkout. A resolved path that does
not exist is harmless — Python ignores invalid ``PYTHONPATH`` entries —
so the servers import the installed ``rlinf`` package.

.. _libero-parallel-eval:

Parallel Evaluation
-------------------

The following example demonstrates parallel evaluation with LIBERO using
Pi0.5 VLA and SAM3. Other robots or evaluation setups may use different
services and endpoints.

To run the same LIBERO task concurrently, first start one Pi0.5 VLA service
and one SAM3 service as described above. After both services report the log line
``RPC server listening on ...``, pass the same endpoints —
``http://VLA_HOST:VLA_PORT`` and ``http://SAM3_HOST:SAM3_PORT`` — to every
concurrent ``rpent`` process, replacing the placeholders with the host addresses
and ports of the corresponding services.

When the services and RPent run on the same machine, the hosts can be
``127.0.0.1``. All processes then use the same VLA and SAM3 services. Leave
``--env-endpoint`` unset: each process starts its own ``env_server`` and keeps its
evaluation environment independent. The VLA and SAM3 models are loaded once, so
their services do not need to be started again for each run.

.. code-block:: bash

   pids=()

   for i in $(seq 1 10); do
     rpent --robot libero --libero-type pro \
       --suite libero_object_swap --task 2 --seed 0 \
       --planner claude_code --model claude-opus-4-8 \
       --am-endpoint http://VLA_HOST:VLA_PORT \
       --sam3-endpoint http://SAM3_HOST:SAM3_PORT \
       --output-dir logs/parallel_object_swap_t2_s0/run_$i &
     pids+=($!)
   done

   wait "${pids[@]}"

.. note::

   For long-running evaluations over SSH, start the shared services with
   ``nohup`` or in a ``tmux`` / ``screen`` session; a bare ``&`` may stop them
   when the SSH shell exits.

Access a Remote Dashboard
-------------------------

Start the Dashboard on the server with a fixed port:

.. code-block:: bash

   rpent --robot libero --dashboard --dashboard-port 8000 \
     --planner claude_code --model claude-opus-4-8

In a local terminal, forward the port, replacing ``USER@HOST`` with the server login:

.. code-block:: bash

   ssh -N -L 8000:127.0.0.1:8000 USER@HOST

Open ``http://127.0.0.1:8000`` in your local browser. Keep the SSH connection and server-side RPent process running; see :doc:`dashboard` for task controls.
