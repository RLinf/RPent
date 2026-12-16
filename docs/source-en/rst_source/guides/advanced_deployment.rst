Remote Services and Parallel Runs
=================================

The examples below use LIBERO with Pi0.5 VLA and SAM3. By default, RPent starts
and stops these services and the environment with each run. Configure external endpoints when services live on different hosts or are
reused across tasks. See :ref:`action-model-deployment` below for WAM services
(Cosmos Policy, Fast-WAM, and Cosmos3).

Three flags set the endpoints: ``--env-endpoint`` for the LIBERO
environment, ``--am-endpoint`` for the selected action model, and ``--sam3-endpoint``
for SAM3. Each takes ``[protocol://]HOST:PORT`` — HTTP when the protocol is
omitted, or ``socket://`` for socket RPC.

Dashboard Sessions do not support ``--env-endpoint`` because every TaskRun
uses a fresh environment service. ``--am-endpoint`` and ``--sam3-endpoint``
remain available in Dashboard mode.

.. _remote-libero-environment:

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
To let RPent start and stop a Pi0.5 worker for a single run using a separate
Python environment instead of ``--am-endpoint``, pass ``--am-checkpoint`` and
``--am-python``:

.. code-block:: bash

   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend pi05 --am-checkpoint /path/to/pi05-libero \
     --am-python /path/to/pi05-env/bin/python \
     --planner api --model openai:gpt-5.5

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

.. _action-model-deployment:

WAM Services (Cosmos Policy, Fast-WAM, Cosmos3)
-----------------------------------------------

For repeated runs, start a WAM worker once and connect with ``--am-backend``
and ``--am-endpoint``; the worker stays loaded when RPent exits until you stop
it. You can also let RPent launch and stop a fresh worker per run with
``--am-checkpoint`` (mutually exclusive with ``--am-endpoint``). Common flags,
GPU selection, and compatibility aliases are listed in :doc:`cli`; each
standalone worker's ``--help`` lists its own unprefixed options (without the
``--fast-wam-`` or ``--cosmos3-`` prefix used on ``rpent``).

Prepare each model's official environment, checkpoint, and auxiliary files
separately, and install RPent's core runtime dependencies inside that
environment (``PYTHONPATH`` makes the checkout importable but does not install
dependencies). Keep the simulator in the RPent environment. For UniWAM on
RoboTwin, see :doc:`../simulators/robotwin`.

.. dropdown:: Cosmos Policy (LIBERO)

   Start the standalone worker from the provisioned Cosmos Policy source
   directory:

   .. code-block:: bash

      cd /path/to/cosmos
      PYTHONPATH=/path/to/RPent /path/to/cosmos/.venv/bin/python \
        -m components.models.cosmos_policy.server \
        --checkpoint /path/to/cosmos-libero --cuda-device 0 --port 8116

   The checkpoint directory must contain ``Cosmos-Policy-LIBERO-Predict2-2B.pt``,
   ``libero_dataset_statistics.json``, and ``libero_t5_embeddings.pkl`` (override
   with ``--dataset-stats`` and ``--text-embeddings``). Defaults are 5 action
   denoising steps, seed 1, 16 actions per prediction, and no future-state or
   value generation. Pass ``--cached-instructions-only`` to reject uncached
   instructions; ``--predict-future`` enables optional outputs that RPent does
   not use for planning.

.. dropdown:: Fast-WAM (LIBERO and RoboTwin)

   For LIBERO, prepare the model environment with RLinf ``release/v0.4`` using
   ``bash requirements/install.sh embodied --model fastwam`` (matching the pinned
   Fast-WAM revision ``45d8e1458921d83f8ad6cf9ce993d371208dabd0``; other revisions
   can have incompatible VAE interfaces). Start the worker:

   .. code-block:: bash

      CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/path/to/RPent \
        /path/to/fast-wam/venv/bin/python \
        -m components.models.fast_wam.server \
        --platform libero --checkpoint /path/to/fast-wam-libero.pt \
        --config /path/to/worker.yaml --dataset-stats /path/to/dataset_stats.json \
        --port 8117

   LIBERO uses an RLinf model YAML where RPent fills the checkpoint and dataset
   statistics paths from CLI flags:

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

   Match ``fastwam.config_dir``, ``config_name``, and ``overrides`` to the
   checkpoint.

   For RoboTwin, pass ``--platform robotwin`` with a RoboTwin checkpoint and a
   resolved Hydra YAML containing ``model``, ``processor`` (from
   ``data.train.processor``), ``action_horizon``, ``execute_steps`` (positive and
   no larger than ``action_horizon``), ``video_size``, and ``concat``. Optional
   ``inference_options`` are forwarded to model inference without overriding
   encoded observations or ``action_horizon``; enable the text encoder in the
   model configuration for uncached instructions.

.. dropdown:: Cosmos3 via SGLang (LIBERO)

   Prepare a task-trained Cosmos3 checkpoint in Diffusers component format and
   deploy SGLang following RLinf's Cosmos3 SGLang evaluation guide. Run the RPent
   RPC worker from that RLinf + SGLang environment:

   .. code-block:: bash

      PYTHONPATH=/path/to/RPent:/path/to/RLinf /path/to/sglang-env/bin/python \
        -m components.models.cosmos3.server \
        --platform libero --checkpoint nvidia/cosmos3-nano-libero10-sdg-export-S2_s43 \
        --config /path/to/cosmos3.yaml \
        --sglang-endpoint http://127.0.0.1:30000 --port 8118

   ``--checkpoint`` identifies the model served by SGLang; the RPC worker does
   not load weights on its own host, but it requires the local action statistics
   referenced in ``cosmos3.yaml``. Provide a resolved RLinf YAML (without Hydra
   ``defaults`` composition), for example for a LIBERO rot6d checkpoint:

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

   SGLang owns the model process and GPU allocation: stopping the RPent worker
   does not stop SGLang, and ``--am-cuda-device`` configures only the local RPC
   worker process.

Connect to a running WAM worker from the RPent simulator environment (see
:doc:`../simulators/libero` for assets and planner setup; pass
``--memory-profile local`` because no published Hugging Face memory corpus
exists for WAM backends):

.. code-block:: bash

   # Cosmos Policy worker on port 8116
   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend cosmos-policy --am-endpoint http://127.0.0.1:8116 \
     --memory-profile local --planner api --model openai:gpt-5.5

   # Fast-WAM worker on port 8117
   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend fast-wam --am-endpoint http://127.0.0.1:8117 \
     --memory-profile local --planner api --model openai:gpt-5.5

   # Cosmos3 RPC worker on port 8118
   rpent --robot libero --suite libero_10 --task 0 \
     --am-backend cosmos3 --am-endpoint http://127.0.0.1:8118 \
     --memory-profile local --planner api --model openai:gpt-5.5

To let RPent start and stop a WAM worker for a single run instead, replace
``--am-endpoint`` with ``--am-checkpoint`` and the backend's environment flags:

.. code-block:: bash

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

   rpent --robot libero --suite libero_10 --task 0 \
     --am-backend cosmos3 \
     --am-checkpoint nvidia/cosmos3-nano-libero10-sdg-export-S2_s43 \
     --am-python /path/to/sglang-env/bin/python \
     --cosmos3-config /path/to/cosmos3.yaml \
     --cosmos3-sglang-endpoint http://127.0.0.1:30000 \
     --memory-profile local --planner api --model openai:gpt-5.5

Cosmos Policy requires ``--am-root`` (fallbacks: ``COSMOS_POLICY_PYTHON`` and
``COSMOS_POLICY_ROOT``). Fast-WAM requires both ``--fast-wam-config`` and
``--fast-wam-dataset-stats``. Cosmos3 requires ``--cosmos3-config`` and
``--cosmos3-sglang-endpoint`` (which starts only the local RPC worker against an
already running SGLang server).

.. _remote-connect-rpent:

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

Run Code as Policy with Remote Services
---------------------------------------

Code as Policy runs Python cells on the RPent host. Set up the
:ref:`Code as Policy sandbox <code-as-policy-sandbox>` on that host and add
``--policy-mode code`` to the client command in :ref:`remote-connect-rpent` or
to the Dashboard launch command above.

In Dashboard mode, Code as Policy still uses a local environment service (only
``--am-endpoint`` and ``--sam3-endpoint`` can be remote); use the CLI for a
remote ``--env-endpoint``.

To skip the action model:

1. On the environment host, run ``libero-download-assets --skip-existing`` and
   start :ref:`remote-libero-environment` with the server environment variable
   ``LIBERO_TYPE=standard`` (matching client ``--libero-type standard``) and
   ``--suite libero_object --task 0 --seed 0 --max-episode-steps 10000``.
2. Keep ``--sam3-endpoint`` to reuse the remote SAM3 service, or
   :ref:`configure SAM3 <libero-sam3>` on the RPent host.
3. On the client, match the suite, task, seed, and max episode steps, pass
   ``--libero-type standard --policy-mode code --no-am``, and omit
   ``--am-endpoint``.

Example client command using remote environment and SAM3 services:

.. code-block:: bash

   rpent --robot libero --libero-type standard \
     --suite libero_object --task 0 --seed 0 \
     --max-episode-steps 10000 \
     --env-endpoint http://ENV_HOST:ENV_PORT \
     --sam3-endpoint http://SAM3_HOST:SAM3_PORT \
     --planner codex --reasoning-effort low \
     --policy-mode code --no-am
