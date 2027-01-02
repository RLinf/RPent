RoboLab
=======

Run an Isaac Lab RoboLab benchmark task through RPent's observation and action
tools using RLinf's RoboLab environment. The integration serves one DROID
joint-position environment per run.
RoboLab's own evaluator supplies the success result.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models

      Pi0.5 DROID joint-position policy, native actions without a model, or no action model in Lento mode (Python primitives with Molmo grounding).

   .. grid-item-card:: Planners

      ``api``, ``claude_code``, ``codex``, ``gemini_cli``, ``opencode``, and ``stateless`` for Lento.

   .. grid-item-card:: Tasks

      RoboLab benchmark task classes, including ``BananaInBowlTask``.

   .. grid-item-card:: Hardware

      Linux, NVIDIA GPU, Python 3.11, Isaac Sim 5.0 / Isaac Lab 2.2.0.

Tasks
~~~~~

.. list-table::
   :header-rows: 1

   * - Selection
     - Scope
   * - ``--task BananaInBowlTask``
     - One installed RoboLab benchmark task, one simulation environment.
   * - ``--seed 0``
     - Seed passed to the native environment configuration.

Use a task class supplied by the installed RoboLab version. RPent does not
bundle RoboLab task definitions or scene assets.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Item
     - Description
   * - Observation
     - External and wrist RGB images, eight DROID joint/gripper state values, and the task instruction. The policy receives 224-pixel images; saved planner images use the native camera resolution.
   * - Action
     - ``pi05_act`` executes 1–15 actions from one Pi0.5 prediction. ``execute_action`` sends one native eight-value DROID joint-position action.
   * - Reward / success
     - RoboLab's native per-environment result sets ``state.success`` in ``view_env_state``. The planner's ``finish`` status is separate.
   * - Task prompt
     - The selected environment's instruction, also supplied to Pi0.5.

Installation and Resources
--------------------------

Use two Python 3.11 environments on Linux. RPent and Pi0.5 run in the policy environment. Isaac Sim 5.0 and Isaac Lab 2.2.0 run in the simulator environment because they require a different PyTorch version.

The simulator environment needs RLinf ``main`` with Ray. RPent starts a local Ray instance with the simulator and stops it on exit.

Install RPent and the policy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

From the RPent repository root, run:

.. code-block:: bash

   ./rpent-install.sh install robot-robolab --venv .venv-robolab-policy
   source .venv-robolab-policy/bin/activate

Reuse an existing simulator
~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you already run RoboLab tasks in an RLinf simulator environment, set the path below to its Python interpreter. The run command uses it via ``--sim-python``. Continue with the checkpoint section.

.. code-block:: bash

   export SIM_PYTHON=/path/to/robolab-env/bin/python

Install a new simulator
~~~~~~~~~~~~~~~~~~~~~~~

For a fresh installation, prepare a compatible NVIDIA driver, Git LFS, ffmpeg, and the EGL, GLU, OpenGL and Vulkan runtime libraries. Follow the `RLinf RoboLab guide <https://rlinf.readthedocs.io/en/latest/rst_source/evaluations/guides/robolab.html>`_ for system prerequisites. From the RPent root, run:

.. code-block:: bash

   git lfs install
   git clone https://github.com/RLinf/RLinf.git "$HOME/RLinf"
   cd "$HOME/RLinf"
   bash requirements/install.sh embodied --env robolab --install-rlinf
   git -C .venv/robolab lfs pull
   export SIM_PYTHON="$PWD/.venv/bin/python"
   cd -

This example places RLinf in your home directory. The installer creates ``.venv`` inside that checkout. Keep the checkout available. If you set ``ROBOLAB_PATH``, pull the LFS assets in that directory. If the system dependencies are already installed, you can add ``--no-root`` to the installer command. Check that the simulator can import the adapter:

.. code-block:: bash

   "$SIM_PYTHON" -c 'from rlinf.envs.sim.robolab.robolab_env import RoboLabEnv'

Checkpoint
~~~~~~~~~~

Download the public
`RLinf-Pi05-RoboLab-droid-jointpos checkpoint <https://huggingface.co/RLinf/RLinf-Pi05-RoboLab-droid-jointpos>`_
from Hugging Face in the activated policy environment:

.. code-block:: bash

   export PI05_CHECKPOINT_PATH="$HOME/.cache/rpent/checkpoints/RLinf-Pi05-RoboLab-droid-jointpos"
   hf download RLinf/RLinf-Pi05-RoboLab-droid-jointpos \
     --local-dir "$PI05_CHECKPOINT_PATH"

The directory contains ``model.safetensors``, ``config.json``, and
``assets/droid/norm_stats.json``. Keep the directory structure intact.
The policy uses RLinf's ``pi05_droid_polaris`` configuration: two images,
10 denoising steps, a 15-action prediction horizon, and eight environment
action values. This loader accepts the PyTorch checkpoint; a JAX checkpoint
cannot be used directly. Set ``PI05_CHECKPOINT_PATH`` in each new shell, or
pass the directory with ``--am-checkpoint``.

Run a Task
----------

Configure a planner using :doc:`../guides/configure_planner`. The example
uses Codex with the current user's login and configured model; this login
method does not require an API key. From the RPent root, run the following in the shell where you set
``SIM_PYTHON`` and ``PI05_CHECKPOINT_PATH``.

.. code-block:: bash

   source .venv-robolab-policy/bin/activate
   rpent-check-llm --planner codex
   rpent --robot robolab --task BananaInBowlTask --seed 0 \
     --sim-python "$SIM_PYTHON" \
     --cuda-device 0 --planner codex \
     --output-dir ./logs/first-robolab

Action-model deployment uses the shared ``--am-checkpoint``, ``--am-python``,
``--am-root``, and ``--am-cuda-device`` options. To reuse a running model
worker, pass ``--am-endpoint`` instead of local deployment options.

The example shares GPU 0 between the simulator and the model. To run the model on GPU 0 and the simulator on GPU 1, use ``--cuda-device 0 --env-cuda-device 1``. To connect to a running simulator, use ``--env-endpoint`` with its task and seed.

For an environment-only run without a checkpoint, add
``--policy-backend none``. It exposes ``execute_action`` and
``view_env_state``; ``pi05_act`` is unavailable.

For a Dashboard session, replace ``--task BananaInBowlTask --seed 0`` with
``--dashboard``. Claim a task with ``/rpent-task BananaInBowlTask 0``. The
Dashboard shares Pi0.5 across tasks and creates a fresh environment for each
task. With ``--policy-backend none``, it starts only the environment and
exposes native actions without a VLA component or ``pi05_act``.

View Results
------------

``logs/first-robolab/states.json`` contains the RPent step records. The
``main.png`` and ``wrist.png`` artifact directories hold the observed images.
``result.json`` records native task success separately from the planner result;
its ``success`` is ``null`` when RoboLab has no terminal result.
``env_server.log`` and, when a local model is launched, ``vla_server.log``
contain the component logs. Native RoboLab output is under
``logs/first-robolab/native/``.

Read the last ``view_env_state`` result: ``state.success`` is ``true`` only
when RoboLab reports success. It remains ``null`` before a native terminal
result; a step-limit episode is not a success.

Run with Lento
--------------

With ``--code-api lento``, the ``stateless`` planner runs Python cells without Pi0.5 or task memory, so skip the checkpoint download.

Lento runs the cells in a sandbox; install ``nono`` first (:ref:`pyrua-sandbox`). Start the inference services as described in `RUAInfer Quick Start <https://rlinf.github.io/RUAInfer/en/rst_source/get_started/quickstart.html>`_.

Molmo's dependencies conflict with OpenPI in the policy environment. Deploy Molmo and FastPerception each in its own environment, as RUAInfer does. This example assumes RUAInfer on port 18080 provides the Lento planner, observer, Molmo grounder and FastPerception segmenter.

.. code-block:: bash

   source .venv-robolab-policy/bin/activate
   rpent --robot robolab --task BananaInBowlTask --seed 0 \
     --sim-python "$SIM_PYTHON" --env-cuda-device 0 \
     --planner stateless --stateless-backend api --policy-mode code \
     --code-api lento --no-am --max-episode-steps 6000 --max-cells 60 \
     --ruainfer-url http://127.0.0.1:18080 --map --async-observer \
     --output-dir ./logs/robolab-lento

Adjust the Lento run with these options:

- **Semantic map**: pass ``--no-map`` instead of ``--map`` to disable the semantic map and skip FastPerception.
- **Observer**: pass ``--no-async-observer`` instead of ``--async-observer`` to keep RUAInfer without the async observer.
- **Direct endpoints (without RUAInfer)**: replace ``--ruainfer-url`` and ``--async-observer`` with ``--planner-url``, ``--planner-model``, ``--grounder-url``, and (with ``--map``) ``--segmenter-url``.
- **Budgets**: ``--max-episode-steps`` defaults to ``6000`` in Lento mode; ``--max-cells`` caps Python cells per episode (default ``120``, set to ``60`` above).
- **Reused environment**: pass ``--env-endpoint <url>`` only to a RoboLab server started with ``--lento-extensions`` and the same task, seed, and step limit.

If your planner uses vLLM, save these sampling settings as ``robolab-sampling.json`` and add ``--model-settings @robolab-sampling.json`` to the Lento command above. The ``--seed`` flag sets the RoboLab environment seed. To set the model’s sampling seed, add ``seed`` at the top level of the JSON object.

.. code-block:: json

   {
     "temperature": 0.7,
     "top_p": 0.8,
     "presence_penalty": 1.5,
     "extra_body": {
       "top_k": 20,
       "min_p": 0.0,
       "repetition_penalty": 1.0,
       "chat_template_kwargs": {
         "enable_thinking": false
       }
     }
   }

The external shoulder (``agentview``) and wrist (``wrist``) cameras supply 512 × 288 RGB-D frames. Lento provides these primitives:

- ``ground`` measures a point on a visible surface.
- ``move_pose`` moves the grasp point to a surface that Molmo locates from a text query, plus an optional world offset. Add an absolute quaternion to set the orientation, or pass only the quaternion to rotate in place.
- ``move_delta`` moves the grasp point in world coordinates.
- ``set_gripper`` opens or closes the fingers and reports the measured finger angle in radians.
- ``finish`` ends the run. RPent accepts ``finish(status="success")`` only after RoboLab confirms success.

In ``logs/robolab-lento/result.json``, check ``environment_result_available`` first. If the run was interrupted or an action's outcome is uncertain, ``success`` is ``null``. When the result is available, ``native_task_success`` keeps RoboLab's verdict and is ``null`` while RoboLab has not decided. Only a native ``true`` counts as success. ``stop_info`` gives the reason the run ended.

Task Memory
-----------

No published RoboLab task-memory corpus is currently provided. RPent creates
a local directory for RoboLab memory, which is initially empty on a fresh
installation. It does not download a memory corpus by default. To reuse your own task
notes, pass ``--memory-profile local --memory-dir /path/to/memory``.
Alternatively, ``--memory-repo owner/repo@revision`` downloads the ``robolab/``
subtree of an explicit Hugging Face dataset into RPent's memory cache. Do not
combine it with ``--memory-profile local`` or ``--memory-dir``.
RoboLab does not support RPent exploration mode.

Diagnostics
-----------

If the environment does not start, inspect ``env_server.log`` and verify that
``--sim-python`` points to the RLinf-installed simulator environment with
an importable ``rlinf.envs.sim.robolab.robolab_env``, an editable RoboLab
installation, and a populated ``assets/`` directory. If the policy does not
start, inspect ``vla_server.log`` and the checkpoint path.

For Vulkan initialization errors or a missing ``libGLU.so.1``, check the NVIDIA driver and graphics libraries. Under a scheduler or in a container, omit the example's ``--cuda-device 0`` to inherit the assigned GPUs. If the device ordinal is invalid or rendering uses another GPU, compare the device in the Isaac log with those visible inside the container.

If a wheel download times out, rerun the RLinf installer with the same
``--venv`` path and cache. For dependency conflicts, inspect ``uv pip check`` in
each environment separately. A clean process exit alone does not establish
native task success.

If Lento startup reports a native step limit that differs from ``--max-episode-steps``, the simulator's RLinf revision does not match this RPent version. Reinstall the simulator from RLinf ``main`` as in *Install a new simulator* above. If the mismatch remains, report both revisions in an issue.
