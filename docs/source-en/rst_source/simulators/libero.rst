LIBERO
============

.. figure:: https://raw.githubusercontent.com/Lifelong-Robot-Learning/LIBERO/master/images/fig1.png
   :alt: LIBERO environment overview
   :width: 90%
   :align: center

   LIBERO benchmark overview. Source: `LIBERO project <https://libero-project.github.io/>`_.

Run tabletop manipulation tasks with RPent in `LIBERO <https://libero-project.github.io/>`_, then reproduce LIBERO-PRO experiments. The simulator uses MuJoCo/robosuite. RPent supports the ``standard``, ``pro``, and ``plus`` variants and uses Pi0.5 as the default VLA.

.. _libero-overview:

Overview
------------

Check the model, task, and runtime requirements before following the installation and run steps.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models

      Pi0.5; Cosmos Policy, Cosmos3 and Fast-WAM for standard/Pro evaluation.

   .. grid-item-card:: Planners

      ``api``, ``claude_code``, ``codex``, ``gemini_cli``, ``opencode``; also see :doc:`../guides/flash`.

   .. grid-item-card:: Tasks

      Object, Goal, Spatial, LIBERO-10

   .. grid-item-card:: Hardware

      Linux, NVIDIA GPU; Python 3.12; CUDA and EGL.

.. _core-libero-pro-suites:

.. _libero-pro-core-suites:

Tasks
~~~~~~~~~~~~

This table covers RPent's four core LIBERO-PRO task families and all of
their perturbation suites.

.. list-table::
   :header-rows: 1
   :widths: 15 20 65

   * - Family
     - Base suite
     - Perturbation suites
   * - Object
     - ``libero_object``
     - ``libero_object_task``, ``libero_object_swap``,
       ``libero_object_lan``, ``libero_object_object``
   * - Goal
     - ``libero_goal``
     - ``libero_goal_task``, ``libero_goal_swap``,
       ``libero_goal_lan``, ``libero_goal_object``
   * - Spatial
     - ``libero_spatial``
     - ``libero_spatial_task``, ``libero_spatial_swap``,
       ``libero_spatial_lan``, ``libero_spatial_object``
   * - LIBERO-10
     - ``libero_10``
     - ``libero_10_task``, ``libero_10_swap``, ``libero_10_lan``,
       ``libero_10_object``

.. _libero-observation-action:

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

The table distinguishes planner tools, model inputs, and the environment’s success criterion.

.. list-table::
   :header-rows: 1

   * - Item
     - Description
   * - Observation
     - RGB/depth camera views and end-effector/gripper state. Pi0.5 uses the scene and wrist images with robot state.
   * - Action
     - The planner calls Pi0.5 tools or motion primitives such as ``move_to`` and ``set_gripper``; these execute environment actions.
   * - Reward / success
     - Evaluate success using the final state’s top-level ``terminated`` value. A step limit or planner ``finish`` is not a success label.
   * - Task prompt
     - The task language comes from the selected suite/task and the current environment.

.. _installation-and-variants:

Installation and Resources
--------------------------

For a first LIBERO-PRO run, complete the installation, asset downloads, and model setup in :doc:`../get_started/quickstart`. Continue here to select tasks and reproduce experiments.

``robot-libero`` installs the standard LIBERO and LIBERO-PRO packages together.
For LIBERO-plus (which requires ``robosuite<1.5``), install ``robot-libero_plus``
in its own virtual environment. Choose the variant at runtime with
``--libero-type`` and download the matching assets:

.. list-table::
   :header-rows: 1

   * - ``--libero-type``
     - Install
     - Assets
   * - ``standard``
     - ``./rpent-install.sh install robot-libero --venv .venv-libero``
     - ``libero-download-assets --skip-existing``
   * - ``pro``
     - ``./rpent-install.sh install robot-libero --venv .venv-libero``
     - ``liberopro-download-assets --skip-existing``
   * - ``plus``
     - ``./rpent-install.sh install robot-libero_plus --venv .venv-libero-plus``
     - ``liberoplus-download-assets --skip-existing``

Each environment includes Pi0.5 (``rpent-openpi``), SAM3, and the RLinf runtime
(``infra-rlinf``). Download model weights separately as described below.

VLA Configuration
-----------------

Download the recommended SFT checkpoint
`RLinf-Pi05-LIBERO-130-fullshot-SFT
<https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT>`_,
then point at it via ``PI05_CHECKPOINT_PATH``:

.. code-block:: bash

   hf download RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT \
     --exclude optimizer.pt \
     --local-dir /path/to/rlinf-pi05-libero-130-fullshot-sft

   export PI05_CHECKPOINT_PATH=/path/to/rlinf-pi05-libero-130-fullshot-sft

.. _libero-sam3:

SAM3 Configuration
------------------

The standard ``rpent --robot libero`` workflow enables SAM 3.0 by default.
The :ref:`R1 example <libero-r1>` runs without segmentation.
For the standard workflow, download ``sam3.pt``
from `Hugging Face: facebook/sam3 <https://huggingface.co/facebook/sam3>`_
or `ModelScope: facebook/sam3 <https://modelscope.cn/models/facebook/sam3>`_,
then point at it via ``SAM3_CHECKPOINT_PATH``:

.. code-block:: bash

   # Hugging Face (request access on the model page first)
   uv pip install "huggingface_hub>=0.34,<1.0"
   hf auth login
   hf download facebook/sam3 sam3.pt --local-dir /path/to/sam3

   # ModelScope (use this instead of the Hugging Face commands above)
   uv pip install modelscope
   modelscope download --model facebook/sam3 sam3.pt --local_dir /path/to/sam3

   export SAM3_CHECKPOINT_PATH=/path/to/sam3/sam3.pt

Task Selection
--------------

A LIBERO run uses the following task settings:

.. list-table::
   :header-rows: 1

   * - Option
     - Meaning
   * - ``--suite``
     - Select a suite from :ref:`Core LIBERO-PRO suites <libero-pro-core-suites>`.
   * - ``--task``
     - Zero-based task index within the suite. Out-of-range indices and tasks with no stored initial states are rejected; invalid selections never substitute another task.
   * - ``--seed``
     - Environment seed; defaults to ``0``.
   * - ``--libero-type``
     - Installed LIBERO variant: ``standard`` | ``pro`` | ``plus``.

.. _minimal-command:

Run a Task
----------

Complete the model setup above and configure a planner with :doc:`../guides/configure_planner`. This command runs task 2 of ``libero_object_swap`` at seed 0.

.. code-block:: bash

   export PI05_CHECKPOINT_PATH=/path/to/rlinf-pi05-libero-130-fullshot-sft

   rpent --robot libero \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --model claude-opus-4-8

To switch planners, see :doc:`../guides/configure_planner`.

WAM Evaluation
~~~~~~~~~~~~~~

Prepare a worker with :doc:`../development/add_action_model` and keep the simulator
and SAM3 setup above. Pi0.5 weights are not needed for WAM. With Cosmos on port 8116:

.. code-block:: bash

   rpent --robot libero --suite libero_spatial --task 0 --seed 0 \
     --libero-type standard --am-backend cosmos-policy \
     --am-endpoint http://127.0.0.1:8116 --memory-profile local \
     --planner api --model <planner-model>

Fast-WAM uses ``--am-backend fast-wam`` and its worker endpoint. For LIBERO-Pro,
select a Pro suite and ``--libero-type pro`` in the ``robot-libero`` environment. WAM excludes
LIBERO-Plus, Flash and exploration. WAM uses a required local memory manager
and file tools, with a backend-specific directory that may be empty.
Use ``--memory-dir`` to select a compatible local corpus; HF memory is unsupported.
``wam_act(prompt=None, max_chunks=1)`` replaces the Pi0.5 tools and executes one
to four chunks with fresh observations. The worker's ``chunk_size`` metadata
declares the number of actions per chunk. A prompt override applies to
that call only. Chunk budgets do not specify where to stop inside a chunk.

View Results
------------

LIBERO's success rate excludes provider outages, runtime failures, and manual
cancellations. Open ``result.json`` and count only runs with ``valid=true``.
If 8 of 10 runs are valid and 6 of those have ``environment_success=true``,
the success rate is 6/8 = 75%.

LIBERO judges success from the final environment state. ``finish_accepted``
records whether RPent accepted the planner's request to end the run.
``operator_verdict`` records the operator's judgment.

.. list-table::
   :header-rows: 1

   * - ``termination_category``
     - Common ``termination_reason`` values
     - Can the run count?
   * - ``finish``
     - ``finish``, ``operator_finished``
     - Eligible
   * - ``completed``
     - ``completed``, ``model_output``
     - Eligible
   * - ``budget``
     - ``request_limit``, ``tool_limit``, ``response_truncated``
     - Eligible
   * - ``timeout``
     - ``timeout``
     - Eligible
   * - ``cancelled``
     - ``cancelled``, ``interrupted``, ``operator``, ``task_replaced``
     - No
   * - ``error``
     - ``error``, ``planner_error``
     - No
   * - ``unknown``
     - ``stopped``
     - No

An eligible run counts only if LIBERO reports success or failure. If the planner
supplies stop details, they must also confirm each action's outcome, delivery
of the tool results, and session cleanup. During a run, use
``view_env_state(step=-1)`` to check ``terminated`` in the latest observation.

Open ``episode.mp4``, ``transcript_*.json``, or ``run.log`` in the output
directory to review a run. For step observations, see :ref:`run-output-files`.
Follow a run live in the terminal or :doc:`../guides/dashboard`.

.. _libero-r1:

Run an R1 Episode From Python
-----------------------------

Use the ``robot-libero`` environment and assets above. Save this example as
``grasp.py`` and run ``python grasp.py``. It reads both cameras, sets the
gripper to half-open and prints LIBERO's success flag. This example needs no
planner, action model or SAM3 checkpoint.

.. code-block:: python

   from robots.libero.r1 import open_episode

   if __name__ == "__main__":
       task = {"suite": "libero_spatial", "task": 0, "seed": 0}
       with open_episode(task, max_episode_steps=100) as episode:
           first = episode.initial_observation()
           print(first.data["task"], first.data["state"])
           result = episode.execute_tool(
               "execute_actions",
               {"actions": [{"action": "set_gripper", "opening": 0.5}]},
           )
           print(result.data, episode.solved())

The opening observation includes PNGs in ``first.images``. Use ``view_env`` to
refresh the view and ``back_project`` to find the 3D coordinates of a pixel in the displayed image.
For ``segment``, set ``sam3_client`` to a connected SAM3 client when opening the episode.

R1 takes absolute grasp positions in centimetres relative to the robot base
and roll, pitch and yaw in radians. Each ``execute_actions`` call accepts up to
four actions by default. Check ``executed_count`` and ``stop_reason`` before
continuing. If ``result.execution_uncertain`` is true, end the episode. Only
``episode.solved()`` reports task success. Leaving the block releases the worker.

.. _libero-r1-serve:

Serve a LIBERO Episode
~~~~~~~~~~~~~~~~~~~~~~

To use the same tools from a separate client, run this command in the
``robot-libero`` environment:

.. code-block:: bash

   rpent-r1 serve --robot libero --port 8100

The server listens on ``127.0.0.1``. It accepts one session at a time and
closes it after 600 idle seconds by default. Set ``--session-timeout`` to
change this limit. To enable ``segment``, pass the address of a running
SAM3 service with ``--sam3-endpoint``. Only expose the server on a trusted
network. It does not authenticate clients.

In another terminal, run the following script to open a session, print the
initial state and release the simulator. The client needs only ``rpent[r1]``.
If a connection fails during an action, discard that episode. Repeating the
action could move the robot twice.

.. code-block:: python

   import asyncio

   import httpx

   from rpent.r1.client import EpisodeClient


   async def main():
       task = {"suite": "libero_spatial", "task": 0, "seed": 0}
       async with httpx.AsyncClient(timeout=120) as http:
           client = EpisodeClient(http)
           async with client.session("http://127.0.0.1:8100", task) as (info, images):
               print(info["initial_observation"], len(images))


   asyncio.run(main())

.. _libero-exploration:

.. _exploration-and-memory:

Task Memory and Exploration Mode
--------------------------------

The HF memory and exploration workflows in this section apply to VLA.
WAM uses local memory as described above.

Evaluation is single-attempt and reads memory without updating it. The default
``hf`` profile uses ``--memory-version auto`` to select memory by model. See
:doc:`../guides/memory` for explicit versions, offline preparation, and release provenance.

Use ``--explore`` to build local memory or ``--memory-profile local`` to read a prepared corpus. See :doc:`../guides/memory` for the complete LIBERO workflow and commands. LIBERO’s native success result determines whether successful task records are published.

.. raw:: html

   <span id="reproducing-results"></span>

Experiment Reproduction
-----------------------

See :doc:`../leaderboard/index` for the unified RPent model comparison on LIBERO-PRO
Task/Swap and the corresponding model configurations.

The :doc:`GPT-6 Astra suite results <../leaderboard/index>`
cover all eight complete suites and 800 verified episodes: 741 successes,
59 failures, and 92.63% Overall, with Codex / GPT-6 Astra / low / reasoning.

The Long results use the `reproduce/libero
<https://github.com/RLinf/RPent/tree/reproduce/libero>`_ branch with
``gpt-5.5`` and ``xhigh`` reasoning effort:

- ``libero_10_task``: 70% (70/100)
- ``libero_10_swap``: 55% (55/100)

Together with the six unchanged Spatial/Object/Goal scores (81%, 69%, 94%,
91%, 75%, and 66%), these Long results give **75.13% Overall** across the eight
suites. The :doc:`Leaderboard <../leaderboard/performance>` uses this updated
aggregate, combining the six paper results with the two Long reproduction results.

Use the reproduction branch above and complete this page’s resource setup. The example selects task 0, seed 0; reproducing the reported score requires the full task and seed coverage. Start services at the example ports using :doc:`../guides/advanced_deployment` first.

Reproduction command:

.. code-block:: bash

   rpent --robot libero \
     --suite libero_10_task --task 0 --seed 0 \
     --planner codex \
     --model gpt-5.5 --reasoning-effort xhigh \
     --max-turns 100 \
     --planner-timeout-s 5000 \
     --max-episode-steps 10000 \
     --libero-type pro \
     --am-endpoint http://127.0.0.1:8220 \
     --sam3-endpoint http://127.0.0.1:8114

What Runs Where
---------------

LIBERO separates simulation and model inference into services. The toolkit
uses their clients to execute the planner's requests.

- **env_server** (``components/sim/libero/env_server.py``) — owns the LIBERO
  MuJoCo env and EGL rendering. Exposes ``reset``, ``step``,
  ``chunk_step``, ``render_camera``, ``get_camera_meta``, … over an RPC
  transport (HTTP by default; socket via ``--transport socket``).
- **vla_server** (``components/models/openpi/server.py``) — owns the Pi0.5
  weights. Exposes ``predict`` over the same RPC transport (HTTP or
  socket).
- **sam3_server** (``components/models/sam3/server.py``) — loads SAM 3.0 and
  segments a target region from a text description or one pixel on the target
  object. If the model produces multiple candidates, it selects the one with
  the highest model score and returns its mask as a compressed PNG through the
  same RPC transports (HTTP or socket).
- **toolkit** (``robots/libero/toolkit.py``) — defines the tools the
  LLM can call: ``pi0_pick`` (fed to Pi0.5), ``move_to``,
  ``rotate_wrist``, ``back_project``, ``view_env_state``,
  ``finish``, …

Tools the Planner Can Call
--------------------------

LIBERO tools fall into two groups: physical action tools and read-only tools.

**Physical action tools:**

- ``pi0_pick(prompt, ...)`` — use Pi0.5 to execute a closed-loop grasp.
- ``pi0_doubled(prompt, ...)`` — use Pi0.5 for a non-pick contact action.
- ``move_to(xyz, ...)`` — move the end effector to a world-frame position.
- ``move_pose(xyz, target_pitch=..., target_yaw=..., ...)`` — move position
  and orientation together.
- ``rotate_wrist(target_yaw=... / delta_yaw=..., ...)`` — rotate wrist yaw
  to an absolute target or by a relative amount.
- ``rotate_pitch(target_pitch=... / delta_pitch=..., ...)`` — tilt the
  gripper to an absolute pitch or by a relative amount.
- ``set_gripper(gripper=..., steps=...)`` — hold the pose and drive the
  gripper for a fixed number of steps.
- ``release(...)`` — open the gripper.

Physical action tools advance the environment and record new state and images.

**Read-only tools:**

- ``back_project(row, col, ...)`` — back-project an image pixel to world
  coordinates.
- ``segment(prompt=... / point=..., ...)`` — use SAM3 to segment an existing
  image with a text or point prompt.
- ``view_env_state(step=-1)`` — read a recorded state and its embedded
  observation images. Step ``0`` is initial; ``-1`` is latest.
- ``view_camera_meta(camera=..., step=-1)`` — read camera metadata for a
  recorded step. Step ``-1`` is latest.
- ``finish(status, summary)`` — end the current run.

These tools do not advance the environment.

Dashboard
---------

See :doc:`../guides/dashboard` to monitor runs, submit tasks, and stop a session.

Bringing Your Own VLA
---------------------

If you have a LIBERO-compatible VLA that is not Pi0.5, swap the model
client without touching the robot by:

1. Writing a new ``vla_server.py`` that exposes the same ``predict``
   RPC contract (over HTTP or socket).
2. Pointing at it with ``--am-endpoint [protocol://]host:port``.
3. Optionally updating ``robots/libero/toolkit.py`` if the tool
   surface (e.g. ``pi0_pick`` → ``mymodel_pick``) needs to change.

See :doc:`../development/add_primitive` for the full walkthrough.
