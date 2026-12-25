.. _rollout-guide:

Online Rollout Environments
===========================

Use RPent's **online rollout adapters** to drive RPent simulators from an online
reinforcement learning (RL) trainer. Unlike ``rpent --robot`` (which runs a single task with an embedded CLI planner),
online rollout exposes each supported simulator as an in-process episode toolkit
with scene reuse, tool execution, and native task verdicts—ready to drive
locally with RPent's OpenAI-compatible planner or inside an external environment
worker such as `RLinf <https://github.com/RLinf/RLinf>`_ ``EnvServer``. For
planner setup and context compaction, see :ref:`rollout-planner`; to onboard a
new simulator, see :ref:`add-robot-rollout`.

Verify LIBERO-PRO Locally
-------------------------

Verify one local LIBERO-PRO episode before wiring up a trainer. You need a
Linux host with an NVIDIA GPU, ``uv``, and an RPent checkout (see
:doc:`../get_started/installation`); no VLA checkpoint or SAM3 server is
required.

1. Install LIBERO and download assets (Python 3.10–3.12 is selected
   automatically):

   .. code-block:: bash

      ./rpent-install.sh install robot-libero --venv .venv-libero
      source .venv-libero/bin/activate
      liberopro-download-assets --skip-existing

2. Open one episode in Python and read a wrist camera frame (expect
   ``2 1 False``: two initial frames, one wrist frame, episode still running):

   .. code-block:: bash

      LIBERO_TYPE=pro .venv-libero/bin/python - <<'PY'
      from rpent.components.env.scene import SceneCache
      from rpent.robots.base import get_robot_spec

      spec = get_robot_spec("libero")
      task = {"suite": "libero_goal", "task": 0, "seed": 1}
      cache = SceneCache()
      try:
          with spec.open_episode(task, cache=cache) as kit:
              opening = kit.initial_observation()
              view = kit.execute_tool("view_env", {"camera": "wrist"})
              print(len(opening.images), len(view.images), kit.completion_result() is not None)
      finally:
          cache.close()
      PY

.. dropdown:: Scene reuse, GPU selection, and optional parameters

   - **Scene reuse and fault isolation**: keep one shared scene cache per
     simulator process so consecutive episodes reset instead of rebuilding the
     simulator. On an uncertain action, the broken scene is discarded
     automatically; if the cache becomes unhealthy, restart the simulator
     worker process.
   - **GPU selection and render quality**: select GPUs via
     ``CUDA_VISIBLE_DEVICES`` before startup (single numeric index for RoboLab
     on multi-GPU hosts). LIBERO, MetaWorld, RoboTwin, and RoboLab default to
     ``fast`` rendering; set ``RPENT_RENDER_QUALITY=high`` or pass
     ``render_quality="high"`` for higher-resolution rendering.
   - **Optional episode arguments**: pass ``sam3_endpoint`` to enable the
     ``segment`` tool, ``image_size`` or ``native_image_size=True`` to control
     image resolution, and ``max_episode_steps`` to cap environment steps.

Choose a Simulator and Task
---------------------------

Six built-in simulators support online rollouts. Follow the linked simulator page for
assets and environment setup, select the simulator by robot name, and pass a
matching ``task`` dict when opening each episode.

.. list-table::
   :header-rows: 1
   :widths: 20 16 64

   * - Simulator
     - ``robot``
     - Example ``task``
   * - :doc:`../simulators/libero`
     - ``libero``
     - ``{"suite": "libero_goal", "task": 0, "seed": 1}``
   * - :doc:`../simulators/robocasa`
     - ``robocasa``
     - ``{"task_name": "OpenDrawer", "seed": 1}``
   * - :doc:`../simulators/robotwin`
     - ``robotwin``
     - ``{"task_name": "beat_block_hammer", "task_config": "demo_randomized", "seed": 100000}``
   * - :doc:`../simulators/robodojo`
     - ``robodojo``
     - ``{"task_name": "put_bottles_into_dustbin", "layout": 0, "seed": 0}``
   * - :doc:`../simulators/robolab`
     - ``robolab``
     - ``{"task_name": "BananaInBowlTask", "seed": 0}``
   * - :doc:`../simulators/metaworld`
     - ``metaworld``
     - ``{"task_name": "reach-v3", "seed": 0}``

Several simulators need extra environment variables or task fields (asset
paths, ``MUJOCO_GL=egl``, or ``OMNI_KIT_ACCEPT_EULA=Y``); check the notes below
before launching.

.. dropdown:: Per-simulator setup notes

   - **LIBERO**: set ``LIBERO_TYPE`` (``standard``, ``pro``, or ``plus``) at
     startup and restart to switch; ``plus`` uses the separate
     ``robot-libero_plus`` environment. ``task`` and ``seed`` are zero-based.
   - **RoboCasa365**: export ``ROBOCASA_ASSETS_PATH`` (and ``MUJOCO_GL=egl`` on
     headless Linux). Each ``seed`` builds a distinct kitchen layout rather
     than reusing the previous scene.
   - **RoboTwin**: export ``ROBOTWIN_ASSETS_PATH`` on the host. ``task_config``
     defaults to ``demo_randomized`` (also accepts ``demo_clean``).
   - **RoboDojo (Isaac Sim)**: accept the Omniverse EULA and export
     ``OMNI_KIT_ACCEPT_EULA=Y`` (not ``YES``). In ``task``, ``layout`` and
     ``seed`` default to ``0``, ``env_cfg_type`` defaults to ``arx_x5`` (also
     ``aloha``), and ``random`` defaults to ``false`` (when ``true``,
     ``seed >= 10000`` skips the 20 eval layouts). First open can exceed 120 s.
   - **RoboLab (Isaac Sim)**: runs Isaac Lab in-process (no ``--sim-python``).
     Activate RLinf's RoboLab simulator env (not ``.venv-robolab-policy``), run
     ``python -m pip install -e . scipy``, export
     ``OMNI_KIT_ACCEPT_EULA=Y`` and a single numeric ``CUDA_VISIBLE_DEVICES``
     index on multi-GPU hosts. ``shoulder_camera`` accepts
     ``over_shoulder_left_camera`` (default), ``over_shoulder_right_camera``,
     or ``random``; default resolution is 640 × 360.
   - **MetaWorld**: export ``MUJOCO_GL=egl`` (or ``osmesa`` for CPU) on
     headless Linux. ``mt1_seed`` (default ``0``) selects a 50-state set and
     ``seed`` (``0``–``49``) picks one state; omit ``seed`` to use
     ``task_index`` (``seed`` wins if both are set).

Connect a Training Framework
----------------------------

Activate your trainer's Python environment (Python 3.10–3.12) and install the
lightweight core package:

.. code-block:: bash

   python -m pip install -e .

Install ``openai`` alongside core ``rpent`` and drive episodes with RPent's
streaming OpenAI-compatible planner (see :ref:`rollout-planner`) pointed at vLLM,
SGLang, or an RL trainer's ``SessionServer``. It streams Chat Completions,
validates tool-call batches before mutating simulator state, compacts long
trajectories to keep prompt prefixes cache-friendly, and separates
scene-corrupting simulator failures from transient external service errors.

Only the simulator's native verifier determines task success; a reply without
tool calls ends the episode without succeeding. See :ref:`rollout-planner` for
runnable Python examples and compaction hooks, or :ref:`add-robot-rollout` to
add a simulator.
