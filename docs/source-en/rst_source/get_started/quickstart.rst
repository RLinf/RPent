Quick Start
===========

Install RPent, run one LIBERO-PRO task, and inspect its result. This example uses the Claude Code planner, Pi0.5 for robot actions, and SAM3 for visual segmentation.

For another platform, follow :doc:`../simulators/robocasa`, :doc:`../simulators/robotwin`, or :doc:`real-world robot deployment <../real_world_robots/index>`.

Requirements
------------

- Linux, an NVIDIA GPU, and a driver compatible with the selected PyTorch CUDA build.
- ``git``, ``bash``, and a C/C++ toolchain.
- `uv <https://docs.astral.sh/uv/getting-started/installation/>`_ to create the environment and install components. ``rpent install`` selects the newest Python minor the components support (3.12 here) and installs it with ``uv``.
- An Anthropic API key with access to the example model, and network access to download assets and weights. Model calls incur API charges.

1. Install RPent
----------------

Clone the repository, install the ``rpent-cli`` launcher once, then create and activate the LIBERO-PRO environment:

.. code-block:: bash

   git clone https://github.com/RLinf/RPent rpent && cd rpent
   uv tool install ./cli
   rpent install --robot libero --venv .venv-libero
   source .venv-libero/bin/activate

``rpent install`` pins Python, RLinf, Pi0.5, SAM3, and LIBERO together. Add ``--use-mirror`` for China mirrors or ``--torch-backend <backend>`` (for example ``cu126`` or ``cu128``) if your driver needs a specific PyTorch CUDA build. See :doc:`installation` for all components and diagnostics.

Run the remaining commands in this terminal from the RPent repository root. In a new terminal, activate ``.venv-libero`` and set the checkpoint paths and API key again.

2. Download Assets and Models
-----------------------------

Download the LIBERO-PRO scene assets. ``--skip-existing`` reuses files already downloaded:

.. code-block:: bash

   liberopro-download-assets --skip-existing

Download Pi0.5 and SAM3, then set their paths:

.. code-block:: bash

   uv pip install "huggingface_hub>=0.34,<1.0" modelscope
   hf download RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT \
     --exclude optimizer.pt \
     --local-dir ./checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT
   modelscope download --model facebook/sam3 sam3.pt \
     --local_dir ./checkpoints/sam3

   export PI05_CHECKPOINT_PATH="$PWD/checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT"
   export SAM3_CHECKPOINT_PATH="$PWD/checkpoints/sam3/sam3.pt"

SAM3 is also available on Hugging Face; see :doc:`../simulators/libero` for access and alternative download instructions.

3. Configure and Check the Planner
----------------------------------

Set your Anthropic API key (replace ``YOUR_API_KEY``) and verify connectivity:

.. code-block:: bash

   export ANTHROPIC_API_KEY="YOUR_API_KEY"
   rpent check-llm --planner claude_code --model claude-opus-4-8

Proceed after the check passes. See :doc:`../guides/configure_planner` for a custom ``ANTHROPIC_BASE_URL`` or other planners.

4. Run Your First Task
----------------------

Run task ``2`` in ``libero_object_swap`` with scene seed ``0``:

.. code-block:: bash

   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --model claude-opus-4-8 \
     --output-dir ./logs/first-libero-pro

The terminal shows environment, VLA, and SAM3 service startup, followed by planner messages and tool calls. Choose a new output directory for later runs to preserve this record.

5. Inspect the Result
---------------------

Open ``logs/first-libero-pro/`` when the run ends to check the saved artifacts:

- ``episode.mp4``: replay the robot's actions.
- ``transcript_*.json``: inspect planner messages, tool calls, and the finish state.
- ``run.log``: inspect runtime messages and errors.

For LIBERO, success is the top-level ``terminated`` value in the final environment state, available in the result of ``view_env_state(step=-1)``. The planner's ``finish`` status alone does not establish environment success.

See :ref:`run-output-files` for default directory names, exported action sequences, and step artifacts, :ref:`dashboard-usage` to watch cameras and actions live, and :doc:`../simulators/libero` for more tasks, exploration, and experiment reproduction.

.. _quickstart-interactive:

For terminal interaction, add ``--tui`` (``-t``) to enter follow-up
instructions. It cannot be combined with ``--dashboard``. See
:ref:`terminal-interaction` for planner-specific controls.

If a Step Fails
---------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Symptom
     - Action
   * - Model connection fails
     - Check the key, model access, and endpoint; rerun ``rpent check-llm``.
   * - Asset download fails
     - Rerun the download. If Hugging Face is slow, set ``HF_ENDPOINT=https://hf-mirror.com`` for that command.
   * - Environment or model fails to start
     - Check both checkpoint paths, then inspect ``env_server.log``, ``vla_server.log``, or ``sam3_server.log``. For out-of-memory errors, check other GPU processes.
   * - Task runs but does not succeed
     - Review the video and final state to distinguish action failures from service errors. One task does not establish benchmark performance.
