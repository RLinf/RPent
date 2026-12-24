Skim
============

`Code <https://github.com/Code-Hit-ai/RPent-public/tree/feat/skim/rpent/planner/context/skim>`__ · `LIBERO adapter <https://github.com/Code-Hit-ai/RPent-public/blob/feat/skim/robots/libero/context.py>`__ · :ref:`skim-quick-start`

Overview
----------------

Long robot tasks accumulate similar views and repeated action records. Before each model request, Skim selects images, actions, and text from the conversation while preserving recent observations and key execution feedback.

Skim uses RPent’s prompts, tools, and memory store. By default, it keeps all memory reads and places recognized, complete reads after the initial prompts to promote prefix reuse. Lower ``--rho-memory`` to select relevant sections.

.. _skim-quick-start:

Quick start
----------------------

Skim supports LIBERO, RoboCasa, Dual-Franka, and YAM with Codex account authentication. For this example, prepare LIBERO and sign in to Codex. Use the default context strategy and direct tool calls. Leave ``CODEX_API_KEY`` and ``CODEX_BASE_URL`` unset.

Install
~~~~~~~~~~~~~~

.. code-block:: bash

   rpent-install install robot-libero infra-skim --venv .venv-libero-skim
   source .venv-libero-skim/bin/activate

Run
~~~~~~~~~~~~

Run LIBERO-PRO Object task 1 with seed 0.

.. code-block:: bash

   rpent --robot libero --planner codex --libero-type pro \
     --suite libero_object_task --task 1 --seed 0 \
     --rho-image 0.1 --rho-action 0.1 --rho-text 0.1 --rho-memory 1

Supply image, action, and text thresholds together. The range is ``(0, 1]``. Lower values generally retain less history. A threshold of ``0.1`` sets a fraction of the total score. The number of retained items varies by task. Omit all Skim options to run the native baseline.

Inspect results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In ``transcript_*.json``, check ``stats.skim`` for encoder warmup time (``warmup_s``) and per-request selection time (``selection_s``). Use the model’s reported token counts.

See the :doc:`CLI reference <cli>` for all Skim options.

Learned thresholds
------------------

LIBERO and RoboCasa accept a local policy checkpoint. Dual-Franka and YAM use fixed thresholds only. The YAM observation includes the actual image order in ``image_block_order``, even when a camera file is missing.

To try inference with an untrained policy, run the command below and save the JSON beside the resulting checkpoint as ``skim.json``. Replace the threshold flags in the example with ``--skim-config skim.json``.

.. code-block:: bash

   python -m rpent.planner.context.skim.rl.policy --output actor.pt --fixed-memory

.. code-block:: json

   {"rho_image": 0.2, "rho_text": 0.1, "rho_action": 0.1, "rho_memory": 1,
    "policy_checkpoint": "actor.pt", "sample": false, "seed": 0}

The thresholds initialize the first observation. The policy then selects thresholds per request. Identical retries reuse the preceding decision. This example keeps all memory. Policies that require the native VLA episode cost clock are rejected by the live proxy.

For adaptive SAC training, collect with ``"sample": true``. Replace the transcript path and supply a unique episode ID. The export checks the recorded environment outcome, usage and timing. The example performs one update using a token cost scale of 100,000 and exports a new checkpoint. Use multiple complete episodes for training. Policies with additional task-stage inputs are incompatible.

.. code-block:: bash

   python -m rpent.planner.context.skim.rl.trajectory --transcript transcript_demo.json --episode-id demo --output episode.json

.. code-block:: python

   import json
   from pathlib import Path

   from rpent.planner.context.skim.rl.policy import MLPController
   from rpent.planner.context.skim.rl.returns import CostRewardConfig
   from rpent.planner.context.skim.rl.sac import SACTrainer

   trainer = SACTrainer(MLPController(Path("actor.pt")))
   trainer.add(json.loads(Path("episode.json").read_text()), CostRewardConfig(100000))
   trainer.update()
   trainer.export(Path("next.pt"))
