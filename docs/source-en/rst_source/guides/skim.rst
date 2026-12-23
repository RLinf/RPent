Skim
============

`Code <https://github.com/Code-Hit-ai/RPent-public/tree/feat/skim-core/rpent/planner/context/skim>`__ · LIBERO adapter (planned) · :ref:`skim-quick-start`

.. note::

   This version provides threshold configuration, feature extraction and scoring functions. The guide previews the full workflow. The example commands require the LIBERO adapter, memory selection and Codex integration planned for later releases.

Overview
----------------

Long robot tasks accumulate similar views and repeated action records. Before each model request, Skim selects images, actions, and text from the conversation while preserving recent observations and key execution feedback.

Skim uses RPent’s prompts, tools, and memory store. By default, it keeps all memory reads and places recognized, complete reads after the initial prompts to promote prefix reuse. Lower ``--rho-memory`` to select relevant sections.

.. _skim-quick-start:

Quick start
----------------------

Skim supports LIBERO with Codex account authentication. Prepare LIBERO and sign in to Codex. Use the default context strategy and direct tool calls. Leave ``CODEX_API_KEY`` and ``CODEX_BASE_URL`` unset.

Install
~~~~~~~~~~~~~~

.. code-block:: bash

   rpent-install install robot-libero infra-skim --venv .venv-libero-skim
   source .venv-libero-skim/bin/activate

Run
~~~~~~~~~~~~

Run LIBERO-Pro Object task 1 with seed 0.

.. code-block:: bash

   rpent --robot libero --planner codex --libero-type pro \
     --suite libero_object_task --task 1 --seed 0 \
     --rho-image 0.1 --rho-action 0.1 --rho-text 0.1 --rho-memory 1

Supply image, action, and text thresholds together. The range is ``(0, 1]``. Lower values generally retain less history. A threshold of ``0.1`` sets a fraction of the total score. The number of retained items varies by task. Omit all Skim options to run the native baseline.

Inspect results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In ``transcript_*.json``, check ``stats.skim`` for encoder warmup time (``warmup_s``) and per-request selection time (``selection_s``). Use the model’s reported token counts.

See the :doc:`CLI reference <cli>` for all Skim options.
