.. User guide template: copy this file, replace every <...>, and delete these
.. comments. Rules: .agents/skills/docs/rules/guide.md and docs/STYLE_GUIDE.md.

<Task-Oriented Guide Title>
===========================

<One or two sentences stating what the reader accomplishes with this workflow and when to use it.>

Prerequisites
-------------

- Working RPent environment installed via :doc:`../get_started/installation` (for example ``./rpent-install.sh install robot-libero --venv .venv-libero``).
- Configured planner credentials (see :doc:`configure_planner`).
- <Any extra checkpoint, endpoint, or hardware prerequisite.>

<Main Action Heading>
---------------------

<One sentence introducing the primary runnable command sequence:>

.. code-block:: bash

   rpent --robot <robot_id> --planner <planner> <key flags>

Key options you may adjust (see :doc:`cli` for the complete option table):

- ``<flag>``: <what it controls and its default>.

Inspect Output
--------------

<Explain the saved artifacts under ``--output-dir`` and how to verify the expected outcome.>

Common Issues
-------------

- **<Symptom>**: <concrete cause and fix>.
