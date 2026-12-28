.. Real-world robot guide template: copy this file, replace every <...>, and
.. delete these comments. Rules: .agents/skills/docs/rules/simulator.md.

<Robot Name>
============

.. figure:: https://raw.githubusercontent.com/<org>/<repo>/<branch>/<path>
   :alt: <Robot Name> hardware setup
   :width: 90%
   :align: center
   :figclass: rpent-robot-figure

   <What the figure shows, with credit if upstream.>

Deploy RPent on <Robot Name> for <task domain>.

.. warning::

   Keep an emergency stop within reach during every physical run and verify workspace clearance before executing motion commands.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models

      <Supported VLA/WAM or analytic primitives.>

   .. grid-item-card:: Planners

      ``api``, ``claude_code``, ``codex``, ``gemini_cli``, ``opencode``

   .. grid-item-card:: Tasks

      <Supported real-world tasks.>

   .. grid-item-card:: Hardware

      <Robot controller, camera(s), GPU host, network link.>

Installation
------------

Install the ``rpent`` launcher once with ``uv tool install ./cli`` if needed (see :doc:`../get_started/installation`), then install the robot environment with ``--robot <name>``:

.. code-block:: bash

   rpent install --robot <name> --venv .venv-<name>
   source .venv-<name>/bin/activate

Calibration and Configuration
-----------------------------

<Camera calibration, robot config YAML under ``robots/<name>/config/``, and controller IP/port setup.>

Verify Basic Motion
-------------------

<Short bounded motion and gripper check before running a full task.>

Run a Task
----------

.. code-block:: bash

   rpent --robot <robot_id> --robot-config robots/<name>/config/example.yaml --planner <planner>

View Results and Stopping
-------------------------

<Saved artifacts under ``--output-dir``, safe shutdown procedure, and operator reset steps.>
