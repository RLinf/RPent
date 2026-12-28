.. Development / extension guide template: copy this file, replace every <...>,
.. and delete these comments. Rules: .agents/skills/docs/rules/development.md.

<Add or Understand Component>
=============================

<One paragraph stating the engineering problem, what you add, and what works once integrated.>

Prerequisites
-------------

- RPent checkout with the development and test environment installed (``rpent install --infra dev --venv .venv-dev`` installs the ``dev`` infrastructure component: core RPent, planner, and pytest/docutils tools).
- <Upstream package, checkpoint, or hardware/simulator requirements.>

Extension Points and Files
--------------------------

.. list-table::
   :header-rows: 1

   * - Step
     - File
     - Contract
   * - 1
     - ``<path>``
     - <What you register or implement.>

Minimal End-to-End Example
--------------------------

<One sentence stating what the snippet demonstrates (label illustrative sketches explicitly).>

.. code-block:: python

   # Illustrative example matching the current contract on main.

Public Contract Walkthrough
---------------------------

<Walk through inputs, return values, and lifecycle ownership in caller order.>

Verify Locally
--------------

Run layout, manifest, and offline CPU unit tests:

.. code-block:: bash

   ./tests/tooling/run.sh layout
   rpent check --all
   pytest tests/unit_tests/<area>/ -v
