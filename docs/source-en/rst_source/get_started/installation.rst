Installation
============

Install an isolated RPent environment for a robot, simulator, or standalone
model service from a source checkout, and verify that its dependencies work.
For a complete first LIBERO-PRO run with assets and checkpoints, follow
:doc:`quickstart`.

Requirements
------------

- Linux ``x86_64`` and `uv <https://docs.astral.sh/uv/getting-started/installation/>`_.
- Python 3.10–3.12. ``rpent install`` picks the newest version supported by
  all requested components and installs it with ``uv``.
- An NVIDIA GPU and driver compatible with the selected component's PyTorch
  build (not required for CPU-only MetaWorld or infra environments).

Install an Environment
----------------------

Clone the repository, install the ``rpent`` launcher once, and install a robot
environment:

.. code-block:: bash

   git clone https://github.com/RLinf/RPent rpent && cd rpent
   uv tool install ./cli
   rpent install --robot libero

By default, ``rpent install`` creates the virtual environment under
``.rpent/venvs/robot-<name>`` (or ``.rpent/venvs/<components joined by +>`` when
composing multiple components). ``rpent run --robot <name>`` uses that
environment automatically without activating it.

To install to a custom path instead, pass ``--venv <dir>`` (for example,
``rpent install --robot libero --venv .venv-libero``), then activate it
(``source .venv-libero/bin/activate``) or pass ``--venv .venv-libero`` to
``rpent run``.

.. note::

   Without the ``rpent`` launcher, run the same ``install``, ``list``,
   ``check``, and ``doctor`` commands through ``bash requirements/install.sh``
   (for example, ``bash requirements/install.sh install --robot libero``).

Common installer options:

- **Compose components:** Pass multiple flags (``--robot``, ``--sim``,
  ``--model``, ``--tool``, ``--infra``) in one environment—for example,
  ``--model openpi --infra rlinf`` for a standalone Pi0.5 VLA host, or
  ``--robot libero --infra dev`` for development with test tools.
- **Select Python:** Pass ``--python <version>`` (such as ``3.11``) to choose a
  specific supported Python version.
- **Preview requirements:** Pass ``--dry-run`` to inspect the generated
  requirements without installing.

Mirrors and CUDA PyTorch Backends
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass ``--use-mirror`` to route PyPI packages, Python downloads, and GitHub
clones through China mirrors without modifying ``~/.gitconfig``.
Pass ``--torch-backend`` to select a PyTorch wheel index (``auto``, ``cpu``,
``cu124``, ``cu126``, ``cu128``):

.. code-block:: bash

   rpent install --robot libero --use-mirror --torch-backend cu126

To use a custom PyPI mirror, pass
``--index-url https://pypi.tuna.tsinghua.edu.cn/simple`` or set
``UV_DEFAULT_INDEX`` / ``UV_INDEX_URL`` before installing. You can also set
``UV_TORCH_BACKEND`` instead of passing ``--torch-backend``.

Common Environments
-------------------

Installing a ``--robot`` target pulls in the planner layer, tools, simulator,
and required model services into one virtual environment. Check each platform's
guide for extra system prerequisites or asset downloads.

.. list-table::
   :header-rows: 1
   :widths: 20 46 34

   * - Environment
     - Install command
     - Python & guide
   * - LIBERO / LIBERO-PRO
     - ``rpent install --robot libero``
     - 3.12 · :doc:`../simulators/libero`
   * - LIBERO-plus
     - ``rpent install --robot libero_plus --venv .venv-libero-plus``
     - 3.12 · :doc:`../simulators/libero` (run with ``--venv .venv-libero-plus --robot libero --libero-type plus``)
   * - RoboCasa365
     - ``rpent install --robot robocasa``
     - 3.10 · :doc:`../simulators/robocasa`
   * - RoboTwin
     - ``rpent install --robot robotwin``
     - 3.11 · :doc:`../simulators/robotwin`
   * - MetaWorld
     - ``rpent install --robot metaworld``
     - 3.12 · :doc:`../simulators/metaworld`
   * - RoboLab
     - ``rpent install --robot robolab``
     - 3.11 · :doc:`../simulators/robolab`
   * - RoboDojo
     - ``rpent install --robot robodojo``
     - 3.11 · :doc:`../simulators/robodojo`
   * - EFE (host debug)
     - ``rpent install --robot efe``
     - 3.12 · :doc:`../simulators/efe` (Harbor trials use ``$EFE_ROOT/.venv``)
   * - Single-Arm Franka
     - ``rpent install --robot franka``
     - 3.12 · :doc:`../real_world_robots/franka`
   * - Dual-Arm Franka
     - ``rpent install --robot dual_franka``
     - 3.12 · :doc:`../real_world_robots/dual_franka`
   * - YAM (control machine)
     - ``rpent install --robot yam``
     - 3.11 · :doc:`../real_world_robots/yam`

.. dropdown:: Standalone Model, Tool, and Developer Environments

   .. list-table::
      :header-rows: 1
      :widths: 20 46 34

      * - Environment
        - Install command
        - Python & guide
      * - Standalone Pi0.5 VLA
        - ``rpent install --model openpi --infra rlinf --venv .venv-openpi``
        - 3.12 · :doc:`../guides/advanced_deployment`
      * - Standalone Molmo
        - ``rpent install --model molmo --venv .venv-molmo``
        - 3.12 · :doc:`../guides/flash`
      * - Offline mapping
        - ``./rpent-install.sh install tool-mapping --venv .venv-mapping``
        - 3.12 · :doc:`../guides/mapping`
      * - LingBot-Depth
        - ``./rpent-install.sh install tool-mapping_lingbot --venv .venv-mapping-lingbot``
        - 3.12 · :ref:`Refine Depth <mapping-lingbot-depth>`
      * - Minimal core
        - ``rpent install --infra minimal --venv .venv-minimal``
        - 3.12 · CLI & discovery check
      * - Development tools
        - ``rpent install --infra dev --venv .venv-dev``
        - 3.12 · Lint & test tools
      * - Full unit test suite
        - ``rpent install --infra unit_cpu --venv .venv-unit-cpu``
        - 3.12 · Adds CPU Torch for CI tests

   Model components marked ``[external runtime]`` in ``rpent list`` install
   only the RPent RPC adapter; run the model service with its weights in a
   separate environment.

Verify an Environment
---------------------

Run ``rpent doctor`` to verify that an installed virtual environment matches its
manifests, passes dependency checks, and imports every installed component. Pass
``--robot <name>`` for a default checkout environment (including a composed
environment containing that robot), or ``--venv <dir>`` for a custom path:

.. code-block:: bash

   rpent doctor --robot libero
   rpent doctor --venv .venv-libero

.. dropdown:: Diagnostic Details and ``--fingerprint``

   Pass ``--fingerprint`` to print the stored ``rpent-install.json`` metadata
   and its hash without running checks:

   .. code-block:: bash

      rpent doctor --venv .venv-libero --fingerprint

   A healthy environment prints ``ok`` lines for targets, installation inputs,
   package set, ``uv pip check``, and each component import probe:

   .. code-block:: text

      ok   targets: robot-libero
      ok   installed at: 2026-11-28T00:00:00Z
      ok   installation inputs unchanged
      ok   python: 3.12.11
      ok   platform: linux-x86_64
      ok   installed package set matches the fingerprint
      ok   uv pip check
      ok   probe robot-libero: import robots.libero

   If you added extra packages to the environment (such as ``modelscope`` or a
   custom CUDA PyTorch wheel) and both ``uv pip check`` and all component
   probes succeed, ``rpent doctor`` reports a ``warn`` line instead of failing.

   In CI or scripts that run ``rpent doctor`` right after ``rpent install``,
   pass ``--no-probe`` to ``rpent install`` to skip redundant post-install
   component import probes.

.. dropdown:: Migrating from Legacy ``pyproject.toml`` Extras

   Per-robot ``pyproject.toml`` extras (``uv pip install -e ".[...]"``) are
   replaced by ``rpent install`` components:

   .. list-table::
      :header-rows: 1
      :widths: 36 64

      * - Former extra
        - Install command
      * - ``.[libero]``, ``.[libero-pro]``
        - ``rpent install --robot libero --venv .venv-libero``
      * - ``.[libero-plus]``
        - ``rpent install --robot libero_plus --venv .venv-libero-plus``
      * - ``.[robocasa]``
        - ``rpent install --robot robocasa --venv .venv-robocasa``
      * - ``.[robotwin]``
        - ``rpent install --robot robotwin --venv .venv-robotwin``
      * - ``.[robolab]``
        - ``rpent install --robot robolab --venv .venv-robolab-policy``
      * - ``.[robodojo]``
        - ``rpent install --robot robodojo --venv .venv-robodojo``
      * - ``.[robodojo-sim]``
        - ``rpent install --sim robodojo --venv .venv-robodojo-sim``
      * - ``.[franka]``
        - ``rpent install --robot franka --venv .venv-franka-real``
      * - ``.[yam]``
        - ``rpent install --robot yam --venv .venv-yam-real``
      * - ``.[flywheel]``
        - ``rpent install --tool flywheel --venv .venv-flywheel``
      * - ``.[molmo]``
        - ``rpent install --model molmo --venv .venv-molmo``
      * - ``.[sam3]``
        - ``rpent install --model sam3 --venv .venv-sam3``
      * - ``.[rlinf]``
        - ``rpent install --infra rlinf --venv .venv-rlinf``
      * - ``.[test]``
        - ``rpent install --infra dev --venv .venv-dev``

.. dropdown:: Environment Reuse, Extra Packages, and Wheel Scope

   - **Default path:** omitting ``--venv`` installs into
     ``.rpent/venvs/<components joined by +>`` inside the checkout (for a single
     robot, ``.rpent/venvs/robot-<name>``).
   - **Reuse and extra packages:** re-running ``rpent install`` for the same set
     of components updates packages in place and preserves extra installed
     packages (such as ``modelscope``, ``pre-commit``, or editable RLinf
     checkouts). Pass ``--force`` to recreate the virtual environment cleanly;
     if recreation fails, the previous environment is restored.
   - **Foreign virtual environments:** ``rpent install`` refuses to overwrite a
     non-empty directory that is not a virtual environment, and it will not
     write into a virtual environment created by another tool without
     ``--force``. For externally managed environments, run
     ``uv pip install -e .`` on service-only hosts (such as the YAM inference
     machine in :doc:`../real_world_robots/yam`), or
     ``uv pip install -e ".[planner]"`` when running the ``rpent`` CLI (such as
     Harbor in :doc:`../simulators/efe`).
   - **PyPI wheel vs. checkout:** ``pip install rpent`` installs the core
     runtime only (``rpent[planner]`` adds planner adapters and the Dashboard)
     without robot integrations or simulator/model components. Run robots from a
     source checkout built with ``rpent install``.

For contributor manifest checks (``rpent list``, ``rpent check --all``,
``--resolve``), see :doc:`../development/testing`.

FAQ
---

CUDA Unavailable or Model Server Exits Immediately
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Components such as ``model-sam3``, ``model-rldx``, and ``robot-robocasa`` do not
pin a specific PyTorch CUDA build. Without ``--torch-backend``, ``uv`` may pull
the newest CUDA 13.x wheel, which cannot use the GPU on older NVIDIA drivers
(for example, driver 550). Run ``nvidia-smi`` to check the CUDA version
supported by your driver and pass a matching backend when installing (for
example, ``--torch-backend cu126`` or ``UV_TORCH_BACKEND=cu126``).

LIBERO / LIBERO-PRO Missing Assets After Setting Config Path
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When ``UV_LINK_MODE=symlink`` is enabled, ``rpent-liberopro`` and
``rpent-libero`` files inside the virtual environment are symlinks into the
read-only ``uv`` cache, so relative asset lookups resolve into the cache
directory instead of the environment. Recreate the environment in ``copy``
mode, or reinstall only the affected package from its ``uv pip freeze`` line:

.. code-block:: bash

   # Option 1: recreate the environment without symlink mode
   UV_LINK_MODE=copy rpent install --robot libero --force

   # Option 2: reinstall only the affected package in copy mode
   uv pip install --link-mode copy --reinstall-package <package> --no-deps "<requirement>"

Slow Installs, GitHub Clone Stalls, or Cache Lock Timeouts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Cache misses:** When sharing a ``uv`` cache across users or jobs, keep the
  same PyPI mirror URL; switching mirrors misses the existing cache and forces
  large wheels to re-download.
- **Lock timeouts:** Running multiple installs for the same Python version
  against a shared cache concurrently can hit cache lock timeouts. Run them
  sequentially and raise ``UV_LOCK_TIMEOUT`` (for example,
  ``UV_LOCK_TIMEOUT=1200``).
- **Slow GitHub clones:** Pass ``--use-mirror`` to route clones through
  ``https://gh-proxy.com/``. Set ``GITHUB_PREFIX`` to use another proxy:

  .. code-block:: bash

     GITHUB_PREFIX=https://<your-github-proxy>/ \
     rpent install --robot libero --use-mirror
