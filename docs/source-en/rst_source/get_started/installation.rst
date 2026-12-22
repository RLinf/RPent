Installation
============

Install an isolated RPent environment for a robot, simulator, or standalone
model service from a source checkout, and verify that its dependencies work.
For a complete first LIBERO-PRO run with assets and checkpoints, follow
:doc:`quickstart`.

Requirements
------------

- Linux ``x86_64`` and `uv <https://docs.astral.sh/uv/getting-started/installation/>`_.
- Python 3.10–3.12. ``rpent install`` automatically selects the newest supported
  minor accepted by all requested components and asks ``uv`` to provision it.
- An NVIDIA GPU and driver compatible with the selected component's PyTorch build.

Install an Environment
----------------------

Clone the repository and install the zero-dependency ``rpent`` CLI launcher
once outside your robot virtual environments (so ``rpent`` is available before
any ``.venv-*`` exists):

.. code-block:: bash

   git clone https://github.com/RLinf/RPent rpent && cd rpent
   uv tool install --offline ./cli
   rpent install --robot libero --venv .venv-libero && source .venv-libero/bin/activate

``uv tool install --offline ./cli`` builds and installs the launcher itself with
**zero network access** using the in-tree PEP 517 backend and a local Python
``>=3.10`` interpreter. If no local Python ``>=3.10`` is installed yet, run
``uv python install 3.12`` first (when using China mirrors, set
``UV_PYTHON_INSTALL_MIRROR`` before that step because ``--use-mirror`` applies
after the launcher is installed). When your current interpreter lacks
installer dependencies (``packaging`` / ``tomli`` on Python 3.10), ``rpent``
automatically bootstraps the installer via ``uv run`` (set
``UV_OFFLINE=1`` to keep that inner ``uv run`` offline using cached packages).
You only need to reinstall the launcher when ``cli/`` itself changes. For
zero-install invocation without adding ``rpent`` to your ``PATH``, use
``uvx --offline --from ./cli rpent ...``. You can also run tasks without
manually activating the environment by passing
``rpent run --venv .venv-libero --robot libero ...``.

Common installer options:

- **Compose components:** Combine repeatable orthogonal selectors
  (``--robot``, ``--sim``, ``--model``, ``--tool``, ``--infra``) to share one
  environment (for example, ``--model openpi --infra rlinf`` for a standalone
  Pi0.5 VLA host, or ``--robot libero --infra dev`` for development with test
  tools).
- **Select Python:** Pass ``--python <version>`` (such as ``3.11``) to choose a
  specific supported Python version.
- **Preview requirements:** Pass ``--dry-run`` to inspect the generated
  requirements without installing.
- **Select repo root:** Pass ``--root <dir>`` after ``install``, ``list``,
  ``check``, or ``doctor`` to operate on a specific checkout (or set
  ``RPENT_REPO_ROOT`` as the fallback when running outside a checkout).

Mirrors and CUDA PyTorch Backends
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass ``--use-mirror`` to route PyPI packages, Python downloads, and GitHub
clones through China mirrors without modifying ``~/.gitconfig`` (set
``GITHUB_PREFIX`` to override the default ``https://gh-proxy.com/`` proxy).
Pass ``--torch-backend`` to select a PyTorch wheel index (``auto``, ``cpu``,
``cu124``, ``cu126``, ``cu128``):

.. code-block:: bash

   rpent install --robot libero --venv .venv-libero \
     --use-mirror --torch-backend cu126

To use a custom PyPI mirror, pass
``--index-url https://pypi.tuna.tsinghua.edu.cn/simple`` or set
``UV_DEFAULT_INDEX`` / ``UV_INDEX_URL`` before installing (if both are set,
``UV_INDEX_URL`` takes precedence over ``UV_DEFAULT_INDEX``, matching ``uv``).
When ``--use-mirror`` and ``--index-url`` are passed together, PyPI uses the
explicit ``--index-url`` while Python downloads and GitHub clones still use
China mirrors. ``rpent check --use-mirror`` requires ``--resolve``.
You can also set ``UV_TORCH_BACKEND`` instead of passing ``--torch-backend``.

Common Environments
-------------------

Installing a ``robot-*`` component pulls in the planner layer, tools,
simulator, and required model services into one virtual environment. Check each
platform's guide for extra system prerequisites or asset downloads.

.. list-table::
   :header-rows: 1
   :widths: 20 46 34

   * - Environment
     - Install command
     - Python & guide
   * - LIBERO / LIBERO-PRO
     - ``rpent install --robot libero --venv .venv-libero``
     - 3.12 · :doc:`../simulators/libero`
   * - LIBERO-plus
     - ``rpent install --robot libero_plus --venv .venv-libero-plus``
     - 3.12 · :doc:`../simulators/libero`
   * - RoboCasa365
     - ``rpent install --robot robocasa --venv .venv-robocasa``
     - 3.10 · :doc:`../simulators/robocasa`
   * - RoboTwin
     - ``rpent install --robot robotwin --venv .venv-robotwin``
     - 3.11 · :doc:`../simulators/robotwin`
   * - MetaWorld
     - ``rpent install --robot metaworld --venv .venv-metaworld``
     - 3.12 · :doc:`../simulators/metaworld`
   * - RoboLab
     - ``rpent install --robot robolab --venv .venv-robolab-policy``
     - 3.11 · :doc:`../simulators/robolab`
   * - RoboDojo
     - ``rpent install --robot robodojo --venv .venv-robodojo``
     - 3.11 · :doc:`../simulators/robodojo`
   * - EFE (host debug)
     - ``rpent install --robot efe --venv .venv-efe``
     - 3.12 · :doc:`../simulators/efe` (Harbor trials use ``$EFE_ROOT/.venv``)
   * - Single-Arm Franka
     - ``rpent install --robot franka --venv .venv-franka-real``
     - 3.12 · :doc:`../real_world_robots/franka`
   * - Dual-Arm Franka
     - ``rpent install --robot dual_franka --venv .venv-dual-franka-real``
     - 3.12 · :doc:`../real_world_robots/dual_franka`
   * - YAM (control machine)
     - ``rpent install --robot yam --venv .venv-yam-real``
     - 3.11 · :doc:`../real_world_robots/yam`

.. dropdown:: Standalone Model and Developer Environments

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
      * - Minimal core
        - ``rpent install --infra minimal --venv .venv-minimal``
        - 3.12 · CLI & discovery check
      * - Development tools
        - ``rpent install --infra dev --venv .venv-dev``
        - 3.12 · Lint & test tools
      * - Full unit test suite
        - ``rpent install --infra unit_cpu --venv .venv-unit-cpu``
        - 3.12 · Adds CPU Torch for CI tests

   Model components marked ``[external runtime]`` in ``rpent list``
   (``external_runtime = true`` in ``component.toml``) install only the RPent
   RPC adapter; run the model service with its weights in a separate
   environment, then pass its address via ``--am-endpoint`` (see
   :doc:`../guides/advanced_deployment`). ``rpent list`` prints each component's
   canonical ID, selector hint (for example ``(--robot libero)``), required
   components, and the ``[external runtime]`` legend.

Verify an Environment
---------------------

Run ``doctor`` to check that the installed environment matches its manifests,
passes dependency checks, and can import every installed component:

.. code-block:: bash

   rpent doctor --venv .venv-libero

.. dropdown:: Diagnostic Details and ``--fingerprint``

   Pass ``--fingerprint`` to print the stored installation metadata JSON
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
   probes succeed, ``doctor`` reports a ``warn`` line instead of failing.

   In CI or scripts that run ``rpent doctor`` right after ``install``,
   pass ``--no-probe`` to ``install`` to skip redundant post-install component
   import probes.

.. dropdown:: Migrating from Legacy ``pyproject.toml`` Extras

   Per-robot ``pyproject.toml`` extras (``uv pip install -e ".[...]"``) are
   replaced by ``rpent install`` components:

   .. list-table::
      :header-rows: 1
      :widths: 36 64

      * - Former extra
        - Current command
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
     ``.rpent/venvs/<sorted unique components joined by +>`` inside the checkout.
   - **Reuse and extra packages:** re-running ``install`` for the same set of
     components updates packages in place and preserves extra installed
     packages (such as ``modelscope``, ``pre-commit``, or editable RLinf
     checkouts). Pass ``--force`` to recreate the virtual environment cleanly;
     if recreation fails, the previous environment is restored.
   - **Foreign virtual environments:** ``rpent install`` refuses to overwrite a
     non-empty non-venv directory, and it refuses to add packages to a
     virtualenv that already contains anything beyond the Python baseline
     (``pip``, ``setuptools``, ``wheel``) unless ``--force`` is passed. For externally
     managed environments, run ``uv pip install -e .`` on service-only hosts
     (such as the YAM inference machine in :doc:`../real_world_robots/yam`), or
     ``uv pip install -e ".[planner]"`` when running the ``rpent`` CLI (such as
     Harbor in :doc:`../simulators/efe`).
   - **PyPI wheel vs. checkout:** ``pip install rpent`` installs the core
     runtime only (``rpent[planner]`` adds planner adapters and the dashboard)
     without robot integrations or simulator/model components. Run robots from a
     source checkout built with ``rpent install``.

For contributor manifest checks (``list``, ``check --all``, ``--resolve``), see
:doc:`../development/testing`.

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
mode, or materialize just the affected package from its ``uv pip freeze`` line:

.. code-block:: bash

   # Option 1: recreate the environment without symlink mode
   UV_LINK_MODE=copy rpent install --robot libero --venv .venv-libero --force

   # Option 2: reinstall only the affected package in copy mode
   uv pip install --link-mode copy --reinstall-package <package> --no-deps "<requirement>"

Slow Installs, GitHub Clone Stalls, or Cache Lock Timeouts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Cache misses:** When sharing a ``uv`` cache across users or jobs, keep the
  same PyPI mirror URL; switching mirrors misses the existing cache and forces
  large wheels to re-download.
- **Lock timeouts:** Running multiple installs for the same Python version
  against a shared cache at the same time can hit cache lock timeouts. Run them
  sequentially and raise ``UV_LOCK_TIMEOUT`` (for example,
  ``UV_LOCK_TIMEOUT=1200``).
- **Slow GitHub clones:** Pass ``--use-mirror`` (see above). To use a custom
  GitHub proxy instead of the default, set ``GITHUB_PREFIX``:

  .. code-block:: bash

     GITHUB_PREFIX=https://<your-github-proxy>/ \
     rpent install --robot libero --venv .venv-libero --use-mirror
