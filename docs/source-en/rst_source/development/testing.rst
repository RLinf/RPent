Testing and CI
==============

RPent separates verification into offline CPU unit tests, repository layout checks,
and declarative GPU end-to-end suites. Offline unit tests and layout checks run
on any CPU development machine; GPU end-to-end suites require a dedicated NVIDIA
GPU host with EGL and target assets.

Run Tests Locally
-----------------

Run Offline Tests Locally
~~~~~~~~~~~~~~~~~~~~~~~~~

Install ``infra-unit_cpu`` (which includes CPU PyTorch required by model-server unit tests) and run pytest:

.. code-block:: bash

   ./rpent-install.sh install infra-unit_cpu --venv .venv-unit-cpu
   .venv-unit-cpu/bin/python -m pytest tests/unit_tests -v
   # Replace <name> with a robot directory under robots/ (for example: libero, robocasa).
   .venv-unit-cpu/bin/python -m pytest tests/unit_tests/robots/<name> -v

Run the repository layout check without activating a virtualenv:

.. code-block:: bash

   ./tests/tooling/run.sh layout

.. _deepseek-runtime-tests:

Test the DeepSeek Harness Runtime
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run the :ref:`SDK bridge <deepseek-runtime-bridge>` tests on CPU with a
local mock model. The default ``infra-unit_cpu`` environment skips this suite,
which covers tool results, images, retries, and process cleanup.
If you followed the custom planner guide, you already have the test tools.
Otherwise, create the development environment from your RPent checkout.

.. code-block:: bash

   ./rpent-install.sh install infra-dsh infra-dev --venv .venv-dsh

Run the suite from the checkout.

.. code-block:: bash

   .venv-dsh/bin/python -m pytest -q tests/unit_tests/rpent/planner/runtime

CI tests Python 3.10, 3.11, and 3.12. For each version it runs the suite
from the source checkout, installs the core wheel in a second environment
with ``infra-dsh`` and ``infra-dev``, and runs the suite outside the checkout
with ``python -I`` to verify that the installed wheel includes a working bridge.

Run GPU Suites Locally
~~~~~~~~~~~~~~~~~~~~~~

On a host with a dedicated NVIDIA GPU, EGL, and the target's assets and checkpoints, pass two new directories for test outputs and virtualenvs. Replace ``<target>`` with a suite basename under ``tests/e2e_tests/suites/*.toml`` (for example ``libero``, ``libero-pro``, ``robocasa``, ``robotwin``) or ``all``. Single-GPU suites need one ordinal in ``CUDA_VISIBLE_DEVICES`` (for example ``0``); ``robodojo`` and ``all`` require two physical GPUs (for example ``0,1``):

.. code-block:: bash

   export CUDA_VISIBLE_DEVICES=0  # Use two ordinals (for example 0,1) for robodojo or all
   export MUJOCO_GL=egl
   export PYOPENGL_PLATFORM=egl

   bash tests/e2e_tests/run_gpu_suite.sh \
     <target> \
     /path/to/new-output-dir \
     /path/to/new-venv-root

When a suite fails, inspect ``/path/to/new-output-dir`` for the per-suite JUnit XML report, ``env_server.log`` / model-server logs inside each case subdirectory, and ``*-daemon-cleanup.txt`` for leftover-process diagnostics.

To debug a single suite or case inside an existing virtual environment, install
the target robot together with ``infra-dev`` (for example,
``./rpent-install.sh install robot-libero infra-dev --venv .venv-libero-dev``).
Then set the GPU and EGL variables (plus ``RPENT_SHARED_ROOT`` if assets live
outside ``/mnt/public/rpent_shared``) and filter with ``pytest -k`` (such as
``pi05`` or ``rldx``):

.. code-block:: bash

   CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
     RPENT_E2E_SUITE=<target> pytest tests/e2e_tests/test_suites.py -v -k <expression>

Tests Required for a New Robot or Model
---------------------------------------

Adding a Robot or Simulator
~~~~~~~~~~~~~~~~~~~~~~~~~~~

When adding a robot under ``robots/<name>/`` (and an optional simulator under ``components/sim/<name>/``):

1. **Offline CPU unit tests** under ``tests/unit_tests/robots/<name>/``:

   - Verify robot registration, CLI flags, configuration parsing, prompts, and tool schemas.
   - Verify CLI execution, local RPC communication, and child-process cleanup using lightweight local test servers instead of real simulators or models.
   - Run ``./tests/tooling/run.sh layout`` and ``tests/unit_tests/installs/`` to verify ``component.toml`` and import boundaries.

2. **GPU end-to-end suite** (add ``tests/e2e_tests/suites/<name>.toml``; see ``robocasa.toml`` or ``libero.toml`` in the same directory):

   CI discovers ``suites/*.toml`` automatically without workflow or script edits:

   - Set ``component`` to the install component and add one ``[[cases]]`` entry per action-model backend (put shared flags and defaults in ``base_args`` / ``env``).
   - Write relative ``assets/...``, ``models/...``, and ``venvs/...`` paths and use ``{gpu}`` for the GPU index; missing paths skip that case automatically.
   - Optionally set ``action_tool`` and ``action_count_field`` to verify real simulator steps ran; add ``[setup]`` or ``[cases.sidecar]`` only when special post-install steps or a local service are needed.

See :doc:`add_robot` for the full robot integration guide.

Adding a Model
~~~~~~~~~~~~~~

When adding an action model or perception model under ``components/models/<name>/``:

1. **Offline CPU unit tests** under ``tests/unit_tests/components/models/`` (and ``tests/unit_tests/robots/<robot>/`` for robot-specific adapters):

   - Verify configuration validation, startup arguments, and observation/action format conversion.
   - Verify local HTTP/socket communication with a lightweight test backend, including session isolation, reset, error handling, and worker shutdown.

2. **GPU end-to-end case** in each supported robot's ``tests/e2e_tests/suites/<robot>.toml``:

   - Add a ``[[cases]]`` entry with the backend's CLI arguments and relative resource paths under the shared root.
   - Missing checkpoints, interpreters, or endpoints automatically skip only that case without failing the rest of the suite.

See :doc:`add_action_model` for the full action-model integration guide.

Reference Details
-----------------

.. dropdown:: Validate Component Manifests (``list``, ``check``, ``--resolve``)

   Inspect all available components and validate manifests before installing:

   .. code-block:: bash

      ./rpent-install.sh list
      ./rpent-install.sh check --all

   ``check`` computes each component's dependency set without downloading
   packages, verifying Python ranges, exact-pin conflicts, and mutual-exclusion
   rules. Passing several component names checks whether they can share one
   environment.

   Add ``--resolve`` to run ``uv pip compile`` against Linux ``x86_64``
   (default ``manylinux_2_31``, or ``manylinux_2_35`` when required by a
   component such as ``sim-robodojo``) and discard the temporary output.
   Checking environments that build ``nvidia-curobo`` requires a Linux host
   with ``CUDA_HOME`` set.

.. dropdown:: Test Directory Layout and Naming Conventions

   ``tests/`` contains three top-level directories:

   .. list-table::
      :header-rows: 1
      :widths: 26 74

      * - Directory
        - Scope
      * - ``tests/unit_tests/``
        - Offline CPU unit tests that run without a GPU, simulator, or model weights. They verify interfaces, configuration parsing, data transforms, and process cleanup using lightweight in-memory test doubles.
      * - ``tests/tooling/``
        - Standalone scripts that validate repository layout, ``component.toml`` manifests, and import boundaries before any Python environment is installed.
      * - ``tests/e2e_tests/``
        - Declarative GPU end-to-end suites under ``suites/*.toml`` driven by a shared runner (``run_gpu_suite.sh``) that exercises every advertised tool through the public CLI.

   Unit test directories mirror the source tree:

   .. list-table::
      :header-rows: 1
      :widths: 36 64

      * - Source directory
        - Unit test directory
      * - ``rpent/<module>``
        - ``tests/unit_tests/rpent/<module>/``
      * - ``robots/<name>/``
        - ``tests/unit_tests/robots/<name>/``
      * - ``components/models/<name>/``
        - ``tests/unit_tests/components/models/``
      * - ``components/tools/<name>/``
        - ``tests/unit_tests/components/tools/``
      * - ``tests/tooling/``
        - ``tests/unit_tests/tooling/``
      * - ``component.toml`` install manifests
        - Validated by ``tests/unit_tests/installs/`` and ``./tests/tooling/run.sh layout``

   Conventions:

   - Keep test helper classes and setup code inside the test file that uses them; move shared setup helpers to ``conftest.py`` only when multiple test files reuse them.
   - Name test files after their focus: ``*_contracts.py`` for public APIs and configuration, ``*_loopback.py`` for local socket or HTTP communication, ``*_lifecycle.py`` for startup and cleanup, and ``*_smoke.py`` for basic startup checks.
   - Keep ``tests/unit_tests/rpent/install/`` focused on installer logic using temporary directories, and keep checks on the checked-in ``component.toml`` files in ``tests/unit_tests/installs/``.

.. dropdown:: Simulator CI Selection and Scheduling Internals

   GitHub runs CPU unit tests on every push and pull request, reporting line
   coverage in the test logs. **Simulator CI** validates installation and GPU
   suites under the following rules:

   - **Trigger and gate**: Runs on pushes to ``main`` and on non-draft PRs labeled
     ``run-ci``. Draft or unlabeled PRs fail the selection gate until marked ready
     and labeled (fork PRs require re-applying ``run-ci`` after new pushes).
   - **Split install and eval**: Splits work into per-component ``install`` jobs
     (0 GPU slots; concurrency-limited via ``gpu_slots.py --kind install``) and
     per-case ``eval`` jobs (``<suite>:<case>``), allocating one or more GPU slots
     through the host-local ``flock`` pool in ``tests/tooling/gpu_slots.py``.
   - **Cached environment reuse**: Changes to installer code, packaging, or
     ``component.toml`` manifests run clean ``install`` jobs before ``eval``.
     Runtime-only code changes skip ``install`` and run ``eval`` against
     content-hashed cached virtual environments.
   - **Path-based selection**: Once labeled, RLDX runtime changes trigger only
     ``robocasa:rldx``, shared runtime changes trigger all eval cases, and
     documentation-only changes skip GPU runs and pass.

   Each selected GPU suite runs a bounded tool-coverage check (not native task
   success or environment ``terminated`` / evaluator pass), exercising every
   advertised tool one at a time through the public CLI and ending by calling
   ``finish``.
