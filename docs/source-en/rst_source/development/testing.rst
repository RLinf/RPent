Testing and CI
==============

RPent separates verification into static checks, offline CPU unit tests, and
end-to-end or heavy-dependency suites. Static checks run offline on any
development machine, offline CPU unit tests run on Linux without a GPU (with
single-robot subsets also running without ``nono``), and end-to-end or
heavy-dependency suites require their external dependencies or a dedicated
NVIDIA GPU host with EGL and target assets.

Run Tests Locally
-----------------

Run Offline Tests Locally
~~~~~~~~~~~~~~~~~~~~~~~~~

Set up the :ref:`PyRUA sandbox <pyrua-sandbox>` before running the full
offline suite; PyRUA unit tests require Linux with ``nono`` and fail if
``nono`` is missing. Single-robot offline subsets (such as
``tests/unit_tests/robots/<name>``) run without ``nono``.

Install ``infra-unit_cpu`` (which includes CPU PyTorch required by model-server unit tests) and run pytest:

.. code-block:: bash

   ./rpent-install.sh install infra-unit_cpu --venv .venv-unit-cpu
   .venv-unit-cpu/bin/python -m pytest tests/unit_tests -v
   # Replace <name> with a robot directory under robots/ (for example: libero, robocasa).
   .venv-unit-cpu/bin/python -m pytest tests/unit_tests/robots/<name> -v

Run the repository layout and component manifest checks without activating a virtualenv:

.. code-block:: bash

   ./tests/tooling/run.sh layout
   ./rpent-install.sh check --all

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

Test Layers and Ownership
-------------------------

RPent organizes checks into three layers by their runtime dependencies so each suite stays in its owning directory and entry point:

.. list-table::
   :header-rows: 1
   :widths: 24 28 48

   * - Layer
     - Location / entry point
     - Scope
   * - **Static checks**
     - ``static`` CI job / ``pre-commit``
     - Whole-repo checks: repository layout (``./tests/tooling/run.sh layout``), manifest validation (``./rpent-install.sh check --all``), import boundaries, formatting, and docs lint. Do not duplicate whole-repo static scans inside pytest.
   * - **CPU unit tests**
     - ``tests/unit_tests/{rpent,robots,components,tooling}/``
     - Offline CPU coverage of public APIs, CLI and config parsing, protocol serialization, state machines, coordinate/data transforms, local RPC/MCP communication, daemon lifecycle, and ``tests/tooling/`` helper logic tested on synthetic fixtures (layout rules, CI target selection, and ``gpu_slots.py`` locking). Runs without silent skips in CI and uses lightweight fakes or local loopback servers only at external I/O, model, or hardware boundaries.
   * - **End-to-end and heavy-dependency tests**
     - ``tests/e2e_tests/``
     - Integration tests that require real ``rlinf``, ``harbor``, simulators, model weights, or GPUs. Declarative GPU suites live in ``suites/*.toml`` (run via ``run_gpu_suite.sh``); standalone heavy-dependency pytest modules (such as ``tests/e2e_tests/efe/test_harbor.py``) run directly with ``pytest`` inside a virtual environment that installs the target component and ``infra-dev``.

Agent skill scripts under ``.agents/skills/`` keep their own tests in ``.agents/skills/tests/`` (executed in the ``static`` CI job) rather than ``tests/unit_tests/``.

.. dropdown:: Unit Test Guidelines and Common Anti-Patterns

   1. **Zero silent skips in CI**:

      - Do not use ``pytest.importorskip`` in ``tests/unit_tests/`` for packages absent from ``infra-unit_cpu`` (such as ``rlinf``, ``harbor``, or ``i2rt``). Move tests that require those packages to ``tests/e2e_tests/`` or a dedicated CI workflow that installs the dependency.
      - Do not call ``pytest.skip(...)`` conditionally inside a parametrized test; narrow the parametrization or split the test instead.

   2. **Do not forge upstream modules**:

      - Do not copy upstream field lists (for example ``rlinf`` dataclasses) into test fixtures to build fake modules and assert that RPent config keys match them. Such tests stay green when upstream changes and only add maintenance overhead.
      - If a production module cannot be imported on CPU because it subclasses an external base class with heavy dependencies, extract pure logic or inject the dependency instead of adding ``sys.modules`` import shims. Existing simulator subclasses that rely on minimal base-class shims are legacy migration debt.

   3. **Test public interfaces, not private internals**:

      - Prefer real objects, ``tmp_path``, local loopback servers, ``TestModel`` / ``FunctionModel``, and fakes implementing the public interface.
      - Construct objects through their public initializer or factory rather than bypassing ``__init__`` with ``cls.__new__(cls)`` to attach private ``._*`` attributes. Legacy tests awaiting constructor decoupling are exempt until refactored.
      - Do not intercept internal steps with ``monkeypatch`` and custom exceptions to assert internal call order.
      - More than **3** ``monkeypatch.setattr`` calls in one test is a signal to improve dependency injection in production code.

   4. **Test behavior, not copied constants**:

      - Do not mirror source constant sets or default timeout dicts with ``==`` checks; verify that defaults take effect and explicit arguments override them.
      - For outputs with dynamic fields (timestamps, IDs, paths), assert the relevant fields directly instead of popping dynamic keys before full-dict equality.

   5. **Test prompt structure, not prose**:

      - Prompt unit tests should check template rendering (no unresolved placeholders) and feature toggles (expected tool names or sections included/excluded), not sentence-by-sentence substring assertions on natural-language prose.

   6. **Share cross-robot checks and keep files focused**:

      - Put checks shared across all robots (discovery, CLI ``--help``, tool schemas, base config validation) once in parametrized tests under ``tests/unit_tests/robots/``. Keep ``tests/unit_tests/robots/<name>/`` focused on robot-specific logic.
      - Aim for **under 400 lines** per test file.

Tests Required for a New Robot or Model
---------------------------------------

Adding a Robot or Simulator
~~~~~~~~~~~~~~~~~~~~~~~~~~~

When adding a robot under ``robots/<name>/`` (and an optional simulator under ``components/sim/<name>/``):

1. **Offline CPU unit tests** under ``tests/unit_tests/robots/<name>/``:

   - Verify robot registration, CLI flags, configuration parsing, prompts, and tool schemas.
   - Verify CLI execution, local RPC communication, and child-process cleanup using lightweight local test servers instead of real simulators or models.
   - Run ``./tests/tooling/run.sh layout``, ``./rpent-install.sh check --all``, and ``pytest tests/unit_tests/rpent/install/test_catalog.py`` to verify import boundaries, ``component.toml`` manifests, and component dependency conflicts.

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
      * - ``components/sim/<name>/``
        - ``tests/unit_tests/components/sim/<name>/`` (or ``tests/unit_tests/robots/<name>/`` when coupled to a single robot)
      * - ``components/tools/<name>/``
        - ``tests/unit_tests/components/tools/<name>/``
      * - ``tests/tooling/``
        - ``tests/unit_tests/tooling/``
      * - ``component.toml`` install manifests
        - Validated by ``./tests/tooling/run.sh layout``, ``./rpent-install.sh check --all``, and pairwise conflict checks in ``tests/unit_tests/rpent/install/test_catalog.py``

   Conventions:

   - Keep test helper classes and setup code inside the test file that uses them; move shared setup helpers to ``conftest.py`` only when multiple test files reuse them.
   - Name test files after the module or behavior they verify: ``test_<module>.py`` by default, ``*_loopback.py`` for local socket or HTTP communication, and ``*_lifecycle.py`` for startup and cleanup. Avoid history-based names such as ``test_review_regressions.py``.
   - Keep installer and checked-in manifest checks together under ``tests/unit_tests/rpent/install/``.

.. dropdown:: Simulator CI Selection and Scheduling Internals

   GitHub runs CPU unit tests on every push and pull request, reporting line
   coverage in the test logs. **Simulator CI** validates installation and GPU
   suites under the following rules:

   - **Trigger and approval**: Simulator CI first determines which install and
     GPU eval jobs the changed files affect (using the base branch's
     ``tests/tooling/ci_targets.py`` on PRs), then applies:

     - Changes affecting no install or GPU eval job pass without ``run-ci``
       (CPU unit tests still run).
     - Pushes to ``main`` run directly.
     - Same-repository PRs and fork PRs from repository collaborators
       (``OWNER``, ``MEMBER``, or ``COLLABORATOR``) must be ready for review
       and carry ``run-ci``; once labeled, later pushes by that author rerun
       automatically.
     - Ready-for-review external fork PRs start as soon as a maintainer adds
       ``run-ci``. Later pushes pause in the ``gpu-ci-approval`` environment
       until a maintainer approves the run from the Actions tab; ``run-ci``
       stays attached and does not need to be re-applied.
   - **Split install and eval**: Splits work into per-component ``install`` jobs
     (0 GPU slots; concurrency-limited via ``gpu_slots.py --kind install``) and
     per-case ``eval`` jobs (``<suite>:<case>``), allocating one or more GPU slots
     through the host-local ``flock`` pool in ``tests/tooling/gpu_slots.py``.
   - **Cached environment reuse**: Changes to installer code, packaging, or
     ``component.toml`` manifests run clean ``install`` jobs before ``eval``.
     Runtime-only code changes skip ``install`` and run ``eval`` against
     content-hashed cached virtual environments.
   - **Path-based selection**: RLDX runtime changes run only ``robocasa:rldx``,
     shared runtime changes run all eval cases, and docs-only or unit-test-only
     changes select no install or GPU eval jobs.

   Each selected GPU suite runs a bounded tool-coverage check (not native task
   success or environment ``terminated`` / evaluator pass), exercising every
   advertised tool one at a time through the public CLI and ending by calling
   ``finish``.
