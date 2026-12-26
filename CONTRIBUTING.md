# Contributing to RPent

[简体中文](CONTRIBUTING_zh.md)

Thank you for your interest in RPent!

RPent welcomes contributions from the community. Bug reports, fixes, tests,
documentation improvements, performance work, and new planner, robot, or tool
integrations all help the project grow.

For integration work, start with the existing guides for
[custom planners](docs/source-en/rst_source/development/add_planner.rst),
[new robots](docs/source-en/rst_source/development/add_robot.rst),
[new action models](docs/source-en/rst_source/development/add_action_model.rst), and
[new primitives](docs/source-en/rst_source/development/add_primitive.rst).

## 1. Contribution workflow

### Step 1. Fork the repository and create a branch

1. Fork [RLinf/RPent](https://github.com/RLinf/RPent) on GitHub.
2. Clone your fork and add the main repository as `upstream`:

   ```bash
   git clone https://github.com/<your-username>/RPent.git
   cd RPent
   git remote add upstream https://github.com/RLinf/RPent.git
   ```

3. Create a topic branch from the latest `main`:

   ```bash
   git fetch upstream
   git checkout -b feat/<short-description> upstream/main
   ```

Use a branch name that reflects the change, such as
`feat/new-planner`, `fix/tool-cancellation`, `test/cli-contract`, or
`docs/robotwin-setup`.

### Step 2. Set up the development environment

```bash
# Create and activate the development environment.
./rpent-install.sh install infra-dev --venv .venv-dev
source .venv-dev/bin/activate

# Install and enable the repository hooks.
uv pip install pre-commit==4.6.2
pre-commit install

# For robot work, install that robot into its own virtualenv together with the
# test tools (uncomment the one you need). Components with different pins cannot
# share a virtualenv.
# ./rpent-install.sh install robot-libero infra-dev --venv .venv-libero-dev  # LIBERO
# ./rpent-install.sh install robot-robocasa infra-dev --venv .venv-robocasa-dev
# ./rpent-install.sh install robot-robotwin infra-dev --venv .venv-robotwin-dev
```

The three robot commands are alternatives: install only the robot relevant to
the change. Its environment replaces `.venv-dev` for that robot's code and
tests, so activate it with `source .venv-<robot>-dev/bin/activate` before
running them. The `-dev` suffix keeps this environment apart from the
robot-only environment the installation guide builds under the same robot name;
the two hold different component sets, and `rpent-install` refuses to install
one into the other's directory. See the
[installation guide](docs/source-en/rst_source/get_started/installation.rst) for
environment-specific setup.

### Step 3. Develop

Follow these conventions while developing:

- **Keep the change focused.** A feature, an unrelated refactor, and
  repository-wide cleanup should normally be separate pull requests.
- **Keep code in the appropriate module.** Reuse existing implementations
  where possible. Put integration code for a specific robot in its
  `robots/<name>/` directory, a simulator service in
  `components/sim/<name>/`, and model services in `components/models/<name>/`.
  Place shared functionality in common modules with matching responsibilities.
  Infrastructure components that install packages without owning code live in
  `components/infra/<name>/`, which holds their `component.toml` and no code
  (dependency-only variants of an existing robot or simulator, such as
  `robots/libero_plus/` and `components/sim/libero_plus/`, may also be
  manifest-only).
- **Check responsibilities and impact when changing shared modules, classes,
  or methods.** Keep changes within their existing responsibilities and use
  existing extension points where they fit. Keep robot-specific policy and
  higher-layer dependencies out of lower-level common components. Check
  affected callers, subclasses, and backends, including those that do not use
  the new feature. Review behavior, state, and lifecycle changes even when
  signatures stay the same. Base shared changes on common needs, not feature
  size.
- **Import optional dependencies only where they are used.** For example,
  import `robosuite` inside the RoboCasa code that needs it, not at module
  import time. This keeps `import rpent`, robot discovery, and CLI help usable
  without every simulator installed. Put integration-only dependencies in the
  component's own `dependencies` list.
- **Keep existing interfaces and behavior compatible.** When changing APIs,
  CLI options, configuration, or stored data formats, check that existing
  callers and data still work. Check changes to parameter meanings, defaults,
  and execution behavior even when names and types stay the same. If existing
  usage must change, explain the impact and how to adapt, and update affected
  callers, tests, and documentation.
- **Write tests with the change.** New behavior and bug fixes should include
  tests. Refactors should keep existing tests passing; if behavior changes,
  update the tests and explain why. Unit tests must run offline on an ordinary
  CPU machine; use fakes when model or service output is needed. Installer
  units use synthetic manifests under `tests/unit_tests/rpent/install/`;
  contracts over the checked-in components and their dependencies belong in
  `tests/unit_tests/installs/`. Repository layout and import-boundary checks
  live in `tests/tooling/`, with their tests under `tests/unit_tests/tooling/`.
- **Follow the project style.** Pre-commit handles Ruff formatting and linting.
  Public Python APIs should have type hints and Google-style docstrings, and
  runtime messages should use the project logger rather than `print`.

### Step 4. Run checks and update documentation

For test setup and GPU suites, see [Testing and CI](docs/source-en/rst_source/development/testing.rst). Before opening a pull request, run the same required checks as CI:

```bash
# Format and lint the complete repository.
pre-commit run --all-files

# Verify repository layout, import boundaries, and component manifests.
./tests/tooling/run.sh layout
./rpent-install.sh check --all

# Run all unit tests in the infra-unit_cpu environment.
./rpent-install.sh install infra-unit_cpu --venv .venv-unit-cpu
.venv-unit-cpu/bin/python -m pytest tests/unit_tests -v

# Check all documentation pages and build EN/ZH Sphinx docs with warnings as errors.
find docs/source-en docs/source-zh -name '*.rst' -exec python3 .agents/skills/docs/check.py --all-lines {} +
python3 .agents/skills/docs/check.py --no-build

# Run a focused test while developing.
pytest tests/unit_tests/rpent/cli/test_main_contracts.py -k xxx -x
```

If a check fails or modifies files, review the changes and run it again.

Update documentation alongside user-visible changes:

- follow the [documentation style guide](docs/STYLE_GUIDE.md);
- keep `docs/source-en/` and `docs/source-zh/` aligned when both cover the
  feature;
- update docstrings and examples for public APIs;
- update the README when installation, quick-start, or advertised features
  change.

### Step 5. Commit and open a pull request

Commit messages follow
[Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>(<optional-scope>): <description>
```

Common types include:

- `feat`: user-visible functionality;
- `fix`: a bug fix;
- `docs`: documentation only;
- `test`: tests only;
- `ci`: CI or workflow changes;
- `refactor`: code restructuring without a behavior change;
- `perf`: a performance improvement;
- `style`: formatting without a semantic change;
- `build`: packaging or build changes;
- `chore`: maintenance work.

Examples:

```text
feat(planner): add an example provider adapter
fix(toolkit): retain the original handler error
test(cli): cover an offline planner run
docs(robotwin): clarify runtime setup
```

Pull request titles are checked by CI (`.github/workflows/pr-title.yml`) and
must follow these rules:

- use `<type>(<optional-scope>): <description>`, with an optional `!` before
  `:` for breaking changes;
- keep scope names lowercase and separate multiple components with commas
  (for example, `tools,utils`);
- write the description after `: ` in plain ASCII, at most 72 characters;
- start the description with a lowercase letter (`a-z`), use the imperative
  mood (`add`, not `added` or `adds`), and omit a trailing period.

Push the branch to your fork and open a pull request against
`RLinf/RPent:main`. A helpful pull request description includes:

- the problem and why the change is needed;
- a concise summary of the implementation;
- a linked issue when one exists (`Fixes #123` or `Refs #123`);
- compatibility changes, migrations, new dependencies, and runtime impact;
- the exact automated checks that were run;
- any manual GPU, simulator, service, or robot verification.

Review the complete diff yourself before marking the pull request ready for
review.

## 2. Project red lines

- Do not weaken or delete a failing test merely to make CI pass.
- Do not commit credentials, logs, checkpoints, downloaded assets, or generated
  results.
- Do not make required CI depend on network access, model services, simulators,
  or robot hardware.

## 3. Responsible use of AI

AI coding tools are welcome, but the contributor remains the author of the
change and is responsible for everything submitted.

- Read and understand the complete diff before publishing it.
- Run the code and the relevant tests yourself.
- Remove generated code, comments, or abstractions that do not belong in the
  project.
- Keep AI-assisted pull requests focused and reviewable rather than submitting
  a large unreviewed change.
- Be prepared to explain the design and implementation during review.

AI-assisted code follows the same compatibility, documentation, testing, and
quality requirements as any other contribution.

## 4. Getting help

If you need help or have a question:

- report bugs through [Issues](https://github.com/RLinf/RPent/issues);
- contact the maintainers through the WeChat group linked in the
  [README](README.md).

Thank you for helping make RPent more reliable and useful.
