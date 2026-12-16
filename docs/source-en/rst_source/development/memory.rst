Memory Design
=============

Embodied agents need to persist reusable lessons and action recipes across runs
without letting evaluation runs mutate shared corpora. RPent solves this with
``MemoryManager`` (``rpent/memory/manager.py``), which organizes each robot's
experience files, enforces read/write permissions, and merges exploration
drafts. For user-facing CLI commands and Hugging Face cache setup, see
:doc:`../guides/memory`.

Directory Layout and Layers
---------------------------

Published Hugging Face corpora and local evaluation directories share one
layout (default local root: ``memory/<robot>/``; override with ``--memory-dir``):

.. code-block:: text

   <memory-root>/
   ├── MEMORY.md
   ├── global/
   ├── task-family/
   ├── task-specific/
   │   ├── <cell>.json
   │   ├── <cell>_recipe.jsonl
   │   └── <task_key>.md
   └── _internal/inbox/<cell>/

Each robot populates the layers it uses:

.. list-table::
   :header-rows: 1
   :widths: 26 44 30

   * - Layer
     - Stored content
     - Reuse scope
   * - Global (``global/``)
     - Cross-task rules and recurring failure patterns
     - All tasks
   * - Task-family (``task-family/``)
     - Strategies and precautions validated within a task family
     - Similar tasks and variants
   * - Task-specific (``task-specific/``)
     - Execution audits, recipes, and notes from a single task
     - Current task only

``MEMORY.md`` is an optional index over ``global/`` and ``task-family/`` rather
than a separate layer. RoboCasa's published HF corpus uses
``global/GLOBAL_MEMORY.md``, whereas local corpora may contain multiple
``global/*.md`` files.

Access Permissions
------------------

Each toolkit builds a ``MemoryManager`` from ``RunConfig`` when memory is
enabled:

- **Evaluation**: read-only access scoped to the active robot's corpus.
  Planners consult notes on demand; robot actions do not require reading every
  file upfront.
- **Exploration**: read access plus write access restricted to the current
  cell's draft directory (``_internal/inbox/<cell>/``).
- **Robot-specific invariants**: LIBERO local evaluation verifies that a corpus
  exists; RoboCasa requires its global memory file and requires paired task
  JSON and recipe files to be either both present or both absent.

.. dropdown:: Migrating Older Memory Directories

   Current directory names are ``task-specific/`` and ``task-family/`` (family
   notes carry ``scope: task-family`` with filenames such as
   ``task-family_libero10_task_t2.md``; their benchmark ``suite`` field is
   unchanged). When upgrading RPent, download the updated HF corpus into a
   fresh directory and update links/indexes in local notes. Unmigrated legacy
   directories raise an error rather than failing silently, and memory tools do
   not expose obsolete cached paths.

Exploration and Merging
-----------------------

During exploration (``--explore``), RPent records step states and tool calls
and produces provenance-tagged experience drafts under
``_internal/inbox/<cell>/``. Once the runner obtains the environment or
operator verdict, it calls ``MemoryManager.merge_memory`` to publish accepted
drafts and refresh the index (task audits and action recipes have separate
publication gates).

- **Simulators**: merge automatically by default; pass
  ``--no-auto-merge-memory`` to keep drafts for manual review.
- **Real robots**: Dual-Arm Franka disables automatic merging by default and
  relies on operator verdicts.
- **Manual merge & validation**: ``rpent-memory merge --solved`` trusts a
  caller-supplied success flag—use it only after confirming the real task
  outcome. ``rpent-memory validate`` checks directory and file structure, not
  task success.

Synchronization and Contributions
---------------------------------

The ``hf`` profile synchronizes published corpora from the
``RLinf/RPent-memory`` Hugging Face dataset (LIBERO uses model-specific roots;
other robots use ``<robot>/``). Offline runs require a complete cache for the
selected version and revision (see :doc:`../guides/memory`).

Maintainers review and publish public memory. To contribute notes, open an
RPent issue with the memory files, code and model versions, task arguments, and
success evidence; RPent has no automatic memory-upload command.
