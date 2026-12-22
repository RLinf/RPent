安装
====

在 RPent 源码目录中为机器人、仿真环境或独立模型服务安装隔离的虚拟环境，并检查依赖是否可用。若需包含资产下载与模型权重的首次 LIBERO-PRO 运行流程，请先阅读 :doc:`quickstart`。

环境要求
--------

- Linux ``x86_64`` 与 `uv <https://docs.astral.sh/uv/getting-started/installation/>`_。
- Python 3.10–3.12。``rpent install`` 会自动选择所选组件共同支持的最新 Python 版本，并由 ``uv`` 准备对应解释器。
- 与所选组件 PyTorch 构建兼容的 NVIDIA GPU 与驱动。

安装环境
--------

克隆仓库后，先在机器人虚拟环境外部安装零依赖的 ``rpent`` CLI 启动器（只需装一次，即可在任意 ``.venv-*`` 创建前直接使用 ``rpent`` 命令）：

.. code-block:: bash

   git clone https://github.com/RLinf/RPent rpent && cd rpent
   uv tool install --offline ./cli
   rpent install --robot libero --venv .venv-libero && source .venv-libero/bin/activate

``uv tool install --offline ./cli`` 使用仓内 PEP 517 构建后端和本机 Python ``>=3.10`` **无需联网**\ 安装启动器本身。若本机尚无 Python ``>=3.10``，请先执行 ``uv python install 3.12``\ （国内网络请先设置 ``UV_PYTHON_INSTALL_MIRROR``，因为 ``--use-mirror`` 仅在启动器安装后的 ``rpent install`` / ``check --resolve`` 阶段生效）。若当前 Python 缺少安装器依赖（``packaging``，或 Python 3.10 下的 ``tomli``），``rpent`` 会自动通过 ``uv run`` 引导安装器（设置 ``UV_OFFLINE=1`` 可让内层 ``uv run`` 仅使用本地缓存）。仅在 ``cli/`` 本身变更时才需要重新安装。若不想将 ``rpent`` 安装到 ``PATH``，可直接免安装调用 ``uvx --offline --from ./cli rpent ...``。运行任务时也可免手动激活，直接传入 ``rpent run --venv .venv-libero --robot libero ...``。

常用安装选项：

- **组合安装**：可组合多个可重复的正交参数（``--robot``、``--sim``、``--model``、``--tool``、``--infra``）共用同一环境（例如 ``--model openpi --infra rlinf`` 用于独立 Pi0.5 VLA 主机，``--robot libero --infra dev`` 用于开发测试）。
- **指定 Python 版本**：传入 ``--python <版本>``\ （如 ``3.11``）选择目标组件支持的 Python 版本。
- **预览依赖**：加上 ``--dry-run`` 只输出解析后的依赖清单，不执行安装。
- **指定源码目录**：在 ``install``、``list``、``check`` 或 ``doctor`` 后传入 ``--root <目录>`` 操作指定源码检出（在源码检出外运行时，也可设置 ``RPENT_REPO_ROOT`` 作为回退路径）。

镜像与 CUDA PyTorch 后端
~~~~~~~~~~~~~~~~~~~~~~~~

加上 ``--use-mirror`` 可自动将 PyPI、Python 解释器下载与 GitHub 克隆切换至国内镜像，且不修改 ``~/.gitconfig``\ （可设置 ``GITHUB_PREFIX`` 替换默认的 ``https://gh-proxy.com/`` 代理）。传入 ``--torch-backend`` 可选择 PyTorch 构建后端（``auto``、``cpu``、``cu124``、``cu126``、``cu128``）：

.. code-block:: bash

   rpent install --robot libero --venv .venv-libero \
     --use-mirror --torch-backend cu126

如需自定义 PyPI 镜像，可传入 ``--index-url https://pypi.tuna.tsinghua.edu.cn/simple``，或在安装前设置 ``UV_DEFAULT_INDEX`` / ``UV_INDEX_URL``\ （两者同时设置时，与 ``uv`` 行为一致，``UV_INDEX_URL`` 优先于 ``UV_DEFAULT_INDEX``）。同时传入 ``--use-mirror`` 与 ``--index-url`` 时，PyPI 使用显式指定的 ``--index-url``，Python 下载与 GitHub 克隆仍走国内镜像。注意：``rpent check --use-mirror`` 需配合 ``--resolve`` 使用。PyTorch 后端也可通过 ``UV_TORCH_BACKEND`` 配置。

常用环境
--------

安装 ``robot-*`` 组件时，会自动将规划器依赖、工具、仿真环境和所需模型服务装入同一个虚拟环境。各平台的系统前置依赖和资源下载见对应指南。

.. list-table::
   :header-rows: 1
   :widths: 20 46 34

   * - 环境
     - 安装命令
     - Python 与对应指南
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
   * - EFE（宿主机调试）
     - ``rpent install --robot efe --venv .venv-efe``
     - 3.12 · :doc:`../simulators/efe`\ （Harbor Trial 使用 ``$EFE_ROOT/.venv``）
   * - 单臂 Franka
     - ``rpent install --robot franka --venv .venv-franka-real``
     - 3.12 · :doc:`../real_world_robots/franka`
   * - 双臂 Franka
     - ``rpent install --robot dual_franka --venv .venv-dual-franka-real``
     - 3.12 · :doc:`../real_world_robots/dual_franka`
   * - YAM（控制机）
     - ``rpent install --robot yam --venv .venv-yam-real``
     - 3.11 · :doc:`../real_world_robots/yam`

.. dropdown:: 独立模型服务与开发环境

   .. list-table::
      :header-rows: 1
      :widths: 20 46 34

      * - 环境
        - 安装命令
        - Python 与对应指南
      * - 独立 Pi0.5 VLA 服务
        - ``rpent install --model openpi --infra rlinf --venv .venv-openpi``
        - 3.12 · :doc:`../guides/advanced_deployment`
      * - 独立 Molmo 服务
        - ``rpent install --model molmo --venv .venv-molmo``
        - 3.12 · :doc:`../guides/flash`
      * - 最小核心环境
        - ``rpent install --infra minimal --venv .venv-minimal``
        - 3.12 · CLI 与机器人发现检查
      * - 开发工具
        - ``rpent install --infra dev --venv .venv-dev``
        - 3.12 · Lint 与测试工具
      * - 完整单元测试套件
        - ``rpent install --infra unit_cpu --venv .venv-unit-cpu``
        - 3.12 · 额外包含 CPU Torch

   在 ``rpent list`` 中标注 ``[external runtime]``\ （``component.toml`` 中 ``external_runtime = true``）的模型组件只安装 RPent RPC 适配层，模型服务和权重需部署在独立环境中，再通过 ``--am-endpoint`` 传入服务地址（见 :doc:`../guides/advanced_deployment`）。``rpent list`` 会按类别显示组件标准 ID、选择器提示（例如 ``(--robot libero)``）、依赖项以及 ``[external runtime]`` 图例说明。

环境检查
--------

运行 ``doctor`` 检查已安装的虚拟环境是否与清单一致、依赖是否完整以及各组件能否正常导入：

.. code-block:: bash

   rpent doctor --venv .venv-libero

.. dropdown:: 诊断输出说明与 ``--fingerprint``

   传入 ``--fingerprint`` 只打印环境中记录的安装元数据 JSON 与哈希，不执行检查：

   .. code-block:: bash

      rpent doctor --venv .venv-libero --fingerprint

   健康环境会在目标组件、清单配置、已安装包集合、``uv pip check`` 与各组件导入检查上均输出 ``ok``：

   .. code-block:: text

      ok   targets: robot-libero
      ok   installed at: 2026-11-28T00:00:00Z
      ok   installation inputs unchanged
      ok   python: 3.12.11
      ok   platform: linux-x86_64
      ok   installed package set matches the fingerprint
      ok   uv pip check
      ok   probe robot-libero: import robots.libero

   如果在环境中额外安装了其他包（例如 ``modelscope`` 或自定义 CUDA 版本的 PyTorch），只要 ``uv pip check`` 与全部组件导入检查均通过，``doctor`` 只输出 ``warn`` 提示，不会判定失败。

   如果 CI 或脚本在 ``install`` 后直接运行 ``rpent doctor``，可在 ``install`` 时加上 ``--no-probe`` 跳过末尾的组件导入检查，避免重复检查。

.. dropdown:: 从旧版 ``pyproject.toml`` Extras 迁移

   原有的各机器人 extras（``uv pip install -e ".[...]"``）已统一由 ``rpent install`` 组件替代：

   .. list-table::
      :header-rows: 1
      :widths: 36 64

      * - 旧 extra
        - 当前命令
      * - ``.[libero]``、``.[libero-pro]``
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

.. dropdown:: 环境复用、额外安装包与 Wheel 范围

   - **默认路径**：省略 ``--venv`` 时，环境创建在源码目录的 ``.rpent/venvs/<排序去重后的组件名以 + 连接>`` 下。
   - **复用与额外安装包**：对相同组件集合重复执行 ``install`` 会在原环境中原地更新依赖，并保留用户额外安装的包（如 ``modelscope``、``pre-commit`` 或可编辑安装的 RLinf）。需要彻底重建时传入 ``--force``；若重建失败，原有环境会被恢复。
   - **外部管理的虚拟环境**：``rpent install`` 不会覆盖非空普通目录；若已有虚拟环境中除 Python 基线包（``pip``、``setuptools``、``wheel``）外还装有其他包，未传 ``--force`` 时会拒绝写入。若环境由外部工具维护，只运行服务的主机（如 :doc:`../real_world_robots/yam` 中的推理机）请执行 ``uv pip install -e .``；还需运行 ``rpent`` CLI 的环境（如 :doc:`../simulators/efe` 中的 Harbor）请执行 ``uv pip install -e ".[planner]"``。
   - **PyPI wheel 与源码目录**：``pip install rpent`` 只包含核心运行时（``rpent[planner]`` 额外包含规划器适配器与 Dashboard），不含机器人集成与仿真/模型组件。运行机器人请在源码目录中通过 ``rpent install`` 创建环境。

开发者用于校验组件清单的命令（``list``、``check --all``、``--resolve``）见 :doc:`../development/testing`。

常见问题（FAQ）
---------------

装完后 CUDA 不可用或服务直接退出
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``model-sam3``、``model-rldx``、``robot-robocasa`` 等组件未锁定 PyTorch 的 CUDA 版本。省略 ``--torch-backend`` 时，可能默认拉取 CUDA 13.x 构建，在旧驱动（如 NVIDIA 550）上无法启用 GPU。先运行 ``nvidia-smi`` 查看驱动支持的 CUDA 版本，再显式指定对应后端（如 ``--torch-backend cu126`` 或 ``UV_TORCH_BACKEND=cu126``）。

配置路径后 LIBERO / LIBERO-PRO 仍报找不到资源
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

开启 ``UV_LINK_MODE=symlink`` 时，环境里的 ``rpent-liberopro`` 和 ``rpent-libero`` 只是指向只读 ``uv`` 缓存的软链接，运行时按相对路径找资源会落进缓存目录导致报错。可改用复制模式重建环境，或从 ``uv pip freeze`` 取出对应包的依赖行并单独以复制模式重装：

.. code-block:: bash

   # 方式一：以 copy 模式重建环境
   UV_LINK_MODE=copy rpent install --robot libero --venv .venv-libero --force

   # 方式二：仅将对应包以 copy 模式写入虚拟环境
   uv pip install --link-mode copy --reinstall-package <包名> --no-deps "<依赖行>"

安装很慢、拉取 GitHub 卡住或并发锁超时
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **共用缓存变慢**：多人或多任务共享同一个 ``uv`` 缓存目录时，请保持使用同一个 PyPI 镜像源；随意切换镜像源会错失缓存，重新下载大体积依赖包。
- **并发安装超时**：同一个 Python 版本的多个安装任务同时写入共享缓存容易抢锁超时，建议顺序安装，并适当调大 ``UV_LOCK_TIMEOUT``\ （如 ``UV_LOCK_TIMEOUT=1200``）。
- **拉取 GitHub 很慢**：加上 ``--use-mirror`` 即可走国内镜像加速（见上文）。如需替换为自定义 GitHub 代理，设置 ``GITHUB_PREFIX``：

  .. code-block:: bash

     GITHUB_PREFIX=https://<你的-github-代理>/ \
     rpent install --robot libero --venv .venv-libero --use-mirror
