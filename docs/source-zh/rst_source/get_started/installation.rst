安装
====

在 RPent 源码目录中为机器人、仿真环境或独立模型服务安装隔离的虚拟环境，并检查依赖是否可用。若需包含资源下载与模型权重的首次 LIBERO-PRO 运行流程，见 :doc:`quickstart`。

环境要求
--------

- Linux ``x86_64`` 与 `uv <https://docs.astral.sh/uv/getting-started/installation/>`_。
- Python 3.10–3.12。``rpent install`` 会选择目标组件共同支持的最新小版本，并由 ``uv`` 自动安装。
- 兼容所选组件 PyTorch 构建的 NVIDIA GPU 及驱动（仅运行 CPU 版 MetaWorld 或开发工具环境时无需 GPU）。

安装环境
--------

克隆仓库，安装一次 ``rpent`` 启动器，再安装目标机器人环境：

.. code-block:: bash

   git clone https://github.com/RLinf/RPent rpent && cd rpent
   uv tool install ./cli
   rpent install --robot libero

默认情况下，``rpent install`` 会将单机器人虚拟环境创建在 ``.rpent/venvs/robot-<名称>``\ （组合安装多个组件时为 ``.rpent/venvs/<组件名以 + 连接>``）。运行 ``rpent run --robot <名称>`` 时会自动选用该环境，无需手动激活。

如需安装到自定义路径，传入 ``--venv <目录>``\ （例如 ``rpent install --robot libero --venv .venv-libero``），之后激活该环境（``source .venv-libero/bin/activate``）或在 ``rpent run`` 中传入 ``--venv .venv-libero`` 即可。

.. note::

   未安装 ``rpent`` 启动器时，可用 ``bash requirements/install.sh`` 执行相同的 ``install``、``list``、``check`` 和 ``doctor`` 命令（例如 ``bash requirements/install.sh install --robot libero``）。

常用安装选项：

- **组合安装**：可重复传入组件参数（``--robot``、``--sim``、``--model``、``--tool``、``--infra``），把多个组件装进同一环境（例如 ``--model openpi --infra rlinf`` 用于独立 Pi0.5 VLA 主机，``--robot libero --infra dev`` 用于开发测试）。
- **指定 Python 版本**：传入 ``--python <版本>``\ （如 ``3.11``）指定目标组件支持的 Python 版本。
- **预览依赖**：加上 ``--dry-run`` 只输出解析后的依赖清单，不执行安装。

镜像与 CUDA PyTorch 后端
~~~~~~~~~~~~~~~~~~~~~~~~

加上 ``--use-mirror`` 可自动将 PyPI、Python 解释器下载与 GitHub 克隆切到国内镜像，且不修改 ``~/.gitconfig``。传入 ``--torch-backend`` 可选择 PyTorch 构建后端（``auto``、``cpu``、``cu124``、``cu126``、``cu128``）：

.. code-block:: bash

   rpent install --robot libero --use-mirror --torch-backend cu126

如需自定义 PyPI 镜像，可传入 ``--index-url https://pypi.tuna.tsinghua.edu.cn/simple``，或在安装前设置 ``UV_DEFAULT_INDEX`` / ``UV_INDEX_URL``；PyTorch 后端也可通过 ``UV_TORCH_BACKEND`` 配置。

常用环境
--------

用 ``--robot`` 安装机器人环境时，会自动把规划器依赖、工具、仿真环境和所需模型服务装进同一个虚拟环境。各平台的系统前置依赖和资源下载见对应指南。

.. list-table::
   :header-rows: 1
   :widths: 20 46 34

   * - 环境
     - 安装命令
     - Python 与对应指南
   * - LIBERO / LIBERO-PRO
     - ``rpent install --robot libero``
     - 3.12 · :doc:`../simulators/libero`
   * - LIBERO-plus
     - ``rpent install --robot libero_plus --venv .venv-libero-plus``
     - 3.12 · :doc:`../simulators/libero`\ （运行时传入 ``--venv .venv-libero-plus --robot libero --libero-type plus``）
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
   * - EFE（宿主机调试）
     - ``rpent install --robot efe``
     - 3.12 · :doc:`../simulators/efe`\ （Harbor Trial 使用 ``$EFE_ROOT/.venv``）
   * - 单臂 Franka
     - ``rpent install --robot franka``
     - 3.12 · :doc:`../real_world_robots/franka`
   * - 双臂 Franka
     - ``rpent install --robot dual_franka``
     - 3.12 · :doc:`../real_world_robots/dual_franka`
   * - YAM（控制机）
     - ``rpent install --robot yam``
     - 3.11 · :doc:`../real_world_robots/yam`

.. dropdown:: 独立模型服务、工具与开发环境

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
      * - 离线建图
        - ``./rpent-install.sh install tool-mapping --venv .venv-mapping``
        - 3.12 · :doc:`../guides/mapping`
      * - LingBot-Depth
        - ``./rpent-install.sh install tool-mapping_lingbot --venv .venv-mapping-lingbot``
        - 3.12 · :ref:`优化深度图 <mapping-lingbot-depth>`
      * - 最小核心环境
        - ``rpent install --infra minimal --venv .venv-minimal``
        - 3.12 · CLI 与机器人发现检查
      * - 开发工具
        - ``rpent install --infra dev --venv .venv-dev``
        - 3.12 · Lint 与测试工具
      * - 完整单元测试套件
        - ``rpent install --infra unit_cpu --venv .venv-unit-cpu``
        - 3.12 · 额外包含用于 CI 测试的 CPU Torch

   在 ``rpent list`` 中标注 ``[external runtime]`` 的模型组件只安装 RPent RPC 适配层，模型服务和权重需部署在独立环境中。

环境检查
--------

运行 ``rpent doctor`` 检查已安装的虚拟环境是否与清单一致、依赖是否完整，以及各组件能否正常导入。检查仓库默认环境（含包含该机器人的组合环境）传入 ``--robot <名称>``，检查自定义路径传入 ``--venv <目录>``：

.. code-block:: bash

   rpent doctor --robot libero
   rpent doctor --venv .venv-libero

.. dropdown:: 诊断输出说明与 ``--fingerprint``

   传入 ``--fingerprint`` 只打印环境中记录的 ``rpent-install.json`` 元数据与哈希，不执行检查：

   .. code-block:: bash

      rpent doctor --venv .venv-libero --fingerprint

   环境正常时，目标组件、清单配置、已安装包集合、``uv pip check`` 与各组件导入检查均输出 ``ok``：

   .. code-block:: text

      ok   targets: robot-libero
      ok   installed at: 2026-11-28T00:00:00Z
      ok   installation inputs unchanged
      ok   python: 3.12.11
      ok   platform: linux-x86_64
      ok   installed package set matches the fingerprint
      ok   uv pip check
      ok   probe robot-libero: import robots.libero

   如果在环境中额外安装了其他包（例如 ``modelscope`` 或自定义 CUDA 版本的 PyTorch），只要 ``uv pip check`` 与全部组件导入检查均通过，``rpent doctor`` 只输出 ``warn`` 提示，不会判定失败。

   如果 CI 或脚本在 ``rpent install`` 后直接运行 ``rpent doctor``，可在 ``rpent install`` 时加上 ``--no-probe`` 跳过安装后的组件导入检查，避免重复。

.. dropdown:: 从旧版 ``pyproject.toml`` Extras 迁移

   原有的各机器人 extras（``uv pip install -e ".[...]"``）已统一由 ``rpent install`` 组件替代：

   .. list-table::
      :header-rows: 1
      :widths: 36 64

      * - 旧 extra
        - 安装命令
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

   - **默认路径**：省略 ``--venv`` 时，环境创建在源码目录的 ``.rpent/venvs/<组件名以 + 连接>`` 下（单机器人组件为 ``.rpent/venvs/robot-<名称>``）。
   - **复用与额外安装包**：对相同组件集合重复执行 ``rpent install`` 会在原环境中原地更新依赖，并保留用户额外安装的包（如 ``modelscope``、``pre-commit`` 或可编辑安装的 RLinf）。需要彻底重建时传入 ``--force``；若重建失败，安装器会自动恢复原有环境。
   - **外部管理的虚拟环境**：``rpent install`` 不会覆盖非空普通目录；对其他工具创建的已有虚拟环境，未传 ``--force`` 时也会拒绝写入。若环境由外部工具维护，只运行服务的主机（如 :doc:`../real_world_robots/yam` 中的推理机）请执行 ``uv pip install -e .``；还需运行 ``rpent`` CLI 的环境（如 :doc:`../simulators/efe` 中的 Harbor）请执行 ``uv pip install -e ".[planner]"``。
   - **PyPI wheel 与源码目录**：``pip install rpent`` 只包含核心运行时（``rpent[planner]`` 额外包含规划器适配器与 Dashboard），不含机器人集成、仿真环境与模型组件。运行机器人请在源码目录中用 ``rpent install`` 创建环境。

开发者用于校验组件清单的命令（``rpent list``、``rpent check --all``、``--resolve``）见 :doc:`../development/testing`。

常见问题（FAQ）
---------------

装完后 CUDA 不可用或服务直接退出
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``model-sam3``、``model-rldx``、``robot-robocasa`` 等组件未锁定 PyTorch 的 CUDA 版本。省略 ``--torch-backend`` 时，``uv`` 可能默认拉取 CUDA 13.x 构建，在旧驱动（如 NVIDIA 550）上无法启用 GPU。先运行 ``nvidia-smi`` 查看驱动支持的 CUDA 版本，再显式指定对应后端（如 ``--torch-backend cu126`` 或 ``UV_TORCH_BACKEND=cu126``）。

配置路径后 LIBERO / LIBERO-PRO 仍报找不到资源
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

开启 ``UV_LINK_MODE=symlink`` 时，环境里的 ``rpent-liberopro`` 和 ``rpent-libero`` 只是指向只读 ``uv`` 缓存的软链接，运行时按相对路径找资源会解析到缓存目录而报错。可改用 ``copy`` 模式重建环境，或从 ``uv pip freeze`` 取出对应包的依赖行并单独以 ``copy`` 模式重装：

.. code-block:: bash

   # 方式一：以 copy 模式重建环境
   UV_LINK_MODE=copy rpent install --robot libero --force

   # 方式二：仅将对应包以 copy 模式写入虚拟环境
   uv pip install --link-mode copy --reinstall-package <包名> --no-deps "<依赖行>"

安装缓慢、GitHub 克隆卡住或缓存锁超时
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **共用缓存变慢**：多人或多任务共享同一个 ``uv`` 缓存目录时，请保持使用同一个 PyPI 镜像源；随意切换镜像源会导致缓存未命中，重新下载大型依赖包。
- **并发安装超时**：同一个 Python 版本的多个安装任务同时写入共享缓存容易抢锁超时，建议顺序安装，并适当调大 ``UV_LOCK_TIMEOUT``\ （如 ``UV_LOCK_TIMEOUT=1200``）。
- **GitHub 克隆缓慢**：加上 ``--use-mirror`` 可通过 ``https://gh-proxy.com/`` 加速克隆；如需替换为自定义代理，设置 ``GITHUB_PREFIX``：

  .. code-block:: bash

     GITHUB_PREFIX=https://<你的-github-代理>/ \
     rpent install --robot libero --use-mirror
