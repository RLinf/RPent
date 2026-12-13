RoboLab
=======

通过 RPent 的观测与动作工具，在 Isaac Lab 中运行 RoboLab 基准任务。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型

      DROID 关节位置控制的 Pi0.5，或不使用模型直接执行原生动作。

   .. grid-item-card:: 规划器

      ``api``、``claude_code``、``codex``、``gemini_cli``、``opencode``。

   .. grid-item-card:: 任务

      RoboLab-120，共 120 个任务，由已安装的 RoboLab 版本提供。

   .. grid-item-card:: 硬件

      Ubuntu 22.04 及以上、带可用 Vulkan 驱动的 NVIDIA GPU（推荐 48 GB 以上显存）；Python 3.11；Isaac Sim 5.0 / Isaac Lab 2.2.0。

任务
~~~~

从 `RoboLab 任务目录 <https://github.com/NVlabs/RoboLab/blob/main/robolab/tasks/README.md>`_ 选择任务类名，例如 ``--task BananaInBowlTask``。每个任务都有自己的回合时长上限。

.. list-table::
   :header-rows: 1

   * - 套件
     - 任务数
     - 回合时长上限
     - 任务类型
   * - RoboLab-120
     - 120
     - 20–300 秒
     - 抓放、堆叠、重排、工具使用

观测与动作
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 项目
     - 说明
   * - 观测
     - 外部相机和腕部相机的 RGB 图像，以及 7 个臂关节的位置和 1 个夹爪状态。Pi0.5 接收 224×224 图像，规划器看到的图像保留相机原始分辨率。
   * - 动作
     - ``pi05_act`` 每次执行预测序列中的 1–15 个动作，默认执行 5 个。``execute_action`` 一次发送 7 个臂关节和夹爪的目标位置。
   * - 奖励与成功判定
     - 规划器调用 ``finish`` 结束尝试，任务是否成功由 RoboLab 判定。详见 :ref:`robolab-view-results`。
   * - 任务指令
     - Pi0.5 也会收到当前任务的指令。

安装与资源准备
---------------------

Pi0.5 与 Isaac Sim 需要不同版本的 PyTorch，因此要创建两个 Python 3.11 环境。策略环境运行 RPent 和 Pi0.5，仿真环境运行 Isaac Sim 5.0 和 Isaac Lab 2.2.0。

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - 项目
     - 要求
   * - 操作系统
     - Ubuntu 22.04 及以上。
   * - GPU 与驱动
     - 使用支持 Vulkan 的 NVIDIA GPU。RoboLab 推荐显存至少为 48 GB 的 RTX 显卡。RLinf 的实测配置为 A800 80 GB 和 570.172.08 驱动。
   * - 磁盘
     - 约 8 GB，其中资产约 7 GB，不含 Isaac Sim 和两个 Python 环境。
   * - 软件
     - Python 3.11、``uv``、Git LFS、ffmpeg，以及 EGL、GLU、OpenGL、Vulkan 运行库。

在 Ubuntu 上安装系统软件包和 `uv <https://docs.astral.sh/uv/getting-started/installation/>`_：

.. code-block:: bash

   sudo apt update
   sudo apt install -y git-lfs ffmpeg \
     libegl1 libglu1-mesa libgl1 libvulkan1 vulkan-tools
   git lfs install
   curl -LsSf https://astral.sh/uv/install.sh | sh

NVIDIA 专有驱动按 Isaac Sim 5.0 的系统要求单独安装，见 `RLinf RoboLab 指南 <https://rlinf.readthedocs.io/zh-cn/latest/rst_source/evaluations/guides/robolab.html>`_。

安装 RPent 和策略
~~~~~~~~~~~~~~~~~~~~~~

从 RPent 仓库根目录安装 ``robot-robolab`` 组件，创建包含 RPent 和 Pi0.5 的策略环境。

.. code-block:: bash

   ./rpent-install.sh install robot-robolab --venv .venv-robolab-policy
   source .venv-robolab-policy/bin/activate

.. dropdown:: 复用已有仿真环境

   如果已有可用的 RLinf RoboLab 仿真环境，将下例中的路径换成该环境的 Python 解释器路径，设置后跳到 :ref:`robolab-model-weights`。

   .. code-block:: bash

      export SIM_PYTHON=/path/to/robolab-env/bin/python

安装仿真环境
~~~~~~~~~~~~~~~~~~

RLinf 安装脚本在 RLinf 仓库下创建 ``.venv``，并安装指定版本的 RoboLab。如果本地已有 RoboLab 源码，可先将源码目录的绝对路径导出为 ``ROBOLAB_PATH``。这样可以跳过克隆和版本切换，仍需运行安装脚本创建仿真环境。

以下命令用 ``git lfs pull`` 下载场景资产。最后的导入检查成功时没有输出，退出码为 0。

.. code-block:: bash

   git clone https://github.com/RLinf/RLinf.git "$HOME/RLinf"
   cd "$HOME/RLinf"
   bash requirements/install.sh embodied --env robolab --install-rlinf
   ROBOLAB_DIR="${ROBOLAB_PATH:-$PWD/.venv/robolab}"
   git -C "$ROBOLAB_DIR" lfs pull
   export SIM_PYTHON="$PWD/.venv/bin/python"
   cd -
   "$SIM_PYTHON" -c 'from rlinf.envs.sim.robolab.robolab_env import RoboLabEnv'

.. _robolab-model-weights:

模型权重
--------

在已激活的策略环境中，从 Hugging Face 下载公开的 `RLinf-Pi05-RoboLab-droid-jointpos 权重 <https://huggingface.co/RLinf/RLinf-Pi05-RoboLab-droid-jointpos>`_：

.. code-block:: bash

   export PI05_CHECKPOINT_PATH="$HOME/.cache/rpent/checkpoints/RLinf-Pi05-RoboLab-droid-jointpos"
   hf download RLinf/RLinf-Pi05-RoboLab-droid-jointpos \
     --local-dir "$PI05_CHECKPOINT_PATH"

确认 ``$PI05_CHECKPOINT_PATH`` 下有 ``model.safetensors``、``config.json`` 和 ``assets/droid/norm_stats.json``。请使用 RLinf 转换的 PyTorch 权重，加载器不支持 JAX 权重。由于 ``export`` 只对当前终端生效，新开终端后需重新设置权重路径，或通过 ``--am-checkpoint`` 指定目录。

运行一个任务
------------------

按 :doc:`../guides/configure_planner` 配置规划器。示例使用本机已登录的 Codex，无需 API Key。确认当前终端已设置 ``SIM_PYTHON`` 和 ``PI05_CHECKPOINT_PATH`` 后，从 RPent 仓库根目录运行以下命令。

.. code-block:: bash

   source .venv-robolab-policy/bin/activate
   rpent-check-llm --planner codex
   rpent --robot robolab --task BananaInBowlTask --seed 0 \
     --sim-python "$SIM_PYTHON" \
     --cuda-device 0 --planner codex \
     --output-dir ./logs/first-robolab

确认 ``rpent-check-llm`` 的退出码为 0 后再启动任务。如果显示 ``FAILED``，请检查规划器配置。

Isaac Sim 首次初始化渲染可能需要几分钟，因此 RPent 最多等待仿真服务 900 秒、模型服务 1800 秒。超时提示会指出哪个服务未能连接。完整参数见 :doc:`../guides/cli`。

.. list-table::
   :header-rows: 1

   * - 参数
     - 作用
   * - ``--task`` / ``--seed``
     - 任务类名和仿真环境的随机种子。种子默认为 ``0``，更换种子是否改变场景布局取决于任务。
   * - ``--sim-python``
     - RLinf 仿真环境的 Python 解释器。
   * - ``--output-dir``
     - 日志与结果目录，默认为 ``<repo>/logs/<timestamp>_robolab_<task>_s<seed>``。
   * - ``--device``
     - Isaac 设备，默认为 ``cuda:0``。显式选卡后，Isaac 使用可见范围内的 ``cuda:0``。
   * - ``--cuda-device`` / ``--env-cuda-device``
     - ``--cuda-device`` 为模型与仿真环境选卡，``--env-cuda-device`` 单独指定仿真环境的 GPU。例如 ``--cuda-device 0 --env-cuda-device 1`` 让模型使用 GPU 0，仿真环境使用 GPU 1。

.. dropdown:: 复用服务、直接执行动作与 Dashboard

   - 用 ``--env-endpoint`` 连接已有仿真服务，任务与随机种子须与服务一致。用 ``--am-endpoint`` 连接已有模型服务时，省略本地部署参数 ``--am-checkpoint``、``--am-python``、``--am-root`` 和 ``--am-cuda-device``。
   - 使用 ``--policy-backend none`` 可跳过模型权重下载。此时可以调用 ``execute_action`` 和 ``view_env_state``，无法调用 ``pi05_act``。
   - 使用 :doc:`../guides/dashboard` 时，将 ``--task BananaInBowlTask --seed 0`` 换成 ``--dashboard``，再输入 ``/rpent-task BananaInBowlTask 0``。Dashboard 在任务间共用 Pi0.5，每个任务启动独立的仿真环境。指定 ``--policy-backend none`` 时仅启动仿真服务。

.. _robolab-view-results:

查看结果
------------

先打开 ``--output-dir`` 下的 ``result.json``，示例目录为 ``./logs/first-robolab``。``environment_result_available`` 表示是否已有 RoboLab 判定结果，``agent_error_present`` 表示规划器是否报错。

只有 ``success`` 为 ``true`` 才算成功。``false`` 表示失败，``null`` 表示尚无判定结果。达到步数上限或进程正常退出都不能说明任务成功。运行中可查看 ``view_env_state`` 返回的 ``state.success``。

.. list-table::
   :header-rows: 1

   * - 路径
     - 内容
   * - ``result.json``
     - 任务、随机种子、结果、耗时及规划器配置。
   * - ``states.json``
     - 每一步的工具调用和结果。
   * - ``main.png/`` 和 ``wrist.png/``
     - 分别按步保存外部相机和腕部相机图像的目录。
   * - ``native/``
     - 本地 RoboLab 的回合输出。
   * - ``env_server.log`` 和 ``vla_server.log``
     - 分别记录本地启动的仿真服务和模型服务日志。
   * - ``run.log`` 和 ``transcript_*.json``
     - 运行日志和规划器对话记录。

任务记忆
------------

RoboLab 尚无公开的任务记忆库，因此 RPent 默认在仓库根目录创建空的 ``memory/robolab/`` 目录并从中读取记忆。使用自己的记录时，传入 ``--memory-profile local --memory-dir /path/to/memory``。如需下载 Hugging Face 数据集中的 ``robolab/`` 子目录，改用 ``--memory-repo owner/repo@revision``。两种来源只能选一种。文件结构见 :doc:`../guides/memory`。RoboLab 暂不支持探索模式。

常见问题
------------

- **仿真服务启动失败**。查看 ``env_server.log``，用 ``--sim-python`` 指定的解释器重新执行导入检查。
- **模型服务启动失败**。查看 ``vla_server.log``，核对 ``PI05_CHECKPOINT_PATH`` 或 ``--am-checkpoint`` 指定的路径。
- **Vulkan 报错或缺少** ``libGLU.so.1``。检查 NVIDIA 驱动和上文列出的图形库。在调度器或容器中省略 ``--cuda-device 0``，让服务使用分配的 GPU。
- **下载超时**。策略环境在 RPent 仓库重试 ``./rpent-install.sh install robot-robolab --venv .venv-robolab-policy``。仿真环境在 RLinf 仓库重试 ``bash requirements/install.sh embodied --env robolab --install-rlinf``。系统依赖已安装时，可在 RLinf 命令末尾加上 ``--no-root``。
- **依赖冲突**。分别激活两个环境并运行 ``uv pip check``。
