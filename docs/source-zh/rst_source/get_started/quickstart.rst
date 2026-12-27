快速开始
============

安装 RPent，运行一个 LIBERO-PRO 任务并查看结果。示例使用 Claude Code 规划器、Pi0.5 动作模型和 SAM3 视觉分割。

若要使用其他平台，直接进入 :doc:`../simulators/robocasa`、:doc:`../simulators/robotwin` 或 :doc:`真实机器人部署 <../real_world_robots/index>`。

准备工作
------------

- Linux、NVIDIA GPU 及驱动，需兼容所选 PyTorch CUDA 构建。
- ``git``、``bash`` 和 C/C++ 编译工具。
- `uv <https://docs.astral.sh/uv/getting-started/installation/>`_，用于创建环境并安装组件。``rpent install`` 会选用组件共同支持的最新 Python 小版本（本示例为 3.12），并由 ``uv`` 自动安装。
- 可访问示例模型的 Anthropic API Key，以及下载仿真资源和模型权重的网络。模型调用会产生 API 费用。

1. 安装 RPent
---------------

克隆仓库并全局安装一次 ``rpent-cli`` 启动器，再创建并激活 LIBERO-PRO 环境：

.. code-block:: bash

   git clone https://github.com/RLinf/RPent rpent && cd rpent
   uv tool install ./cli
   rpent install --robot libero --venv .venv-libero
   source .venv-libero/bin/activate

``rpent install`` 会一并锁定 Python、RLinf、Pi0.5、SAM3 和 LIBERO 依赖。国内网络可加 ``--use-mirror``；若显卡驱动需要指定的 PyTorch CUDA 构建，可加 ``--torch-backend <后端>``\ （如 ``cu126`` 或 ``cu128``）。全部组件、安装命令与诊断方法见 :doc:`installation`。

后续命令都在当前终端和 RPent 仓库根目录中执行。重新打开终端时，先激活 ``.venv-libero``，再重新设置模型路径与 API Key。

2. 下载仿真资源和模型
------------------------------

先下载 LIBERO-PRO 场景资源；``--skip-existing`` 可复用已下载的文件：

.. code-block:: bash

   liberopro-download-assets --skip-existing

再下载 Pi0.5 和 SAM3，设置模型路径：

.. code-block:: bash

   uv pip install "huggingface_hub>=0.34,<1.0" modelscope
   hf download RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT \
     --exclude optimizer.pt \
     --local-dir ./checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT
   modelscope download --model facebook/sam3 sam3.pt \
     --local_dir ./checkpoints/sam3

   export PI05_CHECKPOINT_PATH="$PWD/checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT"
   export SAM3_CHECKPOINT_PATH="$PWD/checkpoints/sam3/sam3.pt"

SAM3 也可从 Hugging Face 下载，授权和替代下载方法见 :doc:`../simulators/libero`。

3. 配置规划器并检查连接
---------------------------------

设置 Anthropic API Key（替换 ``YOUR_API_KEY``）并检查连接：

.. code-block:: bash

   export ANTHROPIC_API_KEY="YOUR_API_KEY"
   rpent check-llm --planner claude_code --model claude-opus-4-8

检查通过后再继续；如需配置自定义 ``ANTHROPIC_BASE_URL`` 或其他规划器，见 :doc:`../guides/configure_planner`。

4. 运行第一个任务
------------------------

运行 ``libero_object_swap`` 任务集中的任务 ``2``，场景随机种子为 ``0``：

.. code-block:: bash

   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --model claude-opus-4-8 \
     --output-dir ./logs/first-libero-pro

终端会依次显示环境、VLA 和 SAM3 服务的启动状态，随后输出规划器对话与工具调用。再次运行时，请换一个输出目录以保留前一次记录。

5. 查看结果
---------------

运行结束后，在 ``logs/first-libero-pro/`` 中查看结果：

- ``episode.mp4``：回看机器人操作过程。
- ``transcript_*.json``：查看规划器对话、工具调用和结束状态。
- ``run.log``：查看运行日志和错误。

LIBERO 的任务成功以最终环境状态的顶层 ``terminated`` 为准，可在 ``view_env_state(step=-1)`` 返回结果中查看。规划器在 ``finish`` 中声明成功，不等于环境判定成功。

默认目录命名、动作序列与逐步观测文件的说明见 :ref:`run-output-files`，实时观看相机与动作记录见 :ref:`dashboard-usage`，更多任务、探索模式和实验复现见 :doc:`../simulators/libero`。

.. _quickstart-interactive:

若要在终端中交互，添加 ``--tui`` 或 ``-t`` 即可输入后续指令。``--tui`` 不能与 ``--dashboard`` 同时使用；各规划器的操作方式见 :ref:`terminal-interaction`。

常见问题
---------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - 现象
     - 处理方法
   * - 模型服务连接失败
     - 检查 Key、模型访问权限和服务地址，重新运行 ``rpent check-llm``。
   * - 资源下载失败
     - 重新运行下载命令。访问 Hugging Face 较慢时，可为下载命令设置 ``HF_ENDPOINT=https://hf-mirror.com``。
   * - 环境或模型启动失败
     - 先检查两个 checkpoint 路径，再查看 ``env_server.log``、``vla_server.log`` 或 ``sam3_server.log``；显存不足时检查其他 GPU 进程。
   * - 任务运行但未成功
     - 回看视频和最终环境状态，区分操作失败与服务错误。单次任务结果不代表完整基准成绩。
