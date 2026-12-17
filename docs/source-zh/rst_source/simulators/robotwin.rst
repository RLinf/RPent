RoboTwin
============

.. figure:: https://robotwin-platform.github.io/assets/images/teaser.png
   :alt: RoboTwin 2.0 环境概览
   :width: 90%
   :align: center

   RoboTwin 2.0 概览。图片来源：`RoboTwin 项目 <https://robotwin-platform.github.io/>`_。图中实验结果来自 RoboTwin 项目。

使用 RPent 在 `RoboTwin <https://robotwin-platform.github.io/>`_ 中运行双臂桌面操作任务，并复现随机场景下的 C2R 实验。RPent 通过 RLinf 接入仿真器，默认使用 LingBot-VLA 生成动作。

RPent 还支持 :ref:`Lento 模式 <robotwin-lento>`：不需要动作模型，直接根据三路 RGB-D 图像规划关节运动，控制双臂。

.. _robotwin-overview:

概览
------------

先确认所需模型、任务与运行环境，再按后续步骤安装并运行。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型

      LingBot-VLA（默认）、UniWAM、Fast-WAM。Lento 不需要动作模型。

   .. grid-item-card:: 规划器

      ``api``、``claude_code``、``codex``、``gemini_cli``、``opencode``、``stateless``

   .. grid-item-card:: 任务

      50 个 C2R 任务

   .. grid-item-card:: 硬件

      Linux、NVIDIA GPU；Python 3.11；CUDA 与 GL/EGL/Vulkan。

任务
~~~~~~~~~~~~

C2R 使用干净场景中的成功轨迹作为经验，在随机场景中评测。两种任务配置的用途如下。

.. list-table::
   :header-rows: 1

   * - 配置
     - 场景
     - 用途
   * - ``demo_clean``
     - 干净场景。
     - 采集任务经验。
   * - ``demo_randomized``
     - 随机背景、杂物、光照和桌面高度。
     - C2R 评测：50 个任务，每个任务 5 个已验证 seed。

.. _robotwin-observation-action:

观测与动作
~~~~~~~~~~~~

下表区分规划器使用的工具、模型输入及环境的成功判定。

.. list-table::
   :header-rows: 1

   * - 项目
     - 说明
   * - 观测
     - 头部与左右腕部的 RGB 图像、用于定位的深度／世界坐标及机器人状态。三个模型都使用 RGB 图像、机器人状态和任务文字；UniWAM 还使用近期关节目标反馈。
   * - 动作
     - 使用动作模型时，规划器调用 ``lingbot_act`` 或 ``wam_act`` 以及动作原语。环境支持 16 维末端动作（``ee``）和 14 维关节／夹爪动作（``qpos``）。
   * - 奖励与成功判定
     - 以 RoboTwin 原生的 ``TASK_ENV.eval_success`` 为准。规划器结束和超时单独记录。
   * - 任务指令
     - 评测表中的任务与 seed 组合在重置后使用对应的 ``task_language``；自定义 seed 使用原生环境生成的指令。

.. note::

   :ref:`Lento 模式 <robotwin-lento>` 下，代码规划器不调用动作模型，改为调用 ``robo.move_pose``、``robo.move_delta``、``robo.set_gripper``、``robo.ground``、``robo.parallel`` 和 ``robo.finish``。与使用动作模型时一样，任务是否成功以 RoboTwin 原生成功判定为准；Lento 在每次运动结束后、调用 ``robo.finish`` 时和运行结束时各检查一次。

安装
----

RoboTwin 要求 Python 3.11。宿主机需预先具备兼容的 CUDA toolkit/NVCC、编译工具链以及 SAPIEN 依赖的系统级 GL/EGL/Vulkan 库。安装 ``robot-robotwin`` 即可，无需运行 RLinf 安装器，也无需单独克隆 RoboTwin：

.. code-block:: bash

   git clone https://github.com/RLinf/RPent.git
   cd RPent
   ./rpent-install.sh install robot-robotwin --venv .venv-robotwin
   source .venv-robotwin/bin/activate

国内网络可通过 ``--index-url`` 指定 PyPI 镜像（更多镜像与 CUDA 后端参数见 :doc:`../get_started/installation`）：

.. code-block:: bash

   ./rpent-install.sh install robot-robotwin --venv .venv-robotwin \
     --index-url https://mirrors.aliyun.com/pypi/simple

.. note::

   - ``sim-robotwin`` 固定使用 SAPIEN 3.0.0b1，其他版本可能改变仿真观测并导致模型效果下降。
   - RoboTwin 与 LingBot 运行时已上架 PyPI，但 cuRobo 仍从 GitHub 官方 tag 源码构建，因此即使配置了 PyPI 镜像，安装时仍需能访问 GitHub。

下载仿真资源
------------

下载 RPent 支持的 RoboTwin 仿真资源，并设置资源目录：

.. code-block:: bash

   robotwin-download-assets --output ~/.robotwin/assets
   export ROBOTWIN_ASSETS_PATH=~/.robotwin/assets
   # 国内用户可以使用下面的命令
   # HF_ENDPOINT=https://hf-mirror.com robotwin-download-assets --output ~/.robotwin/assets

下载工具会先校验已有文件；如果目标目录中的 RoboTwin 资源已经完整，则不会重复下载。

下载模型
--------

.. note::

   Lento 不需要动作模型，可以跳过下面的下载，直接阅读 :ref:`robotwin-lento`。

使用 LingBot-VLA 时，下载模型并设置模型目录：

.. code-block:: bash

   # 国内用户可设置 HF_ENDPOINT=https://hf-mirror.com
   hf download RLinf/LingBot-VLA-RoboTwin-EEF-ckpt1500 \
      --revision e727b46cd220b66981ea4d2fd9ba84adc189e2cc \
      --local-dir /path/to/LingBot-VLA-RoboTwin-EEF-ckpt1500
   export LINGBOT_MODEL_PATH=/path/to/LingBot-VLA-RoboTwin-EEF-ckpt1500

模型目录中已经包含 RoboTwin 的默认机器人配置。

UniWAM 后端
~~~~~~~~~~~~~~

通过 ``--am-backend uniwam`` 启用 UniWAM。规划器使用 ``wam_act(max_chunks=1)``
执行动作，每块包含 16 步关节／夹爪动作。UniWAM 会参考最近的动作记录预测下一步，
支持 RoboTwin 的评估、探索和记忆配置。
不传 ``prompt`` 时使用原生任务指令，也可以通过该参数指定本次调用的子任务指令。

在独立的 Python 3.11 模型环境中，按 `UniWAM 官方 RoboTwin 部署说明 <https://github.com/UniWAM/UniWAM/tree/8dcd3401bccda8c002fc558e356b975b1789eecd/inference/robotwin/uniwam>`_ 安装策略依赖，再安装 RPent：``pip install -e /path/to/RPent``。该环境由 UniWAM 部署维护，不由 ``rpent-install`` 组件管理，``rpent-install doctor`` 不覆盖它。已验证的依赖组合为 Torch 2.6.0+cu124、torchvision 0.21.0+cu124、FlashAttention 2.7.4.post1、Transformers 4.57.3、Diffusers 0.35.1、DeepSpeed 0.16.9 和 NumPy 1.26.4。

从 `UniWAM 模型集合 <https://huggingface.co/collections/chenpyyy/uniwam>`_
获取 RoboTwin-clean history-flow checkpoint，并准备
`Wan2.2-TI2V-5B <https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B>`_ 和
`Qwen3-VL-2B-Instruct <https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct>`_。
将资源组织为以下结构；已有目录可以通过软链接复用：

.. code-block:: text

   uniwam/
   ├── policy/                  # 官方 inference/robotwin/uniwam 完整目录
   ├── checkpoint/
   │   ├── config.json
   │   └── pytorch_model/
   ├── wan/                     # Wan2.2-TI2V-5B
   └── vlm/                     # Qwen3-VL-2B-Instruct

checkpoint 的 ``config.json`` 中，``flow_source.mode`` 为 ``history``，
``history_length`` 为 16。UniWAM 每次生成动作块时，使用 4 个去噪推理步。

配置好 :doc:`规划器 <../guides/configure_planner>` 后，在 RoboTwin 环境中运行：

.. code-block:: bash

   export UNIWAM_MODEL_PATH=/path/to/uniwam
   export UNIWAM_PYTHON=/path/to/model-env/bin/python
   rpent --robot robotwin --am-backend uniwam \
      --am-checkpoint "$UNIWAM_MODEL_PATH" --am-python "$UNIWAM_PYTHON" \
      --task-name beat_block_hammer --task-config demo_randomized --seed 100000 \
      --planner codex --model gpt-5.5

``--am-checkpoint`` 指定上述资源目录，``--am-python`` 指定模型环境的解释器。
RPent 负责启动和清理模型进程。

如需在多次任务间复用模型，在模型环境中单独启动服务：

.. code-block:: bash

   python -m components.models.uniwam.server \
      --checkpoint /path/to/uniwam --port 8118

运行任务时，用 ``--am-endpoint http://127.0.0.1:8118`` 替换
``--am-checkpoint`` 和 ``--am-python``；该服务由启动者管理。

Fast-WAM 配置
~~~~~~~~~~~~~

按 :doc:`../development/add_action_model` 准备 RoboTwin Fast-WAM worker。它使用头部及左右腕部 RGB、原生关节目标，输出 qpos14 动作块。通过 ``--am-backend fast-wam`` 选择该模型，无需 LingBot 权重。在仿真器环境中运行：

.. code-block:: bash

   rpent --robot robotwin --task-name beat_block_hammer \
     --task-config demo_randomized --seed 100000 \
     --am-backend fast-wam --am-endpoint http://127.0.0.1:8117 \
     --memory-profile local --planner api --model <planner-model>

``wam_act(prompt=None, max_chunks=1)`` 替换 ``lingbot_act``；每个 chunk 通过 ``action_type="qpos"`` 执行 worker 配置的 ``execute_steps`` 个动作。Fast-WAM 必须启用本地记忆管理器和文件工具，默认目录按后端区分，语料允许为空；可通过 ``--memory-dir`` 指定兼容的本地语料，目前不支持 HF 记忆和探索。任务成功由原生 ``eval_success`` 判断。下文的 LingBot 和 HF 记忆流程适用于 VLA 路径。

运行一个任务
------------

先按 :doc:`../guides/configure_planner` 配置模型服务，并用 ``rpent-check-llm`` 检查连接。在已激活的虚拟环境中运行一个任务：

.. code-block:: bash

   # 国内用户可设置 HF_ENDPOINT=https://hf-mirror.com,
   # 因为下面的命令运行过程中会下载相关的memory数据
   rpent --robot robotwin \
      --task-name beat_block_hammer \
      --seed 100000 \
      --planner codex \
      --model gpt-5.5

修改 ``--task-name`` 可以选择其他任务；标准随机化评测使用的 seed 说明见下方。完整参数请运行 ``rpent --robot robotwin --help`` 查看。

.. note::

   ``--seed`` 是 RoboTwin 的精确场景随机种子。使用标准 ``demo_randomized`` 配置评测时，请从 `RoboTwin evaluation suite <https://github.com/RLinf/RPent/blob/main/components/sim/robotwin/eval/demo_randomized.json>`_ 中选择当前任务对应的 5 个已验证 seed。

   这些 seed 已通过 RoboTwin expert 执行筛选；无法稳定初始化或 expert 执行未成功的候选 seed 已被跳过。自定义运行仍可显式指定表中没有的其他 seed。

.. _robotwin-lento:

用 Lento 控制双臂
~~~~~~~~~~~~~~~~~~~~

Lento 不需要动作模型。按 :ref:`pyrua-sandbox` 在 Linux 上安装 ``nono``，并保留前面设置的 ``ROBOTWIN_ASSETS_PATH``。再按 `RUAInfer 快速开始 <https://rlinf.github.io/RUAInfer/zh/rst_source/get_started/quickstart.html>`_ 启动 RUAInfer，确保它提供 API 规划器、异步观察器、Molmo 定位和 FastPerception 分割服务，然后用自定义 seed 运行 ``pick_dual_bottles``：

.. code-block:: bash

   export RUAINFER_URL=http://127.0.0.1:18080
   rpent --robot robotwin --task-name pick_dual_bottles --seed 0 \
     --planner stateless --stateless-backend api --policy-mode code \
     --code-api lento --ruainfer-url "$RUAINFER_URL" --async-observer \
     --env-cuda-device 0 --output-dir logs/robotwin-bottles

Lento 使用头部相机 ``head`` 和左右腕部相机 ``left_wrist``、``right_wrist`` 的 512 × 512 RGB-D 图像。Molmo 定位和语义地图默认开启。没有配置定位服务，或开启地图却没有配置分割服务时，运行会在启动阶段报错退出。Lento 不使用任务记忆，也不支持 ``--explore``、``--enable-direct-action`` 和 ``--code-explanation``。常用的调整如下：

- **默认手臂**：单臂动作默认用右臂，传入 ``--default-arm left`` 改用左臂。
- **语义地图**：不用语义地图时，传入 ``--no-map``。
- **路径规划器**：机械臂路径默认由 cuRobo 规划，传入 ``--native-planner-backend mplib`` 改用 MPLib。

.. dropdown:: 可选：直连服务或关闭异步观察器

   - **直连服务**：用 ``--planner-url``、``--planner-model``、``--grounder-url`` 和 ``--segmenter-url`` 替换 ``--ruainfer-url "$RUAINFER_URL"``。保留 ``--async-observer`` 时，还要传入 ``--observer-url`` 和 ``--observer-model``。使用 ``--no-map`` 时省略 ``--segmenter-url``。
   - **观察器**：保留 ``--ruainfer-url`` 又想关闭异步观察器时，把 ``--async-observer`` 换成 ``--no-async-observer``。

需要双臂同步运动时，代码规划器调用 ``robo.parallel(actions=[left, right])``，传入两个动作字典：一个指定 ``"arm": "left"``，另一个指定 ``"arm": "right"``，``"primitive"`` 取 ``"move_pose"``、``"move_delta"`` 或 ``"set_gripper"``。两条路径都规划成功后，双臂才会开始运动；轨迹较短的一侧到位后停在终点，等另一侧完成。路径规划器不检查双臂之间的碰撞，两条轨迹需要彼此避开。

查看结果
--------

终端会显示服务启动信息、规划器输出和工具调用。默认情况下，运行结果保存在 ``logs/<timestamp>_robotwin_<task-name>_s<seed>/``。排查或复核运行结果时，可以先查看以下文件：

- ``run.log``：RPent 主进程日志。
- ``robotwin_env_server.log`` 和 ``lingbot_vla_server.log``：仿真环境与模型服务的启动和报错信息。
- ``transcript_*.json``：规划器对话和最终回复。
- ``task_status.json``\ （仅 Lento）：原生成功判定结果。
- ``stateless/system_prompt.txt`` 和 ``stateless/turn_0001.json``\ （仅 Lento）：首轮的提示词和输入。

两种模式使用同一个 RoboTwin 原生成功判定。使用 VLA 或 WAM 时，查看最新工具结果中的 ``TASK_ENV.eval_success``；调用 ``finish`` 只会结束规划器循环，不代表任务成功。

Lento 把同一个判定记录在 ``task_status.json`` 的 ``environment_success`` 中；原生判定通过前，会拒绝 ``robo.finish(status="success")``。``valid`` 表示运行是否正常结束：操作员取消运行或清理失败时，``valid`` 为 ``false``，``environment_success`` 为 ``null``，这次运行没有判定结果。

添加 ``--dashboard`` 可以在浏览器中查看规划器输出以及头部和腕部相机画面。 Dashboard 启动后，访问地址会显示在终端中。

常用参数
--------

RPent 默认使用 RoboTwin 的 ``demo_randomized`` 任务配置，该配置带环境扰动（随机背景、桌面杂物、光照、桌高）。如需简单、干净的场景，可使用 ``--task-config demo_clean``。

- ``--robotwin-assets-path``：覆盖 ``ROBOTWIN_ASSETS_PATH`` 指定的资源目录。
- ``--am-checkpoint``：覆盖 ``LINGBOT_MODEL_PATH`` 指定的模型目录。
- ``--env-cuda-device 0 --am-cuda-device 1``：让本地仿真器使用 GPU 0，本地动作模型使用 GPU 1。GPU 默认值和覆盖规则见 :doc:`../guides/cli`。

规划器配置、外部服务和离线参考资料的说明分别见 :doc:`../guides/configure_planner`、 :doc:`../guides/advanced_deployment` 和 :doc:`../guides/memory`。

使用 HF 记忆模式评测时，RPent 会在运行前从公开数据集 `RLinf/RPent-memory <https://huggingface.co/datasets/RLinf/RPent-memory/tree/main/robotwin>`_ 同步可选的 RoboTwin 经验和任务参考。这些内容包含经过验证的操作方法，可以帮助规划器提高任务表现；即使无法下载，任务仍可正常启动。

任务记忆
--------

公开的 RoboTwin 记忆位于数据集的 ``robotwin/`` 目录，HF 模式会将其同步到 ``memory/robotwin/``。

``MEMORY.md`` 索引可跨任务复用的经验，例如感知线索、控制参数和失败恢复方法。规划器按当前任务与遇到的问题选择相关条目。

每个评测任务的 ``task-specific/<task>_s0.json`` 描述阶段目标、可观察的完成条件、控制方式及已知失败模式。配套的 ``task-specific/<task>_s0_recipe.jsonl`` 保存历史工具调用，供规划器参考动作顺序和 VLA 动作块的执行节奏。

文件名中的 ``_s0`` 是任务参考文件的统一命名，不代表场景 seed 0。实际来源 seed 经 RoboTwin 官方 expert 程序筛选，并保存在元数据中。

这些参考来自成功的 ``demo_clean`` 轨迹，用于指导独立的 ``demo_randomized`` 任务。可以参考操作阶段和控制方式；任务指令、机械臂选择、像素、坐标、姿态、避障空间及接触位置，都必须按当前任务和观测重新确认。

``evidence_status=supported`` 表示有成功的干净场景轨迹作为证据；``experimental`` 表示经验尚不充分。先阅读索引，再选择与本次任务有关的少量笔记。

探索模式
--------

添加 ``--explore`` 后，规划器可以复位环境、重新尝试任务，并将经验写入本地记忆。与 LIBERO 相同，每次运行默认最多包含 3 个规划会话，每个会话最多尝试 5 次：

.. code-block:: bash

   rpent --robot robotwin --task-name beat_block_hammer \
     --task-config demo_randomized --seed 100000 \
     --planner codex \
     --explore --explore-sessions 3 --explore-attempts-per-session 5 \
     --memory-dir /path/to/robotwin-memory

``reset`` 使用环境原生的复位机制，因此每次复位后，规划器都需要重新获取观测并定位。运行器只导出最后一次复位后成功尝试的动作序列。探索产生的记忆写入本地草稿目录（inbox）；运行正常结束、未发生智能体执行错误时，会自动合并草稿。传入 ``--no-auto-merge-memory`` 可关闭自动合并。

实验复现
--------

以下是 :doc:`Harness VLA <../resources/harnessvla>` 在 RoboTwin C2R 上的评测结果。实验使用 `reproduce/robotwin <https://github.com/RLinf/RPent/tree/reproduce/robotwin>`_ 分支、``gpt-5.5`` 模型和 ``xhigh`` 推理强度：

- ``demo_randomized``：62.4%（156/250）

本次评测中，156 次运行成功，58 次任务失败，36 次运行超时。

评测覆盖 RoboTwin 的 50 个任务，每个任务运行 5 次，共计 250 次。每个任务使用的 5 个 seed 来自 ``components/sim/robotwin/eval/demo_randomized.json``，均经 RoboTwin 官方 expert 程序验证。由于不同任务的可解 seed 可能不同，请根据该文件为每个任务选择对应 seed，不要对所有任务统一使用一组固定 seed。对于表中列出的任务与 seed 组合，RPent 会按该 seed 复位到对应场景，再使用表内的 ``task_language`` 作为任务指令；未列出的自定义 seed 仍使用 RoboTwin 原生环境生成的指令。

单次运行的复现命令如下：

.. code-block:: bash

   rpent --robot robotwin \
     --task-name beat_block_hammer \
     --task-config demo_randomized \
     --seed 100000 \
     --planner codex \
     --model gpt-5.5 \
     --reasoning-effort xhigh \
     --max-turns 100 \
     --planner-timeout-s 4800 \
     --max-episode-steps 10000

本例运行 ``beat_block_hammer`` 的 seed 100000。复现全部成绩时，按 ``demo_randomized.json`` 为每个任务逐一运行其中列出的 seed。运行前还需按照本页前文配置 RoboTwin 仿真资源和 LingBot-VLA checkpoint。每次运行仅在 ``TASK_ENV.eval_success`` 的最终值为 ``true`` 时计为成功；规划器调用 ``finish`` 本身不代表成功。

HF 语料选择
-----------

CLI 与 Dashboard 默认继续使用 HF ``main`` 的未分版本 ``robotwin/`` 语料。
如需显式选择已发布的子目录，添加
``--memory-profile hf --memory-version <语料目录名>``，读取
``robotwin/<语料目录名>/``。目前不预设模型与语料的映射。
可用 ``--memory-repo owner/dataset@revision`` 选择其他数据集或版本。
离线评测前先下载对应子目录，再使用
``--memory-profile local --memory-dir <下载的语料目录>``，不传
``--memory-version``。所选目录需保留 RoboTwin 的记忆布局。
