RoboDojo
========

.. figure:: https://media.luminis-sim.com/media/home/teaser.png
   :alt: RoboDojo 仿真与真机基准概览
   :width: 90%
   :align: center

   RoboDojo 仿真与真机基准概览。图片来源：`RoboDojo 项目 <https://robodojo-benchmark.com/>`_。

使用 RPent 在 RoboDojo 仿真环境中运行双臂桌面操作任务。该环境基于 Isaac Sim / IsaacLab，搭载双臂 ARX-X5。RPent 支持 VPP2 和 Awomo05 动作模型，并提供动作原语与 SAM3 物体分割工具。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型

      解析式动作原语、VPP2（默认）和 Awomo05

   .. grid-item-card:: 规划器

      ``api``、``claude_code``、``codex``、``gemini_cli``、``opencode``

   .. grid-item-card:: 任务

      把瓶子放入桶中、整理笔筒、叠碗等桌面操作。

   .. grid-item-card:: 硬件

      Linux、NVIDIA GPU；Python 3.11；Isaac Sim 5.1。

任务
~~~~

`RoboDojo 仿真任务目录 <https://robodojo-benchmark.com/doc/sim-tasks/>`_ 按考察的能力将 42 个基准任务分为五类：

.. list-table::
   :header-rows: 1

   * - 类别
     - 任务数
     - 考察内容
   * - 泛化
     - 12
     - 不同物体和布局，包括随机变体。
   * - 记忆
     - 6
     - 状态追踪和顺序记忆。
   * - 精细操作
     - 8
     - 空间约束严格的操作。
   * - 长程任务
     - 8
     - 需要完成多个子目标的多步骤任务。
   * - 开放任务
     - 8
     - 开放式或依赖语言、图像指令的任务。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 项目
     - 说明
   * - 观测
     - 头部和左右腕部相机的 RGB-D 图像、相机标定，以及双臂关节状态、末端执行器位姿和夹爪开合状态。
   * - 动作
     - ``move_to``、``rotate_wrist``、``set_gripper``、``release`` 和 ``vpp2_act``、``awomo05_act``。
   * - 奖励与成功判定
     - 任务是否成功由 RoboDojo 原生环境判定，结果记录在 ``result.json`` 的 ``success`` 字段中。
   * - 任务指令
     - 来自当前场景的 RoboDojo 任务描述，通过 ``view_env_state`` 读取。

安装与资源准备
--------------

NVIDIA 驱动版本建议参考 `Isaac Sim 5.1 官方系统要求 <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_。\
编译 cuRobo 还需要在宿主机上安装 CUDA Toolkit（含 NVCC）和编译工具链。创建 ``robot-robodojo`` 环境：

.. code-block:: bash

   ./rpent-install.sh install robot-robodojo --venv .venv-robodojo
   source .venv-robodojo/bin/activate

该命令会安装 RoboDojo 仿真运行时、SAM3，以及内置的 VPP2 与 Awomo05 动作模型 worker。

.. dropdown:: Blackwell GPU 安装

   Blackwell GPU 需要 CUDA 12.8 版 PyTorch。本项目固定的 PyTorch 2.7.0 也提供 CUDA 12.6 构建，\
   但该构建不支持 Blackwell。使用这类 GPU 首次安装时，请传入 ``--torch-backend cu128``\ （或先导出 ``UV_TORCH_BACKEND=cu128``）：

   .. code-block:: bash

      ./rpent-install.sh install robot-robodojo --venv .venv-robodojo --torch-backend cu128

   如果环境中已安装 ``torch==2.7.0+cu126``，uv 会认为它满足版本要求，继续保留原有安装。\
   此时需在环境中显式替换：

   .. code-block:: bash

      UV_TORCH_BACKEND=cu128 uv pip install --python .venv-robodojo/bin/python \
        --override components/sim/robodojo/requirements/robodojo-override.txt \
        --reinstall-package torch --reinstall-package torchvision \
        torch==2.7.0 torchvision

当前版本的 IsaacLab 需要以可编辑模式安装，运行时才能找到扩展配置。在可写目录中克隆源码，并在刚创建的环境中安装：

.. code-block:: bash

   git clone --no-checkout https://github.com/yuechen0614/IsaacLab.git /path/to/IsaacLab
   git -C /path/to/IsaacLab checkout afca7b09d60d8beb9c1cb28b43066499940b969b
   uv pip install --no-deps \
     -e /path/to/IsaacLab/source/isaaclab \
     -e /path/to/IsaacLab/source/isaaclab_assets \
     -e /path/to/IsaacLab/source/isaaclab_tasks

安装后保留该源码目录，运行时仍会使用它。

下载仿真资源
------------

从 `RoboDojo 数据集 <https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo>`_ 下载机器人、物体、材质和布局文件，\
并设置资源目录：

.. code-block:: bash

   hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
     --include 'Assets/**' --local-dir /path/to/robodojo
   export ROBODOJO_ASSETS_ROOT=/path/to/robodojo

下载后，目录中应有 ``Assets/Robots``、``Assets/Object``、``Assets/Material`` 和 ``Assets/Eval_Layout``。

用 ``rpent --robot robodojo`` 启动仿真时，若 ``ROBODOJO_ASSETS_ROOT`` 可写，仿真器会从 ``curobo_tmp.yml`` 模板生成缺失或路径失效的 ``Assets/Robots/*/curobo.yml``，并保留可用的配置。资源需要只读挂载时，先在最终挂载位置开启写权限，启动一次仿真器生成配置，再改为只读。cuRobo 会按配置中的绝对路径读取资源。

场景引用的部分 NVIDIA 素材默认在线加载。离线运行或相关资源持续加载失败时，参见文末的 :ref:`robodojo-local-nvidia-assets`。

VLA 配置
--------

选择一个动作模型并完成对应配置即可；下文首次运行示例使用默认的 VPP2。选择 Awomo05 时，在运行命令中添加 ``--am-backend awomo05``。模型实现与权重如下：

- VPP2：官方 `VPP2 RoboDojo 实现 <https://github.com/roboterax/video-prediction-policy-2/tree/72c17acf022494ff63617be86079bb92e92f5bf8>`_，以及 `Haodong082399/VPP2 <https://huggingface.co/Haodong082399/VPP2>`_ 发布的配套的 100k 权重。
- Awomo05：`官方实现 <https://github.com/Awomo-WestlakeDI/Awomo-0.5>`_、`XPolicyLab RoboDojo 评测适配器 <https://github.com/XPolicyLab/XPolicyLab/blob/562c14cf08b9e6e411e7d76f192740afced77160/policy/Awomo05/README.md>`__，以及 `Auwomo/Awomo-0.5-Robodojo 权重与配套统计文件 <https://huggingface.co/Auwomo/Awomo-0.5-Robodojo>`_。

模型依赖需按对应的推理环境说明单独安装。默认由 RPent 使用当前 Python 环境自动启动和关闭模型服务。若模型安装在独立 Python 环境，在 ``rpent`` 任务启动命令中添加 ``--am-python`` 指定该环境的 Python 路径，并通过 ``--am-checkpoint`` 指定模型目录。完整示例见下方“运行一个任务”。

VPP2 配置
~~~~~~~~~

准备上面的 VPP2 实现和配套权重。资源目录可以自行选择；以下以 ``/path/to/vpp2`` 为例，使用时替换为自己的目录：

.. code-block:: bash

   export VPP2_MODEL_PATH=/path/to/vpp2
   git clone --no-checkout https://github.com/roboterax/video-prediction-policy-2.git \
     "$VPP2_MODEL_PATH/policy"
   git -C "$VPP2_MODEL_PATH/policy" checkout 72c17acf022494ff63617be86079bb92e92f5bf8
   hf download Haodong082399/VPP2 --local-dir "$VPP2_MODEL_PATH" \
     --include 'checkpoints/joint2b_s100000/**' \
     --include 'checkpoints/Wan2.1-I2V-14B-480P/**'

资源根目录采用以下布局，子目录可以通过软链接复用已有资源：

.. code-block:: text

   vpp2/
   ├── policy/src/vpp2/policy.py
   └── checkpoints/
       ├── joint2b_s100000/
       │   ├── action.pt
       │   ├── video.pt
       │   └── dataset_stats.json
       └── Wan2.1-I2V-14B-480P/

按固定版本的 `推理环境说明 <https://github.com/roboterax/video-prediction-policy-2/blob/72c17acf022494ff63617be86079bb92e92f5bf8/docs/robodojo.md#policy-environment>`_ 安装模型依赖。设置 ``VPP2_MODEL_PATH`` 后，运行任务时会自动启动该模型。

CPU 卸载可以降低推理所需的显存。VPP2 将部分权重保存在主机内存中，用到时再加载到 GPU。默认模式 ``auto`` 会在 GPU 总显存低于 60 GiB 时启用卸载，VPP2 环境中需安装 ``accelerate``。

将 ``RPENT_VPP2_OFFLOAD`` 设为 ``cpu`` 可强制启用卸载，设为 ``none`` 可关闭。启动独立服务时，还可以用 ``--offload {auto,cpu,none}`` 覆盖环境变量。

.. dropdown:: 手动启动 VPP2 服务（:ref:`robodojo-experiment-reproduction` 必需，标准 ``rpent`` 可选）

   需要自行管理模型服务时，在模型环境中安装策略依赖和 RPent 核心包，然后在 RPent 源码目录中启动：

   .. code-block:: bash

      python -m components.models.vpp2.server --model-path /path/to/vpp2 \
        --host 127.0.0.1 --port 9201

   在 RPent／仿真环境的任务命令中添加 ``--am-endpoint socket://127.0.0.1:9201``。RPent 负责启动和关闭自己创建的模型进程；独立启动的服务由其启动者管理。远端部署见 :doc:`../guides/advanced_deployment`。

Awomo05 配置
~~~~~~~~~~~~

准备上面的 Awomo05 评测实现和配套权重。资源目录可以自行选择；以下以 ``/path/to/awomo05`` 为例，使用时替换为自己的目录：

.. code-block:: bash

   export AWOMO05_MODEL_PATH=/path/to/awomo05
   git clone --no-checkout https://github.com/RoboDojo-Benchmark/RoboDojo.git \
     "$AWOMO05_MODEL_PATH/policy"
   git -C "$AWOMO05_MODEL_PATH/policy" checkout 2184bf8844ea9d205382c4aefa3a694311418251
   git -C "$AWOMO05_MODEL_PATH/policy" submodule update --init XPolicyLab
   git -C "$AWOMO05_MODEL_PATH/policy/XPolicyLab" fetch origin 562c14cf08b9e6e411e7d76f192740afced77160
   git -C "$AWOMO05_MODEL_PATH/policy/XPolicyLab" checkout 562c14cf08b9e6e411e7d76f192740afced77160
   export AWOMO05_WEIGHTS="$AWOMO05_MODEL_PATH/checkpoints"
   bash "$AWOMO05_MODEL_PATH/policy/XPolicyLab/policy/Awomo05/download_weights.sh"

资源根目录采用以下布局，子目录可以通过软链接复用已有资源：

.. code-block:: text

   awomo05/
   ├── policy/
   │   ├── env_cfg/arx_x5.yml
   │   └── XPolicyLab/policy/Awomo05/model.py
   └── checkpoints/
       ├── model.pt
       ├── dataset_stats.json
       ├── flux2-klein-base-4b/
       ├── flux2-dev/
       └── Qwen3-VL-4B-Instruct/

按固定版本的 `推理环境说明 <https://github.com/XPolicyLab/XPolicyLab/blob/562c14cf08b9e6e411e7d76f192740afced77160/policy/Awomo05/README.md>`__ 安装模型依赖。设置 ``AWOMO05_MODEL_PATH`` 后，运行任务时会自动启动该模型。

.. dropdown:: 手动启动 Awomo05 服务（可选）

   需要自行管理模型服务时，在模型环境中安装策略依赖和 RPent 核心包，然后在 RPent 源码目录中启动：

   .. code-block:: bash

      python -m components.models.awomo05.server --model-path /path/to/awomo05 \
        --host 127.0.0.1 --port 9205

   在 RPent／仿真环境的任务命令中添加 ``--am-endpoint socket://127.0.0.1:9205``。RPent 负责启动和关闭自己创建的模型进程；独立启动的服务由其启动者管理。远端部署见 :doc:`../guides/advanced_deployment`。

SAM3 配置
---------

SAM3 用于物体分割。先在 `facebook/sam3 模型页面 <https://huggingface.co/facebook/sam3>`_ 申请访问权限，\
再下载 ``sam3.pt`` 并设置路径：

.. code-block:: bash

   hf download facebook/sam3 sam3.pt --local-dir /path/to/sam3
   export SAM3_CHECKPOINT_PATH=/path/to/sam3/sam3.pt

也可以从 `ModelScope <https://modelscope.cn/models/facebook/sam3>`_ 下载同一文件，\
再将 ``SAM3_CHECKPOINT_PATH`` 指向本地文件。

.. dropdown:: 手动启动 SAM3 服务（:ref:`robodojo-experiment-reproduction` 必需，标准 ``rpent`` 可选）

   运行 XPolicyLab 或跨任务复用同一 SAM3 进程时，先在 SAM3 所在的 Python 环境中导出 ``SAM3_CHECKPOINT_PATH``，再启动服务：

   .. code-block:: bash

      python -m components.models.sam3.server --transport socket \
        --host 127.0.0.1 --port 9200

   随后在 ``rpent`` 或 ``python -m robots.robodojo.xpolicylab`` 命令中添加 ``--sam3-endpoint socket://127.0.0.1:9200``。手动启动的服务需自行启停，RPent 不会自动关闭。

运行一个任务
------------

先按 :doc:`../guides/configure_planner` 选择并配置要使用的规划器和模型。以下以 Codex 为例，\
在运行任务的同一终端检查连接：

.. code-block:: bash

   rpent-check-llm --planner codex --model <planner-model> --json

将 ``<planner-model>`` 替换为所选模型名。配置好 VPP2 和 SAM3 后，在 seed 组 0、layout 0 上运行瓶子入桶任务。默认使用 Hugging Face 记忆；使用本地记忆的方法见下方“任务记忆与探索模式”。

.. code-block:: bash

   export ROBODOJO_PLACEMENT_SETTLE_STEPS=1000  # 推荐：让物体充分稳定；不设置时默认等待 20 步
   export OMNI_KIT_ACCEPT_EULA=YES  # 推荐用于首次非交互启动，提前接受 Kit 许可；已接受时可省略
   # Isaac Sim 启动需数十秒，首次运行还会编译 shader
   rpent --robot robodojo --am-backend vpp2 \
     --task put_bottles_into_dustbin --seed 0 --layout 0 \
     --planner codex --model <planner-model> --reasoning-effort medium \
     --max-turns 10000 --planner-timeout-s 1500 \
     --output-dir /path/to/run-output

如果 VPP2 安装在独立 Python 环境，完成上述环境变量设置后，使用以下命令。将 ``/path/to/vpp2-env/bin/python`` 替换为模型环境的 Python 路径，``/path/to/vpp2`` 替换为前文准备的 VPP2 资源根目录：

.. code-block:: bash

   rpent --robot robodojo --am-backend vpp2 \
     --am-python /path/to/vpp2-env/bin/python \
     --am-checkpoint /path/to/vpp2 \
     --task put_bottles_into_dustbin --seed 0 --layout 0 \
     --planner codex --model <planner-model> --reasoning-effort medium \
     --max-turns 10000 --planner-timeout-s 1500 \
     --output-dir /path/to/run-output

查看结果
--------

终端会显示服务启动信息、规划器输出和工具调用。运行结束后，查看 ``--output-dir`` 指定目录中的文件：

- ``result.json``：环境的任务成功判定及运行错误状态。
- ``states.json``：工具命令、执行结果及同帧观测记录。
- 各相机逐步保存的 RGB、米制深度、标定和世界坐标三维图。
- ``videos/``：头部、左腕和右腕相机的视频。
- ``robodojo_env_server.log``、``sam3_server.log``、``robodojo_vpp2_server.log`` 或 ``robodojo_awomo05_server.log``：\
  本地启动服务的日志和报错信息。
- ``run.log`` 和 ``transcript_*.json``：主进程日志、规划器对话和错误。

先检查 ``environment_result_available=true`` 和\
``agent_error_present=false``，再看 ``success`` 是否为 ``true``。该字段记录 RoboDojo 的原生任务判定，\
``finish`` 用于结束规划循环。

未指定输出目录时，结果保存在 ``logs/<timestamp>_robodojo_<task>_s<seed>_l<layout>/``。并发运行应使用不同目录。\
实时查看方式见 :doc:`../guides/dashboard`。

``score`` 记录原生任务进度分数，范围为 0–100。成功回合记为 100；失败回合使用原生阶段分数，没有阶段评分的任务记为 0。该分数用于结果统计，不提供给规划器。``score_available=false`` 且 ``score=null`` 表示未取得分数；读取失败时还会记录 ``score_error``。``eval-fair`` 模式禁止访问评测结果，因此不提供 ``score``。

任务记忆与探索模式
------------------

任务记忆和探索模式的用法见 :doc:`../guides/memory`。

评测时，规划器以只读方式使用记忆库。它参考同一任务版本在 seed 0、布局 0 上生成的 JSON 任务记录和 JSONL 动作序列，也会参考同类任务经验（``task-family/``）和相关的通用经验（``global/``）。普通版和 ``*_random`` 版分别使用各自的参考文件。缺少参考文件时，规划器会记录缺失项，再根据当前观测继续执行。其他场景的探索记录可以保留为经验，默认不写入评测提示词。

用本地记忆运行评测：

.. code-block:: bash

   rpent --robot robodojo --am-backend vpp2 \
     --task stack_blocks --seed 1 --layout 0 \
     --planner codex --model <planner-model> --reasoning-effort low \
     --memory-profile local --memory-dir /path/to/robodojo-memory \
     --max-turns 10000 --max-episode-steps 10000 --planner-timeout-s 4800 \
     --output-dir /path/to/eval-output

使用已发布的 Hugging Face 记忆时，将本地记忆参数替换为 ``--memory-profile hf`` 和 ``--memory-repo RLinf/RPent-memory@COMMIT_SHA``。RPent 从指定数据集版本的 ``robodojo/`` 目录读取记忆；将 ``COMMIT_SHA`` 替换为要使用的数据集提交 SHA。来源选择见 :doc:`../guides/memory`，发布流程见 :doc:`../development/memory`。

探索模式在同一任务、seed 组和 layout 上反复尝试，默认最多运行 3 个规划会话，每个会话最多尝试 5 次。工作笔记和待整理的经验保存在本地。环境判定任务成功后，不再启动后续会话。按前文配置服务后，执行：

.. code-block:: bash

   rpent --robot robodojo --am-backend vpp2 \
     --task stack_blocks --seed 0 --layout 0 --explore \
     --planner codex --model <planner-model> --reasoning-effort low \
     --memory-dir /path/to/robodojo-memory \
     --explore-sessions 3 --explore-attempts-per-session 5 \
     --max-turns 10000 --max-episode-steps 10000 --planner-timeout-s 4800 \
     --output-dir /path/to/explore-output

使用 ``--task stack_blocks_random`` 探索保存好的随机化版本。``--random`` 参数会生成新场景，因此探索模式不支持它。两个示例中的 ``--max-episode-steps 10000`` 都不会提高任务自身的原生动作步数上限。``--planner-timeout-s`` 限制每个规划会话的总耗时，包括模型推理和工具调用。

探索结束后，检查以下本地产物：

- ``task-specific/``：成功尝试的 JSON 任务记录和配套 JSONL 动作序列，包含返回掩码且未报错的 SAM3 调用。仍需查看掩码叠加图，确认选中的是目标物体。
- ``task-family/``、``global/`` 和 ``MEMORY.md``：通过校验并合并的任务经验、通用经验及索引。
- 运行输出中的失败记录，以及 ``_internal/inbox/<cell>/wip/`` 中的工作笔记。草稿合并后，工作笔记移至 ``_internal/merged/<cell>/wip/``。

探索正常结束且无智能体执行错误时，默认自动合并本地经验；使用 ``--no-auto-merge-memory`` 可将草稿和工作笔记保留在 inbox 中供手动审核。合并只更新本地文件，不会上传到 Hugging Face。随后用上面的评测命令指向同一个记忆目录即可。记忆使用方式见 :doc:`../guides/memory`，发布流程及完整目录结构见 :doc:`../development/memory`。

常用参数
--------

以下参数适用于 ``rpent --robot robodojo``。默认由 RPent 在当前 Python 环境中启动仿真环境、SAM3 和所选 VLA 模型服务。如果仿真环境或动作模型安装在独立环境中，分别使用 ``--sim-python`` 或 ``--am-python`` 指定对应的 Python 解释器。

使用 ``--task`` 选择任务。固定场景通过 ``--seed`` 选择官方布局组，通过 ``--layout`` 选择组内布局，两者默认均为 ``0``。例如，``--task stack_blocks --seed 0 --layout 2`` 使用第 0 组的第 2 个布局。需要随机生成场景时，添加 ``--random``，此时 ``--layout`` 不生效。

- ``--env-cuda-device``、``--am-cuda-device``、``--sam3-cuda-device``：分别选择本地服务的 GPU；省略时回退到 ``--cuda-device``，再沿用 ``CUDA_VISIBLE_DEVICES``。
- ``--am-backend``：选择动作模型，支持 ``vpp2``\ （默认）或 ``awomo05``。
- ``--am-checkpoint``：指向包含 ``policy/`` 和 ``checkpoints/`` 的资源根目录，覆盖所选后端的 ``VPP2_MODEL_PATH`` 或 ``AWOMO05_MODEL_PATH``。
- ``--env-endpoint``、``--sam3-endpoint``、``--am-endpoint``：连接已有 RPent RPC 服务；VLA 协议必须匹配所选后端。
- ``--source-root``：使用本地 RoboDojo 源码替代包内源码。

子服务继承当前终端的环境变量；CLI 不会自动读取 ``config/runtime.env``。\
完整参数可运行 ``rpent --robot robodojo --help`` 查看。

工具
----

规划器会自动选择工具，并在动作后检查新的观测。用户通过 ``--am-backend`` 选择动作模型，可在 ``transcript_*.json`` 中查看实际调用。

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - 工具
     - 用途
   * - ``vpp2_act``
     - 使用 VPP2 执行规划器给出的子任务，例如抓取指定物体。
   * - ``awomo05_act``
     - 使用 Awomo05 执行环境的完整任务指令，不接收改写的子任务。
   * - ``view_env_state``、``render``
     - 查看已保存的图像和状态，或刷新观测。
   * - ``segment``、``back_project``
     - 用 SAM3 分割物体，再将选定像素转换为三维位置。
   * - ``sample_world_xyz``、``query_world_map``
     - 查询图像中指定像素或区域的三维表面位置。
   * - ``move_to``、``rotate_wrist``
     - 将指定手臂移动到目标位姿，或绕世界 Z 轴调整朝向。
   * - ``set_gripper``、``release``
     - 调整夹爪开合或释放物体。0 为闭合，1 为打开；中间值是归一化目标，不是物理宽度。

两个后端都支持观测和动作原语，只提供所选后端的策略工具。评测不提供 ``reset``；探索模式可重置同一场景后重试。

排查任务结果时，先查看 ``result.json`` 和视频，再结合工具调用记录定位问题：

- 预算是否耗尽：``episode_status.remaining_steps`` 是观测保存时的剩余动作步数，``step_limit`` 是总上限。顶层 ``step`` 只是观测编号；读取和查询观测不消耗动作步数。
- 动作是否有效：``completed`` 只表示指令执行完毕，不保证抓稳或到位。检查图像、实际执行步数 ``executed_steps`` 和停止原因 ``stop_reason``，不要把工具调用成功当成任务成功。
- 是否遇到服务故障：若执行状态不确定，先检查日志和最新观测，不要直接重发运动命令。若策略历史失效，探索模式需 ``reset``，评测需另起回合才能恢复策略调用。

自定义动作的参数和返回值见 `运动工具 <https://github.com/RLinf/RPent/blob/main/robots/robodojo/primitives.py>`_ 与 `感知工具 <https://github.com/RLinf/RPent/blob/main/robots/robodojo/tools.py>`_。坐标系、夹持点和运动约束见 `机器人操作指南 <https://github.com/RLinf/RPent/blob/main/robots/robodojo/guides/GUIDE_RPENT.md>`_。

.. _robodojo-experiment-reproduction:

实验复现
--------

:doc:`RPent 排行榜 <../leaderboard/performance>` 收录的 RoboDojo 评测成绩来自 seed 1 的 1,700 个回合，总体成功率为 74.44%，平均进度分为 79.83。在指定任务和布局上调试策略时，通常可直接使用 ``rpent --robot robodojo``。榜单实验使用 RoboDojo 官方评测客户端评分，因此复现时要通过统一策略接口 `XPolicyLab <https://github.com/XPolicyLab/XPolicyLab>`_ 将 RPent 接入该客户端，再用官方脚本汇总四个维度的成绩。

复现使用 VPP2 和 SAM3（不支持 Awomo05），默认从 Hugging Face 下载固定版本的任务记忆。

单回合验证
~~~~~~~~~~

1. **准备运行环境和规划器。** 在 RPent 仓库中按 `安装与资源准备`_ 激活 ``robot-robodojo`` 环境，确认命令行能运行录制视频所需的 ``ffmpeg``。按 :doc:`../guides/configure_planner` 配置 Codex 凭据，再用 ``rpent-check-llm --planner codex --model gpt-6.2-astra`` 检查连接。首次以非交互方式启动 Isaac Sim 前，运行 ``export OMNI_KIT_ACCEPT_EULA=YES``。
2. **准备仿真资源和评测客户端。** 按 `下载仿真资源`_ 下载资源并设置 ``ROBODOJO_ASSETS_ROOT``，然后按下面的说明检出源码、生成 cuRobo 配置并开启相机输出。这些配置只需做一次。

   .. dropdown:: 配置 RoboDojo 官方评测客户端

      将 ``ROBODOJO_ROOT`` 设为新建源码目录的路径。以下命令检出 RoboDojo 和 XPolicyLab 子模块，并链接已下载的资源。

      .. code-block:: bash

         export ROBODOJO_ROOT=/path/to/RoboDojo
         git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git "$ROBODOJO_ROOT"
         git -C "$ROBODOJO_ROOT" fetch origin pull/87/head:pr-87
         git -C "$ROBODOJO_ROOT" checkout 688dd74fed9be3b1dd76ad4cd459c0a3e7f83ec5
         git -C "$ROBODOJO_ROOT" submodule update --init XPolicyLab
         git -C "$ROBODOJO_ROOT/XPolicyLab" fetch origin 5d0be1499634d3176258c8f2e31f5fe816497b0a
         git -C "$ROBODOJO_ROOT/XPolicyLab" checkout 5d0be1499634d3176258c8f2e31f5fe816497b0a
         ln -s "$ROBODOJO_ASSETS_ROOT/Assets" "$ROBODOJO_ROOT/Assets"

      在资源的最终挂载位置开启写权限，生成本地运动规划所需的 ``Assets/Robots/x5/curobo.yml``。

      .. code-block:: bash

         (cd "$ROBODOJO_ASSETS_ROOT" && \
           python "$ROBODOJO_ROOT/utils/update_embodiment_config_path.py")

      在 RoboDojo 源码目录中修改两处相机配置，开启深度图和标定参数输出。

      - 在 ``env_cfg/arx_x5.yml`` 的 ``observation.vision`` 下，将 ``depth``、``intrinsic_matrix`` 和 ``extrinsic_matrix`` 设为 ``true``，并保留 ``approximate_depth: false``。
      - 在 ``env_cfg/camera/camera_config.yml`` 的 ``annotator`` 下，为 ``cam_head``、``cam_left_wrist`` 和 ``cam_right_wrist`` 分别设置 ``enabled: true``，取消注释各自的 ``distance_to_image_plane_capture`` 配置块，并保留 ``type: distance_to_image_plane`` 和 ``device: cpu``。

3. **启动 VPP2 和 SAM3。** 在单独的终端中按 `VPP2 配置`_ 启动动作模型服务（端口 9201），再另开终端按 `SAM3 配置`_ 启动感知服务（端口 9200）。评测期间保持两个服务运行。
4. **运行一个回合。** 回到第 1 步的终端，运行 ``stack_bowls``，指定一个尚不存在的输出目录。

   .. code-block:: bash

      python -m robots.robodojo.xpolicylab \
        --runtime-root "$ROBODOJO_ROOT" --task stack_bowls --seed 1 --layouts 0 \
        --am-endpoint socket://127.0.0.1:9201 --sam3-endpoint socket://127.0.0.1:9200 \
        --planner codex --model gpt-6.2-astra \
        --reasoning-effort high --timeout 4800 --output-dir ./runs/stack-bowls-s1-l0

开始批量评测前，打开输出目录中的 ``result-check.json``。确认 ``videos_complete`` 为 ``true``，即三路相机录像齐全。

完整批量运行
~~~~~~~~~~~~

单回合验证通过后，用以下命令评测全部四个维度。示例中的 ``--worker 0:0`` 表示评测客户端和本地运动规划都使用 0 号 GPU。

.. code-block:: bash

   python -m robots.robodojo.xpolicylab \
     --runtime-root "$ROBODOJO_ROOT" \
     --dimensions generalization precision memory long-horizon --seed 1 \
     --worker 0:0 --am-endpoint socket://127.0.0.1:9201 \
     --sam3-endpoint socket://127.0.0.1:9200 \
     --planner codex --model gpt-6.2-astra --reasoning-effort high \
     --timeout 4800 --output-dir ./runs/robodojo-s1

汇总结果
~~~~~~~~

整个批次完成后，可在输出目录的 ``official-results/_summary.md`` 查看官方汇总表。核对单个回合和批次结果时，可查看以下文件。

.. code-block:: text

   runs/stack-bowls-s1-l0/
   ├── result-check.json
   ├── manifest.json
   └── episodes/<tag>/<attempt>/report.json

   <result_dir>/
   └── _result.json

   # 完整批次结束后
   runs/robodojo-s1/
   └── official-results/_summary.md

.. list-table::
   :header-rows: 1

   * - 文件
     - 查看内容
   * - ``result-check.json``
     - 记录已核验的布局和回合结果。``"videos_complete": true`` 表示三路录像齐全。
   * - ``manifest.json``
     - 查看 ``result_dir`` 字段，可找到官方结果和录像所在的目录。
   * - ``_result.json``
     - 官方评测器给出的各回合成功判定和进度分。
   * - ``report.json``
     - 本回合的规划器执行结果。
   * - ``_summary.md``
     - 整个批次完成后生成的官方汇总表。

如需重新生成已完成批次的汇总表，运行以下命令。

.. code-block:: bash

   python -m robots.robodojo.xpolicylab \
     --runtime-root "$ROBODOJO_ROOT" --summarize --output-dir ./runs/robodojo-s1

任务中断、回合记录不全或记录之间不一致时，批次不会自动生成汇总表。补跑和合并结果见下方示例。

.. dropdown:: 回合选取规则与 ``deposit_coin`` 备用布局

   官方评测器判为失败的回合也计入成绩。XPolicyLab 运行器不会自动重试失败回合。若官方评测器没有给出结果，换一个新的 ``--output-dir`` 重试一次。同一任务变体、seed 和布局只计入一次。若重试后仍因基础设施故障拿不到结果，按编号选用下一个已发布的备用布局。入榜的 1,700 个回合中，1,236 个回合成功，464 个回合失败，规划超时和基础设施错误均为 0。

   原始实验中，``deposit_coin`` 的布局 4、10、23 未通过初始化稳定性检查（``UnStableError``），重试后仍未得到评测结果。实验改用备用布局 50、51、52。以下命令通过 ``--layouts`` 指定入榜的全部 50 个布局。

   .. code-block:: bash

      python -m robots.robodojo.xpolicylab \
        --runtime-root "$ROBODOJO_ROOT" --task deposit_coin --seed 1 \
        --layouts 0-3,5-9,11-22,24-52 \
        --am-endpoint socket://127.0.0.1:9201 --sam3-endpoint socket://127.0.0.1:9200 \
        --planner codex --model gpt-6.2-astra \
        --reasoning-effort high --timeout 4800 --output-dir ./runs/deposit-coin-s1-50

   失败的布局编号可能随环境变化。前文下载的仿真资源已包含此任务在 seed 1 下的备用布局 50–59。若某个布局重试后仍无评测结果，按编号选用下一个尚未使用的备用布局，并更新 ``--layouts``。

   上例共选取 50 个布局，沿用默认的 ``eval_nums: 50`` 即可。若要在一次运行中评测 53 个布局，可在 ``$ROBODOJO_ROOT/task/RoboDojo/config/_task.yml`` 的 ``tasks`` 下临时调整回合数上限，运行后恢复原配置。

   .. code-block:: yaml

      deposit_coin:
        eval_nums: 53

   汇总全部 46 个任务变体时，先新建一个空目录，如 ``./runs/combined``。各任务的清单位于 ``./runs/robodojo-s1/<task>/manifest.json``。单独补跑的任务使用补跑目录中的清单，例如上例中的 ``./runs/deposit-coin-s1-50/manifest.json``。每份清单的 ``result_dir`` 指向 ``_result.json`` 所在的目录。将整个目录链接为 ``./runs/combined/<task>``。

   .. code-block:: bash

      python -m robots.robodojo.xpolicylab --runtime-root "$ROBODOJO_ROOT" \
        --summarize --seed 1 --output-dir ./runs/combined

seed 1 榜单成绩
~~~~~~~~~~~~~~~~~~~

本次评测覆盖 34 个基础任务，未纳入 8 个开放任务。12 个泛化任务各有标准和随机两个版本，每个版本评测 25 个布局。精细操作有 8 个任务，记忆有 6 个，长程任务有 8 个，每个任务评测 50 个布局。每个任务沿用官方的动作步数上限。

成功率按官方评测器对各回合的成功判定计算，进度分取值为 0–100。泛化成绩合并标准和随机两个版本，总体成绩取四个维度的等权平均值。

.. list-table::
   :header-rows: 1

   * - 评测分项
     - 回合数
     - 成功率
     - 平均进度分
   * - 总体
     - 1,700
     - 74.44%
     - 79.83
   * - 泛化
     - 600
     - 69.00%
     - 73.22
   * - 标准泛化
     - 300
     - 79.67%
     - 82.88
   * - 随机泛化
     - 300
     - 58.33%
     - 63.55
   * - 精细操作
     - 400
     - 75.75%
     - 79.44
   * - 记忆
     - 300
     - 93.00%
     - 93.05
   * - 长程任务
     - 400
     - 60.00%
     - 73.61

.. dropdown:: XPolicyLab 运行器参数

   - ``--worker ENV_GPU:POLICY_GPU`` 中，冒号左侧指定官方评测器使用的 GPU，右侧指定本地 cuRobo 运动规划使用的 GPU。VPP2 使用启动服务时指定的 GPU。要并行运行多个 worker，可多次传入 ``--worker``。
   - ``--dry-run`` 只检查运行环境和批次配置，不创建输出目录。省略 ``--memory-dir`` 时仍会下载任务记忆。
   - ``--resume`` 校验已完成的任务，继续运行尚未开始的任务。失败或中断的任务需要另选输出目录重跑。

   .. list-table::
      :header-rows: 1
      :widths: 28 18 54

      * - 参数
        - 默认值
        - 说明与适用模式
      * - ``--runtime-root PATH``
        - 必填
        - 包含 ``XPolicyLab/`` 和 ``Assets/`` 的 RoboDojo 修正版本目录（所有模式）。
      * - ``--task TASK`` / ``--dimensions ...`` / ``--summarize``
        - 三选一必填
        - 分别用于运行单个任务、按维度批量评测或重新生成汇总表。可选维度为 ``generalization``、``memory``、``long-horizon`` 和 ``precision``。
      * - ``--tasks TASK [...]``
        - 维度内全部任务
        - 在所选 ``--dimensions`` 范围内进一步限定任务列表（仅批量模式）。
      * - ``--seed N``
        - ``1``
        - 选择布局组。重新汇总时，默认沿用该批次保存的 seed。
      * - ``--layouts SPEC`` / ``--episodes N``
        - 官方默认布局
        - 两者只能选一个。用 ``--layouts`` 选择全部布局（``all``）、编号区间（如 ``0-9``）或指定编号（如 ``2,7``）。用 ``--episodes`` 运行前 ``N`` 个官方布局。
      * - ``--am-endpoint URI``
        - 评测必填
        - 运行中的 VPP2 RPC 服务地址（``--task`` 和 ``--dimensions`` 必填；仅支持 VPP2）。
      * - ``--sam3-endpoint URI``
        - 未设置
        - 运行中的 SAM3 RPC 服务地址（运行器本身可选；启用物体分割与复现排行榜结果时必需）。
      * - ``--memory-dir PATH`` / ``--memory-revision SHA``
        - 固定 HF 快照
        - 指定本地记忆副本中的 ``robodojo/`` 目录，或在自动拉取时覆盖 ``RLinf/RPent-memory`` 的 40 位提交 SHA。
      * - ``--output-dir PATH``
        - 必填
        - 规划器产物、清单与汇总表的输出目录（新运行必须指向尚不存在的目录）。
      * - ``--planner`` / ``--model`` / ``--reasoning-effort``
        - ``codex`` / ``gpt-6.2-astra`` / ``high``
        - 规划器后端（``api``、``claude_code``、``codex``、``gemini_cli``、``opencode``）、模型名称及推理强度。五种后端均可设置推理强度，``codex`` 和 ``api`` 默认为 ``high``，其余默认为 ``none``。
      * - ``--timeout N`` / ``--max-turns N``
        - ``4800`` / ``10000``
        - 单回合规划时长上限（秒）与工具调用轮数上限。
      * - ``--record-trajectory``
        - ``false``
        - 保存回合报告时一并记录规划器轨迹。
      * - ``--env-cuda-device`` / ``--policy-cuda-device``
        - ``CUDA_VISIBLE_DEVICES`` 首卡（默认 ``0``）
        - 单任务或单 worker 批次中，分别指定官方评测器和本地 cuRobo 运动规划使用的 GPU。
      * - ``--worker ENV_GPU:POLICY_GPU`` / ``--dry-run`` / ``--resume``
        - 单 worker / ``false``
        - 仅用于批量评测。三个参数分别指定 worker 使用的 GPU、检查配置和继续运行尚未开始的任务。

.. dropdown:: 实验配置与版本

   各任务输出目录中的 ``manifest.json`` 记录本次评测使用的 RPent、RoboDojo 和 XPolicyLab 提交号。同目录下的补丁文件保存了相机配置等本地改动。

   .. list-table::
      :header-rows: 1
      :widths: 26 74

      * - 项目
        - 配置或版本
      * - 规划器与模型
        - Codex 规划器，GPT-6.2 Astra，推理强度为 ``high``
      * - 动作与感知
        - ARX-X5 上使用 VPP2（冻结的 100k 权重）和 SAM3
      * - 已发布的记忆库
        - ``RLinf/RPent-memory``，提交 ``da70381c8b105a191d353acf9f5fcb095f89b5c8``
      * - RoboDojo 基础提交
        - ``RoboDojo-Benchmark/RoboDojo`` 的 ``main`` 分支，提交 ``f57e1633ffed59761bc8e568cfe7530c4b33381c``
      * - RoboDojo 修正版本
        - `RoboDojo PR #87 <https://github.com/RoboDojo-Benchmark/RoboDojo/pull/87>`_ 的 ``688dd74fed9be3b1dd76ad4cd459c0a3e7f83ec5`` 提交，基于上一行提交构建
      * - 策略接入接口（XPolicyLab）
        - ``XPolicyLab`` 子模块，来自 ``XPolicyLab/XPolicyLab`` 仓库提交 ``5d0be1499634d3176258c8f2e31f5fe816497b0a``
      * - XPolicyLab 运行器
        - ``main`` 分支上的 ``python -m robots.robodojo.xpolicylab``
      * - 2026 年 11 月榜单成绩
        - `RPent PR #360 <https://github.com/RLinf/RPent/pull/360>`_ 的提交 ``442aeac55821f50410de422c3dc1d7e56fa0ba07``

常见问题
--------

.. _robodojo-local-nvidia-assets:

场景素材加载失败
~~~~~~~~~~~~~~~~

部分 NVIDIA 场景素材默认联网加载。若 ``robodojo_env_server.log`` 中显示相关素材下载失败，请先检查网络；离线运行时，按下方步骤准备本地素材。场景能正常加载时可跳过。

.. dropdown:: 离线素材准备

   以下步骤用于准备 ``Assets/Isaac/5.0`` 路径对应的本地资源。完整资产包的三个分卷合计约 150 GB，并非单个 RoboDojo 场景所需的下载量；\
   合并和解压还需额外空间。离线机器可先在能联网的机器上下载，再将分卷复制到 ``/path/to/nvidia-assets``。

   .. code-block:: bash

      mkdir -p /path/to/nvidia-assets

      # 下载三个分卷，已有下载可断点续传
      wget -c -P /path/to/nvidia-assets \
        https://download.isaacsim.omniverse.nvidia.com/isaac-sim-assets-complete-5.0.0.zip.001 \
        https://download.isaacsim.omniverse.nvidia.com/isaac-sim-assets-complete-5.0.0.zip.002 \
        https://download.isaacsim.omniverse.nvidia.com/isaac-sim-assets-complete-5.0.0.zip.003

      # 合并并解压，保留 Assets/Isaac/5.0 目录结构
      cat /path/to/nvidia-assets/isaac-sim-assets-complete-5.0.0.zip.001 \
          /path/to/nvidia-assets/isaac-sim-assets-complete-5.0.0.zip.002 \
          /path/to/nvidia-assets/isaac-sim-assets-complete-5.0.0.zip.003 \
        > /path/to/nvidia-assets/isaac-sim-assets-complete-5.0.0.zip
      unzip /path/to/nvidia-assets/isaac-sim-assets-complete-5.0.0.zip -d /path/to/nvidia-assets

      test -d /path/to/nvidia-assets/Assets/Isaac/5.0/Isaac
      test -d /path/to/nvidia-assets/Assets/Isaac/5.0/NVIDIA

   在运行 RPent 的终端中设置以下变量，再运行任务：

   .. code-block:: bash

      export ROBODOJO_USD_ASSET_PREFIX=/path/to/nvidia-assets

   设置后，RoboDojo 从本地读取路径匹配的 5.0 版资源。其他在线资源如果仍然加载失败（如 ``Assets/Isaac/5.1`` 下的资源），请另外下载对应版本并配置本地路径，见 `NVIDIA 本地资产说明 <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_faq.html#isaac-sim-setup-assets-content-pack>`_。

精简 Linux 容器缺少 libXt.so.6
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

在精简版 Ubuntu 或 Docker 容器中，``robodojo_env_server.log`` 可能在加载 Isaac Sim MaterialX 插件（``libMaterialXRenderHw.so``、``libMaterialXRenderGlsl.so``、``libusd_usdBakeMtlx.so``）时报错 ``libXt.so.6: cannot open shared object file``。在宿主机或容器镜像中安装 ``libxt6`` 即可解决：

.. code-block:: bash

   apt-get update && apt-get install -y libxt6
