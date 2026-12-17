RoboDojo
========

.. figure:: https://media.luminis-sim.com/media/home/teaser.png
   :alt: RoboDojo 仿真与真机基准概览
   :width: 90%
   :align: center

   RoboDojo 仿真与真机基准概览。图片来源：`RoboDojo 项目 <https://robodojo-benchmark.com/>`_。

使用 RPent 在 RoboDojo 仿真环境中运行双臂桌面操作任务。仿真器基于 Isaac Sim / IsaacLab，使用双臂 ARX-X5。RPent 支持 VPP2 和 Awomo05 动作模型，并提供运动 Primitive 与 SAM3 物体分割工具。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型

      解析式 Primitive 和 VPP2（默认）、Awomo05。Lento 不需要动作模型。

   .. grid-item-card:: 规划器

      ``api``、``claude_code``、``codex``、``gemini_cli``、``opencode``、``stateless``\ （Lento）

   .. grid-item-card:: 任务

      瓶子入桶、笔筒整理、碗堆叠等桌面操作。

   .. grid-item-card:: 硬件

      Linux、NVIDIA GPU；Python 3.11；Isaac Sim 5.1。

任务
~~~~

`RoboDojo 仿真任务目录 <https://robodojo-benchmark.com/doc/sim-tasks/>`_ 将 42 个基准任务分为五类能力：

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

.. note::

   :ref:`Lento 模式 <robodojo-lento>` 下，代码规划器不调用动作模型，改为调用 ``robo.move_pose``、``robo.move_delta``、``robo.set_gripper``、``robo.ground``、``robo.parallel`` 和 ``robo.finish``。与使用动作模型时一样，任务是否成功以 RoboDojo 原生成功判定为准；Lento 在每次运动结束后、调用 ``robo.finish`` 时和运行结束时各检查一次。

安装与资源准备
--------------

NVIDIA 驱动版本建议参考 `Isaac Sim 5.1 官方系统要求 <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_。\
宿主机还需具备构建 cuRobo 所需的 CUDA toolkit/NVCC 和编译工具链。创建 ``robot-robodojo`` 环境：

.. code-block:: bash

   ./rpent-install.sh install robot-robodojo --venv .venv-robodojo
   source .venv-robodojo/bin/activate

该命令会安装 RoboDojo 仿真运行时、SAM3 与动作模型客户端依赖（含 VPP2、Awomo05 客户端与 Pi0.5 VLA 支持）。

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

当前固定的 IsaacLab 版本需要 editable 安装，才能找到扩展配置。克隆到一个可写目录，并在同一环境中执行：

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

生成机器人配置，使其指向本机资源目录：

.. code-block:: bash

   python - <<'PY'
   import os
   import runpy
   from robodojo_runtime import source_root

   script = source_root() / "utils/update_embodiment_config_path.py"
   os.chdir(os.environ["ROBODOJO_ASSETS_ROOT"])
   runpy.run_path(str(script), run_name="__main__")
   PY
   test -s "$ROBODOJO_ASSETS_ROOT/Assets/Robots/x5/curobo.yml"

首次下载或移动资源目录后执行一次。该命令从 ``*_tmp.yml`` 模板重新生成 ``*.yml``，会覆盖已有配置。

场景引用的部分 NVIDIA 素材默认在线加载。离线运行或相关资源持续加载失败时，参见文末的 :ref:`robodojo-local-nvidia-assets`。

VLA 配置
--------

.. note::

   Lento 不需要动作模型和 SAM3，可以跳过下面的配置，直接阅读 :ref:`robodojo-lento`。

配置一个动作模型。下文首次运行示例使用默认的 VPP2。选择 Awomo05 时，在运行命令中添加 ``--am-backend awomo05``。模型实现与权重如下：

- VPP2：官方 `VPP2 RoboDojo 实现 <https://github.com/roboterax/video-prediction-policy-2/tree/72c17acf022494ff63617be86079bb92e92f5bf8>`_，以及 `Haodong082399/VPP2 <https://huggingface.co/Haodong082399/VPP2>`_ 发布的配对 100k 权重。
- Awomo05：`官方实现 <https://github.com/Awomo-WestlakeDI/Awomo-0.5>`_、`XPolicyLab RoboDojo 评测适配器 <https://github.com/XPolicyLab/XPolicyLab/blob/562c14cf08b9e6e411e7d76f192740afced77160/policy/Awomo05/README.md>`__，以及 `Auwomo/Awomo-0.5-Robodojo 权重与配套统计文件 <https://huggingface.co/Auwomo/Awomo-0.5-Robodojo>`_。

模型依赖需按对应的推理环境说明单独安装。默认由 RPent 使用当前 Python 环境自动启动和关闭模型服务，模型在单张 GPU 上完整加载。若模型安装在独立 Python 环境，在 ``rpent`` 任务启动命令中添加 ``--am-python`` 指定该环境的 Python 路径，并通过 ``--am-checkpoint`` 指定模型目录。完整示例见下方“运行一个任务”。

VPP2 配置
~~~~~~~~~

准备上面的 VPP2 实现和配对权重。资源目录可以自行选择；以下以 ``/path/to/vpp2`` 为例，使用时替换为自己的目录：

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

.. dropdown:: 手动启动 VPP2 服务（可选）

   需要自行管理模型服务时，在模型环境中安装策略依赖和 RPent 核心包，然后在 RPent 源码目录中启动：

   .. code-block:: bash

      python -m components.models.vpp2.server --model-path /path/to/vpp2 \
        --host 127.0.0.1 --port 9201

   在 RPent／仿真环境的任务命令中添加 ``--am-endpoint socket://127.0.0.1:9201``。RPent 负责启动和关闭自己创建的模型进程；独立启动的服务由其启动者管理。远端部署见 :doc:`../guides/advanced_deployment`。

Awomo05 配置
~~~~~~~~~~~~

准备上面的 Awomo05 评测实现和配对权重。资源目录可以自行选择；以下以 ``/path/to/awomo05`` 为例，使用时替换为自己的目录：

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

运行一个任务
------------

先按 :doc:`../guides/configure_planner` 选择并配置要使用的 planner 和模型。以下以 Codex 为例，\
在运行任务的同一终端检查连接：

.. code-block:: bash

   rpent-check-llm --planner codex --model <planner-model> --json

将 ``<planner-model>`` 替换为所选模型名。配置好 VPP2 和 SAM3 后，在 seed 组 0、layout 0 上运行瓶子入桶任务。默认使用 Hugging Face 记忆；使用本地记忆的方法见下方“任务记忆与探索模式”。

.. code-block:: bash

   # 使用当前环境中安装的 RLinf 集成。
   export RPENT_RLINF_ROOT="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"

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

.. _robodojo-lento:

用 Lento 控制 X5 双臂
~~~~~~~~~~~~~~~~~~~~~

Lento 让规划器直接用 Python 代码控制 X5 双臂，不需要 VPP2、Awomo05 或 SAM3。沿用上文准备好的 RoboDojo 环境和场景资源，保持 ``ROBODOJO_ASSETS_ROOT`` 指向包含 ``Assets/`` 的目录，并按 :ref:`pyrua-sandbox` 安装 ``nono``。然后按 `RUAInfer 快速开始 <https://rlinf.github.io/RUAInfer/zh/rst_source/get_started/quickstart.html>`_ 启动 RUAInfer，确保它提供 API 规划器、Molmo 定位和 FastPerception 分割服务，再运行 ``general_pickup`` 任务：

.. code-block:: bash

   export RUAINFER_URL=http://127.0.0.1:18080
   # 使用当前环境中安装的 RLinf 集成
   export RPENT_RLINF_ROOT="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
   export OMNI_KIT_ACCEPT_EULA=YES  # 首次非交互启动时建议设置
   rpent --robot robodojo --task general_pickup --seed 0 --layout 0 \
     --planner stateless --stateless-backend api --policy-mode code \
     --code-api lento --no-am --pointing-mode molmo --map \
     --ruainfer-url "$RUAINFER_URL" \
     --arm right --max-turns 30 \
     --output-dir logs/robodojo-lento

仿真环境启动时会校验 X5 腕部连杆和夹指几何参数。Molmo 定位（``--pointing-mode molmo``）和语义地图（``--map``）默认开启。常用的调整如下：

- **观察器**：只要 RUAInfer 提供观察器，RPent 就会自动开启异步观察器。保留 ``--ruainfer-url`` 又想关闭观察器时，加上 ``--no-async-observer``。
- **语义地图**：把 ``--map`` 换成 ``--no-map`` 即可关闭地图，此时不需要 FastPerception。
- **默认手臂**：单臂动作默认使用右臂，把 ``--arm right`` 换成 ``--arm left`` 可改用左臂。

.. dropdown:: 可选：直连服务或独立的仿真环境

   - **直连服务**：用 ``--planner-url``、``--planner-model`` 和 ``--grounder-url`` 替换 ``--ruainfer-url "$RUAINFER_URL"``，开启地图时再加上 ``--segmenter-url``。如需异步观察器，还要传入 ``--async-observer``、``--observer-url`` 和 ``--observer-model``。
   - **独立的仿真环境**：Isaac Sim 和 RoboDojo 装在其他 Python 环境中时，用 ``--sim-python`` 传入它的解释器。

Lento 的位姿以两指之间的中心点为准，该点位于腕部前方 145 mm。Molmo 在头部和腕部相机画面中定位可见表面。X5 没有接触传感器，规划器根据画面和实测的夹指位置判断是否抓稳。

Lento 的 Python 接口还提供 ``robo.parallel``，可在同一个控制流中为左右臂各执行一个动作。两条路径都规划完成后双臂才开始运动，先走完的手臂保持最后一个目标。路径规划不检查双臂之间的碰撞。

查看结果
--------

终端会显示服务启动信息、planner 输出和工具调用。运行结束后，查看 ``--output-dir`` 指定目录中的文件：

- ``result.json``：环境的任务成功判定及运行错误状态。
- ``states.json``：工具命令、执行结果及同帧观测记录。
- 各相机逐步保存的 RGB 图像。标准 VLA 流程还会保存深度、标定和世界坐标三维图；Lento 只把深度和标定数据保留在内存中。
- ``videos/``：头部、左腕和右腕相机的视频。
- ``robodojo_env_server.log``、``sam3_server.log``、``robodojo_vpp2_server.log`` 或 ``robodojo_awomo05_server.log``：\
  本地启动服务的日志和报错信息。Lento 运行只会生成 ``robodojo_env_server.log``。
- ``run.log`` 和 ``transcript_*.json``：主进程日志、planner 对话和错误。

先检查 ``environment_result_available=true`` 和\
``agent_error_present=false``，再看 ``success`` 是否为 ``true``。该字段记录 RoboDojo 的原生任务判定，\
``finish`` 用于结束规划循环。

在 Lento 模式下，取消运行或无法确认动作执行结果时，``success`` 为 ``null``，``environment_result_available`` 为 ``false``。

未指定输出目录时，结果保存在 ``logs/<timestamp>_robodojo_<task>_s<seed>_l<layout>/``。并发运行应使用不同目录。\
实时查看方式见 :doc:`../guides/dashboard`。

``score`` 记录原生任务进度分数，范围为 0–100。成功回合记为 100；失败回合使用原生阶段分数，没有阶段评分的任务记为 0。该分数用于结果统计，不提供给规划器。``score_available=false`` 且
``score=null`` 表示未取得分数；读取失败时还会记录 ``score_error``。
``eval-fair`` 模式禁止访问评测结果，因此不提供 Score。

任务记忆与探索模式
------------------

任务记忆和探索模式只适用于标准 VLA 流程。Lento 运行不读取记忆，也不支持 ``--explore``。

使用记忆与探索模式见 :doc:`../guides/memory`。

评测时，规划器只读取记忆库中的内容，不对其进行修改。规划器参考同一任务版本在 seed 0、layout 0 上生成的 JSON 任务记录和 JSONL 动作序列，以及对应的 task-family 经验和相关 global 经验。普通版与 ``*_random`` 版本的参考文件分开使用；缺少参考时，规划器记录缺失并根据当前观测继续。其他探索场景的产物可以作为经验保留，但不是评测 prompt 的默认参考。

使用已准备的本地记忆进行评测：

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

- ``task-specific/``：成功尝试的 JSON 任务记录和配套 JSONL 动作序列，包含返回掩码且未报错的 SAM3 调用。仍需检查覆盖图，确认选中的是目标物体；返回掩码本身不代表选对了对象。
- ``task-family/``、``global/`` 和 ``MEMORY.md``：通过校验并合并的任务经验、通用经验及索引。
- 运行输出中的失败记录，以及 ``_internal/inbox/<cell>/wip/`` 中的工作笔记。草稿合并后，工作笔记移至 ``_internal/merged/<cell>/wip/``。

探索正常结束且无智能体执行错误时，默认自动合并本地经验；使用 ``--no-auto-merge-memory`` 可将草稿和工作笔记保留在 inbox 中供手动审核。合并只更新本地文件，不会上传到 Hugging Face。随后用上面的评测命令指向同一个记忆目录即可。记忆使用方式见 :doc:`../guides/memory`，发布流程及完整目录结构见 :doc:`../development/memory`。

常用参数
--------

默认由 RPent 在当前 Python 环境中启动仿真、SAM3 和所选 VLA 模型服务。仿真器或动作模型安装在独立环境时，分别使用 ``--sim-python`` 或 ``--am-python`` 指定对应的 Python 解释器。

使用 ``--task`` 选择任务。固定场景通过 ``--seed`` 选择官方布局组，通过 ``--layout`` 选择组内布局，两者默认均为 ``0``。例如，``--task stack_blocks --seed 0 --layout 2`` 使用第 0 组的第 2 个布局。需要随机生成场景时，添加 ``--random``，此时 ``--layout`` 不生效。

- ``--env-cuda-device``、``--am-cuda-device``、``--sam3-cuda-device``：分别选择本地服务的 GPU；省略时回退到 ``--cuda-device``，再沿用 ``CUDA_VISIBLE_DEVICES``。
- ``--am-backend``：选择动作模型，目前支持 ``vpp2``\ （默认）或 ``awomo05``。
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

两个后端都支持观测和运动 Primitive，只提供所选后端的策略工具。评测不提供 ``reset``；探索模式可重置同一场景后重试。

排查任务结果时，先查看 ``result.json`` 和视频，再结合工具调用记录定位问题：

- 预算是否耗尽：``episode_status.remaining_steps`` 是观测保存时的剩余动作步数，``step_limit`` 是总上限。顶层 ``step`` 只是观测编号；读取和查询观测不消耗动作步数。
- 动作是否有效：``completed`` 只表示指令执行完毕，不保证抓稳或到位。检查图像、实际执行步数 ``executed_steps`` 和停止原因 ``stop_reason``，不要把工具调用成功当成任务成功。
- 是否遇到服务故障：若执行状态不确定，先检查日志和最新观测，不要直接重发运动命令。若策略历史失效，探索模式需 ``reset``，评测需另起回合才能恢复策略调用。

自定义动作的参数和返回值见 `运动工具 <https://github.com/RLinf/RPent/blob/main/robots/robodojo/primitives.py>`_ 与 `感知工具 <https://github.com/RLinf/RPent/blob/main/robots/robodojo/tools.py>`_。坐标系、夹持点和运动约束见 `机器人操作指南 <https://github.com/RLinf/RPent/blob/main/robots/robodojo/guides/GUIDE_RPENT.md>`_。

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

   这会将 RoboDojo 匹配的 5.0 在线资源地址改为本地路径。它并不代表所有 Isaac Sim 资源均可离线使用；\
   若仍有其他在线资源加载失败（例如 ``Assets/Isaac/5.1`` 路径），需另外准备对应版本的资产并配置本地加载，\
   见 `NVIDIA 本地资产说明 <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_faq.html#isaac-sim-setup-assets-content-pack>`_。

精简 Linux 容器缺少 libXt.so.6
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

在精简版 Ubuntu 或 Docker 容器中，``robodojo_env_server.log`` 可能在加载 Isaac Sim MaterialX 插件（``libMaterialXRenderHw.so``、``libMaterialXRenderGlsl.so``、``libusd_usdBakeMtlx.so``）时报错 ``libXt.so.6: cannot open shared object file``。在宿主机或容器镜像中安装 ``libxt6`` 即可解决：

.. code-block:: bash

   apt-get update && apt-get install -y libxt6
