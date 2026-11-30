RoboDojo
========

通过 RPent 在 RoboDojo 中执行双臂桌面操作任务。仿真器基于 Isaac Sim / IsaacLab，采用 ARX-X5 双机械臂平台。RPent 结合策略动作、原生运动 Primitive 和 SAM3 物体分割完成任务。策略动作可选择 VPP2 或 Awomo05。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型

      解析式 Primitive 和 VPP2（默认）、Awomo05

   .. grid-item-card:: 规划器

      ``api``、``claude_code``、``codex``、``gemini_cli``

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
     - ``move_to``、``rotate_wrist``、``set_gripper``、``release`` 和 ``vpp2_act``、``awomo05_act``。``finish`` 不能覆盖原生任务判定。
   * - 奖励与成功判定
     - 任务是否成功由 RoboDojo 原生环境判定，结果记录在 ``result.json`` 的 ``success`` 字段中。
   * - 任务指令
     - 来自当前场景的 RoboDojo 任务描述，通过 ``view_env_state`` 读取。

安装与资源准备
--------------

NVIDIA 驱动版本建议参考 `Isaac Sim 5.1 官方系统要求 <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_。\
宿主机还需具备构建 cuRobo 所需的 CUDA toolkit/NVCC 和编译工具链。从 RPent 根目录创建独立环境并安装依赖：

.. code-block:: bash

   uv venv --python 3.11 .venv-robodojo
   source .venv-robodojo/bin/activate
   uv pip install -e ".[robodojo-sim,sam3]" --extra-index-url https://pypi.nvidia.com \
     --override requirements/robodojo-override.txt

.. note::

   Blackwell GPU 需要 CUDA 12.8 版 PyTorch。本项目固定的 PyTorch 2.7.0 也提供 CUDA 12.6 构建，\
   但该构建不支持 Blackwell。使用这类 GPU 时，首次安装及后续重新安装都使用以下命令，\
   通过 ``--torch-backend=cu128`` 选择 CUDA 12.8 构建：

   .. code-block:: bash

      uv pip install -e ".[robodojo-sim,sam3]" --extra-index-url https://pypi.nvidia.com \
        --override requirements/robodojo-override.txt \
        --torch-backend=cu128

   如果环境中已安装 ``torch==2.7.0+cu126``，uv 会认为它满足版本要求，继续保留原有安装。\
   此时需在上面的命令末尾再添加 ``--reinstall-package torch --reinstall-package torchvision``，\
   强制替换为 CUDA 12.8 构建。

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

运行以下命令，将 ``Assets/Robots`` 下的 ``*_tmp.yml`` 模板生成为同目录下的 ``*.yml`` 配置，并填入本机资源的绝对路径。\
仿真器使用的 x5 配置为 ``Assets/Robots/x5/curobo.yml``：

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

首次下载后需要执行一次，之后运行任务时无需重复执行。若移动了资源目录，配置中保存的路径就会失效，需要重新运行此命令。\
重新生成会覆盖已有的 ``*.yml`` 配置。

场景引用的部分 NVIDIA 素材默认在线加载。离线运行或相关资源持续加载失败时，参见文末的 :ref:`robodojo-local-nvidia-assets`。

VLA 配置
--------

通过 ``--am-backend vpp2|awomo05`` 选择动作模型；省略时默认使用 ``vpp2``。模型实现与权重如下：

- VPP2：官方 `VPP2 RoboDojo 实现 <https://github.com/roboterax/video-prediction-policy-2/tree/72c17acf022494ff63617be86079bb92e92f5bf8>`_，以及 `Haodong082399/VPP2 <https://huggingface.co/Haodong082399/VPP2>`_ 发布的配对 100k 权重。
- Awomo05：`官方实现 <https://github.com/Awomo-WestlakeDI/Awomo-0.5>`_、`XPolicyLab RoboDojo 评测适配器 <https://github.com/XPolicyLab/XPolicyLab/blob/562c14cf08b9e6e411e7d76f192740afced77160/policy/Awomo05/README.md>`__，以及 `Auwomo/Awomo-0.5-Robodojo 权重与配套统计文件 <https://huggingface.co/Auwomo/Awomo-0.5-Robodojo>`_。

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

按固定版本的 `推理环境说明 <https://github.com/roboterax/video-prediction-policy-2/blob/72c17acf022494ff63617be86079bb92e92f5bf8/docs/robodojo.md#policy-environment>`_ 安装模型依赖。这些依赖与 ``.[robodojo-sim]`` 分开安装。模型依赖与 RPent 环境兼容时，设置 ``VPP2_MODEL_PATH`` 即可自动启动本地服务，``--am-checkpoint`` 可覆盖该路径。本地服务默认使用 RPent 当前的 Python 解释器；使用 ``--am-python`` 可指定独立模型环境。模型在单张 GPU 上完整加载。

若使用独立模型环境，在该环境中安装策略依赖和 RPent 核心包，然后启动服务：

.. code-block:: bash

   python -m robots.robodojo.vpp2_server --model-path /path/to/vpp2 \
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

按固定版本的 `推理环境说明 <https://github.com/XPolicyLab/XPolicyLab/blob/562c14cf08b9e6e411e7d76f192740afced77160/policy/Awomo05/README.md>`__ 安装模型依赖。这些依赖与 ``.[robodojo-sim]`` 分开安装。模型依赖与 RPent 环境兼容时，设置 ``AWOMO05_MODEL_PATH`` 即可自动启动本地服务，``--am-checkpoint`` 可覆盖该路径。本地服务默认使用 RPent 当前的 Python 解释器；使用 ``--am-python`` 可指定独立模型环境。模型在单张 GPU 上完整加载。

若使用独立模型环境，在该环境中安装策略依赖和 RPent 核心包，然后启动服务：

.. code-block:: bash

   python -m robots.robodojo.awomo05_server --model-path /path/to/awomo05 \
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

将 ``<planner-model>`` 替换为所选模型名，配置好 VPP2 和 SAM3 后，在 seed 组 0、layout 0 上运行瓶子入桶任务：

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

查看结果
--------

终端会显示服务启动信息、planner 输出和工具调用。运行结束后，查看 ``--output-dir`` 指定目录中的文件：

- ``result.json``：环境的任务成功判定及运行错误状态。
- ``states.json``：工具命令、执行结果及同帧观测记录。
- 各相机逐步保存的 RGB、米制深度、标定和世界坐标三维图。
- ``videos/``：头部、左腕和右腕相机的视频。
- ``robodojo_env_server.log``、``sam3_server.log``、``robodojo_vpp2_server.log`` 或 ``robodojo_awomo05_server.log``：\
  本地启动服务的日志和报错信息。
- ``run.log`` 和 ``transcript_*.json``：主进程日志、planner 对话和错误。

先检查 ``environment_result_available=true`` 和\
``agent_error_present=false``，再看 ``success`` 是否为 ``true``。该字段记录 RoboDojo 的原生任务判定，\
``finish`` 用于结束规划循环。

未指定输出目录时，结果保存在 ``logs/<timestamp>_robodojo_<task>_s<seed>_l<layout>/``。并发运行应使用不同目录。\
实时查看方式见 :doc:`../guides/dashboard`。

``score`` 记录原生任务进度分数，范围为 0–100。成功回合记为 100；失败回合
使用原生阶段分数，没有阶段评分的任务记为 0。运行器在工具执行结束后、
环境关闭前采集分数，不将其加入规划器反馈。``score_available=false`` 且
``score=null`` 表示未取得分数；读取失败时还会记录 ``score_error``。
``eval-fair`` 模式禁止访问评测结果，因此不提供 Score。

任务记忆与探索模式
------------------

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

使用已发布的 Hugging Face 记忆时，将本地记忆参数替换为 ``--memory-profile hf`` 和 ``--memory-repo RLinf/RPent-memory@COMMIT_SHA``。RPent 从指定数据集版本的 ``robodojo/`` 目录读取记忆；将 ``COMMIT_SHA`` 替换为要使用的数据集提交 SHA。来源选择和发布流程见 :doc:`../guides/memory`。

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

规划器读取 ``robots/robodojo/guides/GUIDE_RPENT.md`` 并使用对应模式的 prompt。探索期间，失败尝试记录保存在运行输出中，工作笔记保存在当前场景的 ``_internal/inbox/<cell>/wip/``。环境判定任务成功后，RPent 按调用顺序，将最后一次尝试中符合导出条件的运动命令，以及返回掩码且未报错的 SAM3 调用，保存到 ``<cell>_recipe.jsonl``。SAM3 返回掩码不代表识别到了正确对象，仍需检查图像。规划器另行写入对应的 ``<cell>.json`` 任务记录，并整理 task-family 和 global 经验草稿。

默认情况下，探索结束后，RPent 将成功任务的 JSON 记录及配套 JSONL 动作序列保存到本地 ``task-specific/``，将通过格式校验的经验草稿合并到 ``task-family/`` 和 ``global/``，并更新记忆索引 ``MEMORY.md``。使用 ``--no-auto-merge-memory`` 可关闭自动合并，保留输出供手动审核。这些操作只写入本地文件，不会上传到 Hugging Face；公开共享的记忆需在数据集仓库中另行审核。目录结构见 :doc:`../development/memory`。

常用参数
--------

默认由 RPent 在当前 Python 环境中启动仿真、SAM3 和所选 VLA 模型服务。仿真器安装在独立环境时，指定 ``--sim-python``。

使用 ``--task`` 选择任务。固定场景通过 ``--seed`` 选择官方布局组，通过 ``--layout`` 选择组内布局，两者默认均为 ``0``。例如，``--task stack_blocks --seed 0 --layout 2`` 使用第 0 组的第 2 个布局。需要随机生成场景时，添加 ``--random``，此时 ``--layout`` 不生效。

- ``--env-cuda-device``、``--am-cuda-device``、``--sam3-cuda-device``：分别选择本地服务的 GPU；省略时回退到 ``--cuda-device``，再沿用 ``CUDA_VISIBLE_DEVICES``。
- ``--am-backend``：选择动作模型，目前支持 ``vpp2`` 或 ``awomo05``。
- ``--am-checkpoint``：指向包含 ``policy/`` 和 ``checkpoints/`` 的资源根目录，覆盖所选后端的 ``VPP2_MODEL_PATH`` 或 ``AWOMO05_MODEL_PATH``。
- ``--env-endpoint``、``--sam3-endpoint``、``--am-endpoint``：连接已有 RPent RPC 服务；VLA 协议必须匹配所选后端。
- ``--source-root``：使用本地 RoboDojo 源码替代包内源码。

子服务继承当前终端的环境变量；CLI 不会自动读取 ``config/runtime.env``。\
完整参数可运行 ``rpent --robot robodojo --help`` 查看。

工具
----

评测只运行一个回合，不提供 reset；探索模式允许通过 ``reset`` 重试同一场景。Flash 回放仍不可用。

初始观测和运动反馈包含 ``episode_status.step`` （已用原生动作步数）、``step_limit`` （总步数上限）和 ``remaining_steps`` （剩余步数）。
这些计数对应观测保存时的状态；顶层 ``step`` 是观测记录编号。读取历史观测不会消耗动作步数。

``vpp2_act(instruction, chunks=1)`` 执行指定子任务。每个 chunk 预测 32 个双臂 EE16 绝对目标（每臂 xyz、wxyz 和夹爪），通过原生 EE 控制执行前 24 步；``chunks=1`` 时返回规划器，继续下一块时重新推理。VPP2 使用初始 RGB 帧和间隔为 25 个动作的 8 个历史采样。策略动作和 Primitive 动作都会更新历史，切换子任务时保留历史；看图和 ``render`` 不增加动作时刻。动作反馈缺失后，策略历史失效，直到 reset；无法 reset 时，需开始新回合才能恢复 VPP2。

选择 Awomo05 后端时，使用 ``awomo05_act(chunks=1)`` 按官方完整任务指令执行双臂关节目标。任务指令取自回合初始观测，在该回合内保持不变。每块执行 8 步并逐步更新观测，下一块重新推理；``chunks`` 限制单次调用的动作块数。模型历史跨调用保留，也包含运动 Primitive 执行后的观测。取消后不续接剩余动作；推理或执行结果不确定时，需检查错误并开始新回合，不应直接重试。

``view_env_state`` 读取保存的图像和状态，``render`` 刷新观测。``sample_world_xyz(view, pixels, step=None, neighborhood=1)`` 查询 [行,列] 像素，默认取 3×3 邻域。``query_world_map`` 查询半开区间 [r0,c0,r1,c1]，默认最多返回 256 个点。view 使用 ``head``、``left_wrist`` 或 ``right_wrist``，必须与选点图像的视角及步号一致。查询读取保存的同帧深度，不暗中刷新；无效深度被排除，返回的是可见表面坐标，不是物体中心。

``segment`` 和 ``back_project`` 也接受 ``step``。分割返回质心 ``centroid_rc`` 和掩码内像素 ``point_rc``；凹形掩码的质心可能在物体外，反投影应优先使用 ``point_rc`` 及返回的 ``step_idx``。这两个工具保留相机名 ``cam_head``、``cam_left_wrist``、``cam_right_wrist``。

调用 ``segment(text_prompt=...)`` 时，描述可见的颜色、形状和位置。工具返回红色掩码叠加图；使用定位点前先检查叠加图，高分不代表选中了正确物体。分割失败时可修改描述，或在同一历史帧中手动选取可见像素查询。叠加图和几何结果保存在对应帧中。使用 ``back_project`` 获取选定掩码内像素的世界坐标。

运动 Primitive 使用原生 cuRobo 位姿规划并执行关节目标。规划器的障碍物模型包含简化桌面，未完整表示场景物体和另一只机械臂；选择路点时应为它们留出空间。

``move_to(arm, xyz, quat=None, gripper=None, substeps=25)`` 使用世界坐标、米及 wxyz 四元数；省略姿态或夹爪参数则保持对应状态／目标。``substeps`` 限制路径抽样数，每个执行的路点消耗一个原生动作步（0.04 秒仿真时间）。Prompt 默认使用 25，较小修正可依次选择 10、5、1；1 只发送最后路点，不会等待到达。``rotate_wrist`` 绕世界 Z 轴相对旋转，单位为度。``final_dist_m`` 是实测位置误差，不是到达保证。检查 ``completed``、``executed_steps`` 和 ``stop_reason``；超时的动作可能已在服务端执行，不会自动重试。

``set_gripper(arm, val, steps=10)`` 使用 0=闭、1=开，``release`` 默认开到 1。中间值表示归一化开度目标，而非物理宽度。反馈读取实测关节状态，夹爪运动期间保持其他关节目标不变。


通过 XPolicyLab 评测
--------------------------------

通过官方 RoboDojo evaluator 运行现有 RPent 规划器与 VPP2 工具。
先安装官方 RoboDojo 仓库、XPolicyLab 子模块、资产及仿真依赖，再在该环境中安装
RPent。按前文启动 VPP2 服务；SAM3 也可使用已有服务地址。
下面的命令只负责启动和关闭策略服务器及 evaluator。

已验证的运行时版本为 RoboDojo
``f57e1633ffed59761bc8e568cfe7530c4b33381c`` 和 XPolicyLab
``5d0be1499634d3176258c8f2e31f5fe816497b0a``，使用 Python 3.11、
Isaac Sim 5.1.0 和 PyTorch 2.7.0+cu128。完成官方安装后，在启动环境中安装
``websockets==15.0.1`` 和 ``msgpack-numpy==0.4.8``。官方安装脚本固定的
WebSocket 12.0 缺少此 XPolicyLab 服务端使用的 ``websockets.asyncio`` 接口。

默认深度模式需要在 ``env_cfg/arx_x5.yml`` 的 ``observation.vision`` 下开启 ``depth``、
``intrinsic_matrix`` 和 ``extrinsic_matrix``；同时在
``env_cfg/camera/camera_config.yml`` 的 ``annotator`` 下，为 ``cam_head``、
``cam_left_wrist``、``cam_right_wrist`` 启用已有的
``distance_to_image_plane_capture`` 配置，使用 ``device: cpu``。
保持 ``approximate_depth: false``，使深度以米为单位。
这些改动只配置观测，任务成功判定和动作限制仍由官方 evaluator 负责。

安装 ``ffmpeg`` 可执行程序并加入 ``PATH``；官方 evaluator 从第一帧观测
就开始录制视频。

.. code-block:: bash

   python -m robots.robodojo.xpolicylab \
     --runtime-root /path/to/RoboDojo \
     --task stack_bowls --seed 1 --episodes 2 \
     --am-endpoint socket://127.0.0.1:9100 \
     --sam3-endpoint socket://127.0.0.1:9200 \
     --memory-dir /path/to/memory/robodojo \
     --planner codex --reasoning-effort high --timeout 4800 \
     --env-cuda-device 0 --policy-cuda-device 1 \
     --output-dir /path/to/results/stack-bowls-seed1

命令将适配器注册到 ``XPolicyLab/policy/RPent``，运行 layout 0 和 1。
省略 ``--episodes`` 时使用官方任务回合数。每次运行使用新的 ``--output-dir``；
并行运行时分配独立 GPU 和输出目录，每条命令会启动独立策略服务器。

官方 evaluator 将 ``_result.json`` 和三个相机视角的录像保存到
``<runtime-root>/eval_result/RoboDojo/<task>/RPent/arx_x5/``。
RPent 在 ``--output-dir`` 保存配置、代码版本与补丁、prompt／guide／memory
校验值，以及各回合的规划日志；manifest 记录官方结果的完整路径。
在 RoboDojo 仓库中运行 ``bash scripts/robodojo.sh summarize`` 可更新汇总表。
少量试跑会保存逐回合结果，但未达到官方要求回合数时，汇总表中的对应单元格仍为空。

规划器通过 ``view_env_state`` 读取环境原生任务指令，沿用 RoboDojo 的评测
prompt 和 memory 规则，不额外加入官网详细说明或评分规则。
每个回合的 ``task-instruction.json`` 保存原生指令及来源。

仅 RGB 定位（实验功能）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

增加 ``--rgb-only``，即可通过 RGB 多视角和相机标定估计稀疏世界坐标，替代仿真深度。
运动工具、VPP2 和原生结果记录仍可使用，无需新增模型权重。
请准备独立的 RoboDojo 运行时副本，保留原有深度模式的观测配置。

在该副本的 ``env_cfg/arx_x5.yml`` 中，将 ``observation.vision`` 下的以下字段
设置为这些值，其余配置保留：

.. code-block:: yaml

   depth: false
   approximate_depth: false
   intrinsic_matrix: true
   extrinsic_matrix: true

在 ``env_cfg/camera/camera_config.yml`` 中，保持 ``cam_head``、``cam_left_wrist``
和 ``cam_right_wrist`` 的 RGB 采集开启。从它们的 annotator 配置中移除
``type`` 为 ``distance_to_image_plane`` 的采集条目；若 ``annotator.common``
也有该条目，一并移除。不要关闭相机本身。沿用前面的模型服务和 memory 启动：

.. code-block:: bash

   python -m robots.robodojo.xpolicylab \
     --runtime-root /path/to/RoboDojo-rgb \
     --task push_T --seed 1 --layouts 0 --rgb-only \
     --am-endpoint socket://127.0.0.1:9100 \
     --sam3-endpoint socket://127.0.0.1:9200 \
     --memory-dir /path/to/memory/robodojo \
     --planner codex --reasoning-effort high --timeout 4800 \
     --env-cuda-device 0 --policy-cuda-device 1 \
     --output-dir /path/to/results/push-T-rgb-seed1-layout0

批量入口也支持该参数。启动时会拒绝开启深度观测或缺少标定的配置，参数本身不会
改写运行时文件。规划器使用 RGB 感知说明，沿用原来的 memory 读取和控制器选择
规则。无需转换 memory，但实际动作和成功率可能与深度模式不同。

``estimate_rgb_xyz`` 返回候选坐标、匹配叠加图；无法确定的点不返回坐标。
它支持自动匹配，也支持明确指定两个视角中的对应像素。
``back_project`` 和 ``sample_world_xyz`` 保留参数，但返回估计值；一次 sample
调用连同邻域最多搜索 32 个不同像素。``query_world_map`` 不可用。
自动匹配搜索桌面平面下方 5 mm 至上方 200 mm 的表面，默认桌面世界 Z 为 0.765 m。
遮挡、缺少纹理和错误对应关系可能导致无法返回坐标，或得到不准确的候选点；使用前
需检查叠加图。引入的 RGB 匹配代码使用 Apache-2.0 许可证，来源版本和许可证保存在
``robots/robodojo/_vendor/``。

批量评测
~~~~~~~~

用 ``--dimensions`` 替代 ``--task`` 选择官方任务类别。
每个 ``--worker ENV_GPU:POLICY_GPU`` 同时运行一个任务，所有 worker 使用相同的
规划器、memory 和 VPP2／SAM3 服务地址。按机器资源增减 worker；省略时默认在
GPU 0 上串行运行。分配资源时也需为这些服务预留 GPU。

.. code-block:: bash

   python -m robots.robodojo.xpolicylab \
     --runtime-root /path/to/RoboDojo \
     --dimensions generalization memory long-horizon precision --seed 1 --layouts all \
     --worker 0:0 --worker 1:1 --worker 2:2 --worker 3:3 \
     --am-endpoint socket://127.0.0.1:9100 \
     --sam3-endpoint socket://127.0.0.1:9200 \
     --memory-dir /path/to/memory/robodojo \
     --planner codex --reasoning-effort high --timeout 4800 \
     --output-dir /path/to/results/four-categories-seed1 --dry-run

``--dry-run`` 只写出 ``batch-plan.json``，不启动仿真器或模型。
上述版本的四类共 46 个任务版本，在 seed 1 上共 1,700 回合：泛化 600 回合
（每个基础任务普通版与 Random 版各 25 回合）、Memory 300 回合、长程 400 回合、
精确操作 400 回合。``--layouts all`` 选择上述完整范围；不选择 Open 类任务。

可用 ``--tasks stack_blocks swap_T`` 限定所选类别中的任务。
``--layouts 0-9`` 选择包含两端的连续范围，``--layouts 2,7,9`` 选择指定场景，
保留原始编号。泛化的每个任务版本使用 0–24，其他三类使用 0–49。
补跑时只选择受影响的 layout，并使用新的输出目录，保留原结果。
仍可用 ``--episodes N`` 选择前 N 个 layout，但不能与 ``--layouts`` 同时使用。

检查清单后，将命令中的 ``--dry-run`` 换成 ``--resume`` 执行。
续跑会拒绝代码、配置或 memory 已变化的批次，核验已完成任务的结果及录像，
仅启动尚未开始的任务。中断任务保留部分结果，需要明确处理后再恢复；
不会自动重跑，也不自动挑选最好的一次。
``batch-status.json`` 记录执行状态，``complete`` 表示要求的回合及录像齐全，
不代表每个回合都成功。官方汇总表位于 ``official-results/_summary.md``，
通过链接只纳入本批已完成任务的结果，不混入历史实验。

适配器使用世界坐标系中的 link6 目标。cuRobo 在策略 GPU 上规划，官方环境执行
每一步动作并判定 success 和 score。夹爪反馈表示控制目标；VPP2 后的首次 Primitive
从实测关节位置建立保持目标。Agent 思考和只读观测不消耗原生动作步数。
基础设施错误会停止当前任务并单独记录；批量调度继续处理其他任务。

.. _robodojo-local-nvidia-assets:

NVIDIA 场景素材的本地准备（可选）
------------------------------------------------------------

以下两类用户需要预先下载 NVIDIA 场景素材：

- 需要在无法联网的机器上运行仿真的用户。
- 运行时无法稳定访问 NVIDIA 资源地址，日志中相关文件反复下载失败的用户。

RoboDojo 场景还会引用 NVIDIA 提供的三维模型、材质和贴图。这些文件与前面下载的 RoboDojo 资源分开提供，默认在加载场景时通过网络获取。\
场景能正常加载时，可跳过本节，无需下载本地资产包，也不用设置 ``ROBODOJO_USD_ASSET_PREFIX``。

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
