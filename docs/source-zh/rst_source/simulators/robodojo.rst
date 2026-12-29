RoboDojo
========

.. figure:: https://media.luminis-sim.com/media/home/teaser.png
   :alt: RoboDojo 仿真与真机基准概览
   :width: 90%
   :align: center

   RoboDojo 仿真与真机基准概览。图片来源：`RoboDojo 项目 <https://robodojo-benchmark.com/>`_。

在 RoboDojo 的 Isaac Sim 环境中，使用 RPent 操控双臂 ARX-X5 完成桌面任务。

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
     - 规划器可查看头部和双腕的 RGB-D 图像、相机标定和双臂状态。两种动作模型都使用三路 RGB 图像，VPP2 还使用历史图像和末端状态，Awomo05 使用关节状态。
   * - 动作
     - 两种模型都可配合运动和夹爪工具使用。规划器用 ``vpp2_act`` 执行子任务，用 ``awomo05_act`` 执行环境给出的完整任务指令。
   * - 奖励与成功判定
     - 任务是否成功由 RoboDojo 原生环境判定，结果记录在 ``result.json`` 的 ``success`` 字段中。
   * - 任务指令
     - 来自当前场景的 RoboDojo 任务描述，通过 ``view_env_state`` 读取。

工具坐标系、抓取位姿和运动约束见 `机器人操作指南 <https://github.com/RLinf/RPent/blob/main/robots/robodojo/guides/GUIDE_RPENT.md>`_。

安装与资源准备
--------------

RoboDojo 要求 Python 3.11。宿主机需安装兼容 `Isaac Sim 5.1 <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_ 的 NVIDIA 驱动，以及编译 cuRobo 所需的 CUDA Toolkit（含 NVCC）和编译工具链。先在仓库根目录执行 ``uv tool install ./cli`` 安装 ``rpent`` 启动器（如已安装可跳过，详见 :doc:`../get_started/installation`），然后安装仿真环境和模型服务：

.. code-block:: bash

   rpent install --robot robodojo --venv .venv-robodojo
   source .venv-robodojo/bin/activate

.. dropdown:: Blackwell GPU 安装

   Blackwell GPU 安装时，在上述命令末尾加上 ``--torch-backend cu128``。若环境中已有 CUDA 12.6 版 PyTorch，用以下命令换成 CUDA 12.8 版。

   .. code-block:: bash

      UV_TORCH_BACKEND=cu128 uv pip install --python .venv-robodojo/bin/python \
        --override components/sim/robodojo/requirements/robodojo-override.txt \
        --reinstall-package torch --reinstall-package torchvision \
        torch==2.7.0 torchvision

按以下版本以可编辑模式安装 IsaacLab，安装后保留源码目录供仿真环境使用。

.. code-block:: bash

   git clone --no-checkout https://github.com/yuechen0614/IsaacLab.git /path/to/IsaacLab
   git -C /path/to/IsaacLab checkout afca7b09d60d8beb9c1cb28b43066499940b969b
   uv pip install --no-deps \
     -e /path/to/IsaacLab/source/isaaclab \
     -e /path/to/IsaacLab/source/isaaclab_assets \
     -e /path/to/IsaacLab/source/isaaclab_tasks

下载仿真资源
------------

从 `RoboDojo 数据集 <https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo>`_ 下载机器人、物体、材质和布局文件，\
并设置资源目录：

.. code-block:: bash

   hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
     --include 'Assets/**' --local-dir /path/to/robodojo
   export ROBODOJO_ASSETS_ROOT=/path/to/robodojo

资源需要只读挂载时，先在最终挂载位置开启写权限，启动一次仿真环境，让 cuRobo 保存正确的绝对路径，再改为只读。离线场景素材见 :ref:`离线素材准备 <robodojo-local-nvidia-assets>`。

VLA 配置
--------

RoboDojo 支持两种动作模型后端：VPP2（默认）和 Awomo05（通过 ``--am-backend awomo05`` 切换），按需配置其中之一即可。

.. _vpp2:

VPP2 后端（默认）
~~~~~~~~~~~~~~~~~

RPent 默认在当前环境中启动 VPP2。下载官方 `VPP2 RoboDojo 实现 <https://github.com/roboterax/video-prediction-policy-2/tree/72c17acf022494ff63617be86079bb92e92f5bf8>`_，以及 `Haodong082399/VPP2 <https://huggingface.co/Haodong082399/VPP2>`_ 发布的配套 100k 权重。将 ``/path/to/vpp2`` 替换为本地目录后运行：

.. code-block:: bash

   export VPP2_MODEL_PATH=/path/to/vpp2
   git clone --no-checkout https://github.com/roboterax/video-prediction-policy-2.git \
     "$VPP2_MODEL_PATH/policy"
   git -C "$VPP2_MODEL_PATH/policy" checkout 72c17acf022494ff63617be86079bb92e92f5bf8
   hf download Haodong082399/VPP2 --local-dir "$VPP2_MODEL_PATH" \
     --include 'checkpoints/joint2b_s100000/**' \
     --include 'checkpoints/Wan2.1-I2V-14B-480P/**'

按固定版本的 `推理环境说明 <https://github.com/roboterax/video-prediction-policy-2/blob/72c17acf022494ff63617be86079bb92e92f5bf8/docs/robodojo.md#policy-environment>`_ 安装模型依赖。同环境运行时，RPent 会自动读取 ``VPP2_MODEL_PATH``\ （也可用 ``--am-checkpoint`` 指定）。若单独安装 VPP2，在 RPent 任务命令中加上 ``--am-python /path/to/vpp2-env/bin/python`` 和 ``--am-checkpoint /path/to/vpp2``，分别指定模型环境的 Python 和资源目录。

VPP2 的显存卸载默认使用 ``auto`` 模式：在显存低于 60 GiB 的 GPU 上会自动将部分权重卸载到主机内存（需在 VPP2 环境中安装 ``accelerate``）。如需强制启用或关闭卸载，可将 ``RPENT_VPP2_OFFLOAD`` 设为 ``cpu`` 或 ``none``；手动启动服务时，``--offload {auto,cpu,none}`` 优先级更高。

.. dropdown:: 手动启动 VPP2 服务（排行榜复现必需，标准 ``rpent`` 可选）

   需要自行管理模型服务时，在模型环境中安装策略依赖和 RPent 核心包，然后在 RPent 源码目录中启动：

   .. code-block:: bash

      python -m components.models.vpp2.server --model-path /path/to/vpp2 \
        --host 127.0.0.1 --port 9201

   在任务命令中加上 ``--am-endpoint socket://127.0.0.1:9201``。

.. _awomo05:

Awomo05 后端（可选）
~~~~~~~~~~~~~~~~~~~~

下载 Awomo05 适配器和配套的 `RoboDojo 权重 <https://huggingface.co/Auwomo/Awomo-0.5-Robodojo>`_，运行时在任务命令中加上 ``--am-backend awomo05`` 即可启用：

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

按固定版本的 `推理环境说明 <https://github.com/XPolicyLab/XPolicyLab/blob/562c14cf08b9e6e411e7d76f192740afced77160/policy/Awomo05/README.md>`__ 安装模型依赖。同环境运行时，RPent 会自动读取 ``AWOMO05_MODEL_PATH``\ （也可用 ``--am-checkpoint`` 指定）。

.. dropdown:: 手动启动 Awomo05 服务（可选）

   需要自行管理模型服务时，在模型环境中安装策略依赖和 RPent 核心包，然后在 RPent 源码目录中启动：

   .. code-block:: bash

      python -m components.models.awomo05.server --model-path /path/to/awomo05 \
        --host 127.0.0.1 --port 9205

   在任务命令中加上 ``--am-endpoint socket://127.0.0.1:9205``。

SAM3 配置
---------

SAM3 用于物体分割。先在 `facebook/sam3 模型页面 <https://huggingface.co/facebook/sam3>`_ 申请访问权限，\
再下载 ``sam3.pt`` 并设置路径：

.. code-block:: bash

   hf download facebook/sam3 sam3.pt --local-dir /path/to/sam3
   export SAM3_CHECKPOINT_PATH=/path/to/sam3/sam3.pt

也可以从 `ModelScope <https://modelscope.cn/models/facebook/sam3>`_ 下载同一文件，\
再将 ``SAM3_CHECKPOINT_PATH`` 指向本地文件。

.. dropdown:: 手动启动 SAM3 服务（排行榜复现必需，标准 ``rpent`` 可选）

   使用 XPolicyLab 运行器或跨任务复用同一 SAM3 进程时，先在 SAM3 所在的 Python 环境中导出 ``SAM3_CHECKPOINT_PATH``，再启动服务：

   .. code-block:: bash

      python -m components.models.sam3.server --transport socket \
        --host 127.0.0.1 --port 9200

   随后在 ``rpent`` 或 ``python -m robots.robodojo.xpolicylab`` 命令中添加 ``--sam3-endpoint socket://127.0.0.1:9200``。

运行一个任务
------------

完成 VPP2 和 SAM3 配置，并按 :doc:`../guides/configure_planner` 配置 Codex。在已激活的环境中检查连接，然后运行瓶子入桶任务（seed 和布局均为 0；按所选规划器替换 ``--model``，首次启动 Isaac Sim 编译 shader 可能需要数十秒）。

.. code-block:: bash

   rpent check-llm --planner codex --model gpt-6.2-astra
   export ROBODOJO_PLACEMENT_SETTLE_STEPS=1000  # 推荐：让物体充分稳定；不设置时默认等待 20 步
   export OMNI_KIT_ACCEPT_EULA=YES  # 推荐用于首次非交互启动，提前接受 Kit 许可；已接受时可省略
   rpent --robot robodojo --am-backend vpp2 \
     --task put_bottles_into_dustbin --seed 0 --layout 0 \
     --planner codex --model gpt-6.2-astra --reasoning-effort medium \
     --max-turns 10000 --planner-timeout-s 1500 \
     --output-dir ./runs/bottle-disposal

查看结果
--------

打开 ``runs/bottle-disposal/result.json``\ （未指定 ``--output-dir`` 时输出在 ``logs/<timestamp>_robodojo_<task>_s<seed>_l<layout>/``）。先确认 ``environment_result_available=true`` 且 ``agent_error_present=false``，再以 ``success`` 判断任务是否成功；规划器调用 ``finish`` 仅表示结束规划循环，不代表任务成功。头部和左右腕部三路相机录像保存在 ``videos/``。

``score`` 是 RoboDojo 的任务进度分（0–100，规划器不可读取）：成功回合得 100 分，失败回合按已完成阶段计分，无阶段评分的任务记为 0。若 ``score_available=false`` 且 ``score=null``\ （未取得分数），可查看 ``score_error`` 排查读取失败；在 ``eval-fair`` 公平评测模式下，RPent 禁止访问环境评测结果，因此不记录进度分。

逐步核对观测和工具调用时，查看 ``states.json``、对应图像和 ``transcript_*.json``；规划器运行错误见 ``run.log``，本地仿真服务日志见 ``robodojo_env_server.log``，实时监控见 :doc:`../guides/dashboard`。

常用参数
--------

用 ``--task`` 选择任务、``--seed`` 选择布局组、``--layout`` 选择组内布局，后两项默认都是 0。使用 ``--random`` 时，RoboDojo 随机生成场景，忽略 ``--layout``。

用 ``--source-root`` 指定本地 RoboDojo 源码，用 ``--sim-python`` 指定独立仿真环境的 Python。子服务继承当前终端的环境变量，CLI 不会自动读取 ``config/runtime.env``。GPU 分配和共享参数见 :doc:`../guides/cli`\ （完整参数可运行 ``rpent --robot robodojo --help``），远程与共享服务见 :doc:`../guides/advanced_deployment`。

任务记忆与探索模式
------------------

评测默认读取 Hugging Face 记忆，普通任务和 ``*_random`` 变体分别使用各自在 seed 0、布局 0 的参考记录。如需通过探索生成本地记忆，可运行以下命令（以 ``stack_blocks`` 为例）：

.. code-block:: bash

   rpent --robot robodojo --task stack_blocks --seed 0 --layout 0 --explore \
     --planner codex --model gpt-6.2-astra --memory-dir ./memory/robodojo-local

探索模式需要固定布局，不支持配合 ``--random`` 动态生成场景；若要探索已保存的随机布局变体，请使用 ``--task stack_blocks_random``。要用刚生成的记忆评测同一任务，将 seed 改为 1，并把 ``--explore`` 换成 ``--memory-profile local``。记忆版本和探索次数见 :doc:`../guides/memory`。

.. _robodojo-experiment-reproduction:

实验复现
--------

调试单个任务和布局可直接运行 ``rpent --robot robodojo``；若要复现 :doc:`排行榜 <../leaderboard/performance>` 成绩，则使用 XPolicyLab 运行器（``python -m robots.robodojo.xpolicylab``），通过 `XPolicyLab <https://github.com/XPolicyLab/XPolicyLab>`_ 策略接口接入 RoboDojo 官方评测客户端，由官方评测客户端推进仿真、判定回合结束并评分。榜单复现仅使用冻结的 VPP2 100k 权重，依赖 SAM3 物体分割，并默认下载固定版本的任务记忆。原实验在 seed 1 的 1,700 个回合中取得 74.44% 总体成功率（四维等权平均；合并计数为 1,236/1,700）和 79.83 平均进度分。

榜单成绩
~~~~~~~~

原实验覆盖 34 个基础任务（共 46 个任务变体：12 个泛化任务的标准/随机两个版本共 24 个，加其余 22 个任务），排除 8 个开放任务，并沿用各任务的动作步数上限。泛化任务的标准和随机版本各评测 25 个布局并合并计算泛化成绩，其余任务各评测 50 个布局，总体成绩取四个维度的等权平均值。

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

单回合验证
~~~~~~~~~~

1. **准备运行环境和规划器。** 在 RPent 的 ``main`` 分支源码目录中按 `安装与资源准备`_ 激活 ``.venv-robodojo`` 环境，确认命令行能运行录制视频所需的 ``ffmpeg``。按 :doc:`../guides/configure_planner` 配置 Codex 凭据，再用 ``rpent check-llm --planner codex --model gpt-6.2-astra`` 检查连接。首次以非交互方式启动 Isaac Sim 前，运行 ``export OMNI_KIT_ACCEPT_EULA=YES``。
2. **准备仿真资源和官方评测客户端。** 按 `下载仿真资源`_ 下载资源并设置 ``ROBODOJO_ASSETS_ROOT``，然后按下面的说明检出源码、生成 cuRobo 配置并开启相机输出。这些配置只需做一次。

   .. dropdown:: 首次运行必做：配置 RoboDojo 官方评测客户端
      :open:

      将 ``ROBODOJO_ROOT`` 设为新建源码目录的路径。以下命令检出 RoboDojo 修正版本（PR #87 提交）和 XPolicyLab 子模块，并链接已下载的资源。

      .. code-block:: bash

         export ROBODOJO_ROOT=/path/to/RoboDojo
         git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git "$ROBODOJO_ROOT"
         git -C "$ROBODOJO_ROOT" fetch origin pull/87/head:pr-87
         git -C "$ROBODOJO_ROOT" checkout 688dd74fed9be3b1dd76ad4cd459c0a3e7f83ec5
         git -C "$ROBODOJO_ROOT" submodule update --init XPolicyLab
         git -C "$ROBODOJO_ROOT/XPolicyLab" fetch origin 5d0be1499634d3176258c8f2e31f5fe816497b0a
         git -C "$ROBODOJO_ROOT/XPolicyLab" checkout 5d0be1499634d3176258c8f2e31f5fe816497b0a
         ln -sfn "$ROBODOJO_ASSETS_ROOT/Assets" "$ROBODOJO_ROOT/Assets"

      在资源的最终挂载位置开启写权限，生成本地运动规划所需的 ``Assets/Robots/x5/curobo.yml``。

      .. code-block:: bash

         (cd "$ROBODOJO_ASSETS_ROOT" && \
           python "$ROBODOJO_ROOT/utils/update_embodiment_config_path.py")

      在 RoboDojo 源码目录中修改两处相机配置，开启深度图和标定参数输出。

      - 在 ``env_cfg/arx_x5.yml`` 的 ``observation.vision`` 下，将 ``depth``、``intrinsic_matrix`` 和 ``extrinsic_matrix`` 设为 ``true``，并保留 ``approximate_depth: false``。
      - 在 ``env_cfg/camera/camera_config.yml`` 的 ``annotator`` 下，为 ``cam_head``、``cam_left_wrist`` 和 ``cam_right_wrist`` 分别设置 ``enabled: true``，取消注释各自的 ``distance_to_image_plane_capture`` 配置块，并保留 ``type: distance_to_image_plane`` 和 ``device: cpu``。

3. **启动 VPP2 和 SAM3。** 在两个独立终端中（环境准备见 `VLA 配置`_ 与 `SAM3 配置`_），分别启动动作模型服务（端口 9201）与感知服务（端口 9200），评测期间保持运行：

   .. code-block:: bash

      # 终端 A（VPP2 环境）
      python -m components.models.vpp2.server --model-path /path/to/vpp2 \
        --host 127.0.0.1 --port 9201

      # 终端 B（SAM3 环境，已导出 SAM3_CHECKPOINT_PATH）
      python -m components.models.sam3.server --transport socket \
        --host 127.0.0.1 --port 9200
4. **运行一个回合。** 回到第 1 步的终端，用 ``stack_bowls`` 的布局 0 验证评测流程，指定一个尚不存在的输出目录。

   .. code-block:: bash

      python -m robots.robodojo.xpolicylab \
        --runtime-root "$ROBODOJO_ROOT" --task stack_bowls --seed 1 --layouts 0 \
        --am-endpoint socket://127.0.0.1:9201 --sam3-endpoint socket://127.0.0.1:9200 \
        --planner codex --model gpt-6.2-astra \
        --reasoning-effort high --timeout 4800 --output-dir ./runs/stack-bowls-s1-l0

   在 ``./runs/stack-bowls-s1-l0/result-check.json`` 中确认 ``videos_complete`` 为 ``true``，即三路录像齐全。

全量评测与结果汇总
~~~~~~~~~~~~~~~~~~

1. **运行全量评测。** 单回合验证通过后，评测全部四个维度。示例中的 ``--worker 0:0`` 将官方评测客户端和本地运动规划都分配到 0 号 GPU。

   .. code-block:: bash

      python -m robots.robodojo.xpolicylab \
        --runtime-root "$ROBODOJO_ROOT" \
        --dimensions generalization precision memory long-horizon --seed 1 \
        --worker 0:0 --am-endpoint socket://127.0.0.1:9201 \
        --sam3-endpoint socket://127.0.0.1:9200 \
        --planner codex --model gpt-6.2-astra --reasoning-effort high \
        --timeout 4800 --output-dir ./runs/robodojo-s1

2. **查看结果。** 整个批次完成后，可在输出目录的 ``official-results/_summary.md`` 查看官方汇总表。单任务运行（如 ``runs/stack-bowls-s1-l0/``）与批量输出中的各任务子目录（``runs/robodojo-s1/<task>/``）目录结构一致：

   .. code-block:: text

      # 单任务目录（单任务运行或 runs/robodojo-s1/<task>/）
      runs/stack-bowls-s1-l0/
      ├── result-check.json
      ├── manifest.json              # 记录下方的 result_dir 路径
      └── episodes/<tag>/<attempt>/report.json

      # 官方评测客户端产物（路径见 manifest.json 中的 result_dir）
      <result_dir>/
      └── _result.json

      # 完整批次汇总
      runs/robodojo-s1/
      ├── <task>/                    # 同上单任务目录结构
      └── official-results/_summary.md

   .. list-table::
      :header-rows: 1

      * - 路径
        - 查看内容
      * - ``result-check.json``
        - 已核验的布局、分数和录像状态。
      * - ``manifest.json``
        - 按 ``result_dir`` 找到官方结果和录像。
      * - ``<result_dir>/_result.json``
        - 官方评测客户端给出的各回合成败和进度分。
      * - ``episodes/<tag>/<attempt>/report.json``
        - 单次尝试的规划结果。
      * - ``official-results/_summary.md``
        - 全部维度的汇总成绩。

3. **按需重新汇总。** 要重新生成已完成批次的汇总表，运行以下命令。

   .. code-block:: bash

      python -m robots.robodojo.xpolicylab \
        --runtime-root "$ROBODOJO_ROOT" --summarize --output-dir ./runs/robodojo-s1

   批次未完成时，按下方说明补跑并合并结果。

.. dropdown:: 回合选取规则与 ``deposit_coin`` 备用布局

   官方评测客户端判为失败的回合仍计入成绩，且 XPolicyLab 运行器不会自动重试失败回合。若运行因异常未能产出原生结果，可换一个新的 ``--output-dir`` 手动重试一次（同一任务变体、seed 和布局只计入最终一次结果）；若重试后仍因基础设施故障拿不到结果，则按编号选用下一个已发布的备用布局。入榜的 1,700 个回合中共有 1,236 个成功（合并计数成功率 72.71%；上表 74.44% 为四维等权平均）、464 个任务失败，规划超时和基础设施错误均为 0。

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

   汇总全部 46 个任务变体时，先新建空目录 ``./runs/combined``。在每个任务的 ``manifest.json`` 中找到 ``result_dir``\ （主批次位于 ``./runs/robodojo-s1/<task>/manifest.json``，单独补跑的任务使用补跑目录中的清单，如 ``./runs/deposit-coin-s1-50/manifest.json``），将该官方结果目录软链接为 ``./runs/combined/<task>``，再运行汇总命令：

   .. code-block:: bash

      python -m robots.robodojo.xpolicylab --runtime-root "$ROBODOJO_ROOT" \
        --summarize --seed 1 --output-dir ./runs/combined

.. dropdown:: XPolicyLab 运行器参数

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
        - 运行中的 VPP2 RPC 服务地址（``--task`` 和 ``--dimensions`` 必填，``--summarize`` 模式可省略；仅支持 VPP2）。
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
        - 单任务或单 worker 批次中，分别指定官方评测客户端和本地 cuRobo 运动规划使用的 GPU。
      * - ``--worker ENV_GPU:POLICY_GPU``
        - 单 worker
        - 仅批量模式。分别指定官方评测客户端和本地 cuRobo 的 GPU。可多次传入以并行运行多个 worker。
      * - ``--dry-run``
        - ``false``
        - 仅批量模式。检查运行环境和批次配置，不创建输出目录。省略 ``--memory-dir`` 时仍会下载记忆。
      * - ``--resume``
        - ``false``
        - 仅批量模式。校验已完成的任务，运行尚未开始的任务。失败或中断的任务需换目录重跑。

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

如果 ``robodojo_env_server.log`` 显示 NVIDIA 场景素材下载失败，检查网络连接，或按下方步骤准备本地副本。

.. dropdown:: 离线素材准备
   :name: robodojo-local-nvidia-assets

   在可联网的机器上下载 Isaac 5.0 资源包的三个分卷（合计约 150 GB），预留合并和解压空间。将解压得到的 ``Assets/`` 目录复制到离线机器上，最终路径为 ``/path/to/nvidia-assets/Assets/``。

   .. code-block:: bash

      mkdir -p /path/to/nvidia-assets
      cd /path/to/nvidia-assets
      wget -c https://download.isaacsim.omniverse.nvidia.com/isaac-sim-assets-complete-5.0.0.zip.{001,002,003}
      cat isaac-sim-assets-complete-5.0.0.zip.{001,002,003} > isaac-sim-assets-complete-5.0.0.zip
      unzip isaac-sim-assets-complete-5.0.0.zip
      test -d Assets/Isaac/5.0/Isaac && test -d Assets/Isaac/5.0/NVIDIA

   在运行 RPent 的终端中，将 ``ROBODOJO_USD_ASSET_PREFIX`` 指向包含 ``Assets/`` 的目录，例如 ``export ROBODOJO_USD_ASSET_PREFIX=/path/to/nvidia-assets``。RoboDojo 会从这里加载匹配的 5.0 版场景素材。其他版本见 `NVIDIA 离线场景素材说明 <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_faq.html#isaac-sim-setup-assets-content-pack>`_。

.. dropdown:: 精简版 Ubuntu 容器缺少 libXt.so.6

   如果环境日志报错 ``libXt.so.6: cannot open shared object file``，在容器镜像中安装缺少的库。

   .. code-block:: bash

      apt-get update && apt-get install -y libxt6
