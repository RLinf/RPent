ARX5 双臂
=========

将双臂和三台 RealSense 相机接入 RPent，再用右臂\ :doc:`抓起小熊 <../real_world_demos/arx5>`\ 并竖直抬高 5 cm。

安装
----

在 Ubuntu 24.04 x86_64 主机上准备 Git 和 uv。左右臂各接一个 SocketCAN 适配器，头部和左右腕各接一台相机。以下 SDK 版本需要 CPython 3.12。每次打开新终端，先进入 ``~/RPent`` 并激活 ``.venv-arx5``。

.. code-block:: bash

   cd "$HOME"
   git clone --depth 1 --branch dev/rpent-lento https://github.com/RLinf/RPent.git
   cd RPent
   ./rpent-install.sh install robot-arx5 --python 3.12 --venv .venv-arx5
   source .venv-arx5/bin/activate

默认在机器人主机上运行规划器。请先在运行规划器的主机上按\ :ref:`PyRUA 沙箱说明 <pyrua-sandbox>`\ 安装并验证沙箱，供规划器执行 Python 工具。

准备机器人主机
--------------

在 RPent 目录下安装驱动依赖。RLinf 导入相机驱动时会加载调度模块，因此还需要 Ray 和 PyTorch。这里用 CPU 版 PyTorch，无需启动 Ray 集群。

.. code-block:: bash

   git clone https://github.com/RLinf/RLinf.git "$HOME/RLinf"
   git -C "$HOME/RLinf" checkout --detach 534de60e5086563db5ffd2b1eecc30d0897bb238
   git clone https://github.com/ARXroboticsX/ARX5_beta.git "$HOME/ARX5_beta"
   git -C "$HOME/ARX5_beta" checkout --detach 6768e886935c7a8a368e4dc29adfe10a8b7ca473
   uv pip install -r "$HOME/RLinf/requirements/embodied/envs/arx5.txt"
   uv pip install --torch-backend cpu 'ray>=2.47' 'torch>=2.5'
   uv pip check

设置模块搜索路径，检查驱动能否导入。以下检查不会打开设备。

.. code-block:: bash

   export PYTHONPATH="$HOME/RLinf:$HOME/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"
   python -c 'from bimanual import SingleArm; from rlinf.robotics.parts.arms.arx5 import ARX5Arm; from rlinf.robotics.parts.cameras import RealSenseCamera; import pyrealsense2'

按 `厂商 CAN 配置说明 <https://github.com/ARXroboticsX/ARX5_beta/blob/6768e886935c7a8a368e4dc29adfe10a8b7ca473/readme-CN.md>`_ 分别配置并启动两个接口。下文左臂用 ``can1``，右臂用 ``can3``，默认型号为 X5-2023。X5-2025 需在对应服务命令中加上 ``--arm-type 2``。检查接口和相机序列号后复制标定模板。

.. code-block:: bash

   ip -brief link show can1
   ip -brief link show can3
   python -c 'import pyrealsense2 as rs; print([d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()])'
   cp robots/arx5/config/example.yaml station.yaml

填写工作站配置
--------------

将实测标定值填入 ``station.yaml``。平移量用米，桌面坐标系的 +Z 应指向上方。

* **双臂**：``endpoint`` 填各自的本地服务地址。``table_from_base`` 填该臂从基座坐标系到桌面坐标系的 4×4 刚体变换矩阵。按关节角复位时，在各自的 ``home_joints_rad`` 中填入实测的六个关节角（弧度）。按桌面位姿复位时可留空。
* **相机**：在 ``station.yaml`` 中取消顶层字段 ``camera_endpoint`` 的注释。逐台核对安装位置和序列号，给 ``serial`` 的值加上引号。``size`` 要选彩色和深度流都支持的分辨率。模板中头部为 1280×720，两腕为 640×480。
* **夹爪**：``j6_to_tcp_m`` 填从 J6 到夹爪中心的实测向量，用 J6 坐标表示。模板值沿局部 +X 方向 0.12 m。
* **定位**：在 ``station.yaml`` 顶层设置 ``molmo_endpoint``，填写规划器访问 Molmo 的地址（例如 ``http://<inference-server>:28320``；若使用下文可选的 SSH 转发则填 ``http://127.0.0.1:33683``）。

.. code-block:: yaml

   camera_endpoint: http://127.0.0.1:55284
   molmo_endpoint: http://<inference-server>:28320

相机服务和规划器共用同一份 ``station.yaml``。若相机驱动没有带时间戳的帧缓存，将 ``live_observation.enabled`` 设为 ``false``，观察器将改用完整快照。

.. _arx5-camera-calibration:

标定三台相机
------------

安装好相机后，按自己的工作站布局分别标定头部、左腕和右腕相机的外参。RPent 从 RealSense 彩色图像流读取内参。请将各相机从彩色光学坐标系到下表目标坐标系的变换填入 ``station.yaml`` 中对应的 ``parent_from_camera``。

.. list-table::
   :header-rows: 1
   :widths: 22 32 46

   * - 相机
     - 目标坐标系
     - 标定方法
   * - ``head``
     - 桌面坐标系
     - 测量标定板在桌面上的位姿，用固定的头部相机观测标定板。
   * - ``left_wrist``
     - 左臂 J6 坐标系
     - 用左腕图像和对应时刻的左臂 J6 位姿做手眼标定。
   * - ``right_wrist``
     - 右臂 J6 坐标系
     - 用右腕图像和对应时刻的右臂 J6 位姿单独做手眼标定。

标定每台腕部相机时，固定标定板，从多个腕部姿态采集图像，并逐帧记录同侧 J6 位姿。相机安装位置变动后，需要重新标定该相机。抓取前，用未参与标定的标定板角点复核定位结果。

矩阵 ``A_from_B`` 将 B 坐标系中的点变换到 A 坐标系。把 3×3 旋转矩阵放在左上角，平移量以米为单位填在最后一列，最后一行填 ``[0, 0, 0, 1]``。如果标定工具输出的变换方向相反，先求逆。

启动机械臂服务前，检查 ``station.yaml`` 的配置结构、相机序列号和刚体变换矩阵。通过后会输出 ``OK``。

.. code-block:: bash

   python -c 'from pathlib import Path; from robots.arx5.observation import ArxConfig; ArxConfig.load(Path("station.yaml")); print("OK")'

.. _arx5-arm-services:

启动双臂和相机服务
------------------

.. warning::

   启动机械臂服务会初始化电机，并允许运动和复位。启动前清空双臂工作区，安排现场操作员守在急停装置旁。

在机器人主机上打开三个终端，分别运行左臂、右臂和相机服务。两臂服务使用同一个锁目录。先在每个终端运行以下命令。

.. code-block:: bash

   cd ~/RPent
   source .venv-arx5/bin/activate
   export PYTHONPATH="$HOME/RLinf:$HOME/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"

在第一个终端启动左臂服务。

.. code-block:: bash

   python -m robots.arx5.env_server --arm left --can-port can1 \
     --port 55283 --lock-dir "$HOME" --enable-motion --enable-joint-home

在第二个终端启动右臂服务。

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --lock-dir "$HOME" --enable-motion --enable-joint-home

在第三个终端启动独立相机服务。它采集头部和双腕的三路 RGB-D 图像，并从左右臂服务读取各自的位姿。只有相机服务使用 ``--station-config``。

.. code-block:: bash

   python -m robots.arx5.camera_server --station-config station.yaml

.. _arx5-reset:

双臂复位
--------

在机器人主机上直接调用控制器，无需规划器。示例中，每侧 J6 的目标位置在各自基座原点前方 5 cm，横向偏移为 0，距桌面 35 cm。夹爪向下倾斜 45°。

确认两臂服务均已就绪。首次复位前，在机器人主机另开一个终端，进入 ``~/RPent``，激活 ``.venv-arx5`` 并按上文设置 ``PYTHONPATH``。先预检双臂，预检不会张爪或移动机械臂。

``--tabletop`` 依次指定前伸量、横向偏移、J6 离桌高度（前三项单位为米）和夹爪下倾角（度）。每只臂以自身基座原点在桌面上的投影为起点，以基座 +X 在桌面上的投影为前方。两臂分别使用各自的 ``table_from_base`` 求解关节角。

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both \
     --tabletop 0.05 0 0.35 45

核对两臂预检结果中的 J6 和夹爪中心最低高度、关节行程和预计耗时。

.. warning::

   预检不检查双臂互碰或周围障碍物。执行前确认两爪为空、两臂回程无阻挡，人员已撤出运动范围，操作员守在急停旁。

如果有任务正在运行，先结束任务。只要两臂服务保持就绪，**以后每次复位都只需运行以下命令**。

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both \
     --tabletop 0.05 0 0.35 45 --execute

每次执行都会自动预检双臂。两臂均通过后，先张开右爪并让右臂回位，再张开左爪并让左臂回位。确认终端依次输出 ``right reset complete`` 和 ``left reset complete``。如果中途停止，先检查两臂的实际位置。

只复位一侧时，把 ``both`` 换成 ``left`` 或 ``right``。如需回到记录的关节角，在预检和执行命令中都省略 ``--tabletop`` 及其四个参数，控制器会使用 ``home_joints_rad``。

.. _arx5-inference:

端云部署
--------

本例将\ **机器人主机**\ （运行 RPent 规划器、双臂控制服务和独立相机服务）连接到\ **推理服务器**\ （运行 Qwen 规划与 Molmo 定位）。

保持双臂和相机服务运行。另开一个交互终端作为规划器终端，远程登录可用 ``ssh -t``。在此终端激活环境，后续的服务检查、定位和抓取都在这里运行。

.. code-block:: bash

   cd ~/RPent
   source .venv-arx5/bin/activate

.. dropdown:: 可选：从独立的规划器主机连接工作站

   如果规划器单独部署在另一台 Linux x86_64 主机上，请按上文安装相同版本的 RPent 和 PyRUA 沙箱。三个服务都只监听机器人主机的回环地址。在规划器主机的 RPent 目录下，替换 ``<user>`` 和 ``<robot-host>``，复制工作站配置，再按 ``station.yaml`` 中的端口号转发三个服务。

   .. code-block:: bash

      export ROBOT_HOST="<user>@<robot-host>"
      scp "$ROBOT_HOST:RPent/station.yaml" station.yaml
      ssh -N -o ExitOnForwardFailure=yes \
        -L 127.0.0.1:55283:127.0.0.1:55283 \
        -L 127.0.0.1:59295:127.0.0.1:59295 \
        -L 127.0.0.1:55284:127.0.0.1:55284 "$ROBOT_HOST"

   保持 SSH 转发运行。在规划器主机另开一个终端，进入 ``~/RPent`` 并激活 ``.venv-arx5``，再继续下文的检查。使用这种部署时，下文的推理服务检查、可选 SSH 转发和规划命令都在这台独立主机上运行。

在云端启动 Qwen 和 Molmo
~~~~~~~~~~~~~~~~~~~~~~~~

如果已有 Qwen 和 Molmo 服务，可直接跳到下文的推理服务检查。自行部署时，在推理服务器安装\ `RUAInfer <https://github.com/RLinf/RUAInfer>`_，参考\ `启动指南 <https://github.com/RLinf/RUAInfer/blob/main/docs/source-zh/rst_source/get_started/quickstart.rst>`_。

演示使用 Lento 团队微调的 Qwen。请向模型提供方获取该权重或已部署的推理服务地址。RPent 和 RUAInfer 的配置文件均不包含这份权重。也可使用其他支持工具调用的 Qwen 视觉模型，规划结果可能不同。

以 8 张 A800 为例，先在\ `Lento 配置文件 <https://github.com/RLinf/RUAInfer/blob/main/configs/lento/a800_8gpu.yaml>`_\ 中将 ``endpoints.qwen27b.model`` 设为实际的 Qwen 权重路径，核对 ``endpoints.molmo.model``。该预设还会启动分割服务，请将 ``/path/to/models/FastSAM-x.pt`` 替换为实际路径。然后在 RUAInfer 仓库根目录运行以下命令。

.. code-block:: bash

   ruainfer serve --config configs/lento/a800_8gpu.yaml

.. dropdown:: 可选：通过 SSH 转发推理端口

   如果规划器主机可以直接通过 HTTP 访问推理服务，无需配置 SSH 转发。仅在推理服务器无法直连时（例如位于防火墙或 `RLark <https://rlark.readthedocs.io/zh-cn/latest/quickstart/>`_ 跳板机后）使用端口转发。确认推理服务器已添加本机 SSH 公钥后，在规划器主机（或 RLark Local 容器外的宿主机）运行：

   .. code-block:: bash

      ssh -N -o ExitOnForwardFailure=yes \
        -p "<ssh-port>" \
        -L 127.0.0.1:26793:127.0.0.1:26793 \
        -L 127.0.0.1:33683:127.0.0.1:28320 \
        "<user>@<inference-server>"

   如需经过跳板机，可补充 ``-J "<jump-host>:<jump-port>"``\ （``<jump-host>``、``<jump-port>``、``<ssh-port>``、``<user>`` 与 ``<inference-server>`` 取自登录命令）。保持转发开启，并将下方 ``QWEN_URL`` 设为 ``http://127.0.0.1:26793/v1``，将 ``MOLMO_URL`` 与 ``station.yaml`` 中的 ``molmo_endpoint`` 均设为 ``http://127.0.0.1:33683``。

检查两项推理服务
~~~~~~~~~~~~~~~~

``rpent check-inference`` 用 ``MOLMO_URL`` 检查服务，实际定位读取 ``station.yaml`` 的 ``molmo_endpoint``。两处需保持一致（使用可选 SSH 转发时均填 ``http://127.0.0.1:33683``）。

Qwen 需支持兼容 OpenAI Chat Completions 的工具调用，Molmo 需支持 ``grounder.ground`` 表面点定位。RPent 根据 ``--planner-url`` 和 ``--planner-model`` 连接远端 Qwen，自动添加协议前缀 ``openai-chat:``，无需 OpenAI 账号。

清除当前终端已有的 OpenAI 密钥，再查询远端模型 ID。仅在服务无需认证时使用 ``EMPTY``，否则请使用部署方提供的密钥。

.. code-block:: bash

   unset OPENAI_API_KEY
   export RUAINFER_API_KEY=EMPTY
   export QWEN_URL=http://<inference-server>:26793/v1
   export MOLMO_URL=http://<inference-server>:28320
   curl -fsS -H "Authorization: Bearer $RUAINFER_API_KEY" "$QWEN_URL/models" \
     | python -m json.tool

在返回的 ``data`` 列表中找到实际部署的 Qwen 模型，将它的 ``id`` 原样填入下方的 ``<qwen-model-id>``。后续规划命令都在同一终端运行。

.. code-block:: bash

   export QWEN_MODEL_ID="<qwen-model-id>"
   rpent check-inference --roles planner grounder --planner-url "$QWEN_URL" \
     --planner-model "$QWEN_MODEL_ID" --planner-api-key "$RUAINFER_API_KEY" \
     --grounder-url "$MOLMO_URL"

两个角色都显示 ``[OK]`` 表示服务可达。下文的定位和抓取任务会实际调用模型。

.. _arx5-run-task:

运行任务
--------

定位小熊
~~~~~~~~

在双臂静止时将小熊放在右臂可达范围内，白色腹部朝上。人员撤出工作区后继续。

在规划器主机上运行以下命令，定位粉色蝴蝶结下方的白色腹部中心。这条命令不会移动机械臂。

.. code-block:: bash

   python -m tests.e2e_tests.arx5.ground --config station.yaml \
     --camera head --query 'center of the white belly of the brown teddy bear just below the pink bow'

成功后返回的 JSON 含 ``"found": true``、``observation_id``、桌面坐标系下以米为单位的 ``xyz``，以及提供深度的 ``depth_camera``。若退出码非零，先检查目标是否可见、深度是否有效以及标定是否正确。

将 ``xyz`` 与该点在桌面坐标系下的实测位置对照。如果腕部相机也能看到这个点，可用 ``--camera left_wrist`` 或 ``--camera right_wrist`` 复测。先看 ``depth_camera``，两次定位都可能使用头部深度。此时即使坐标一致，也无法单独验证腕部标定。

运行抓取任务
~~~~~~~~~~~~

.. warning::

   两臂控制器仍处于启用状态。确认两爪为空，清空双臂运动路径，并安排现场操作员守在急停装置旁。

在刚才检查推理服务的同一终端设置任务提示词。可以根据实际场景替换目标描述。

.. code-block:: bash

   TASK="Keep the right wrist orientation fixed throughout the task. Locate the \
   brown teddy bear, grasp it with the right arm, then lift it vertically by \
   5 cm. Stop and hold it in place once the lift is complete."

``--arx-only-arm right`` 只允许任务操作右臂和右爪，规划器仍能看到三路画面。``--stateless-tool-choice auto`` 允许 Qwen 在无法确定目标时直接用文字说明。此选项不强制定位，抓取前仍需核对目标位置。

下方命令使用 ``--no-async-observer`` 以同步模式执行抓取。每次运行请使用新的输出目录。ARX5 不支持 ``--tui`` 或 ``--dashboard``。

.. code-block:: bash

   rpent --robot arx5 --arx-config station.yaml --arx-only-arm right \
     --planner stateless --stateless-backend api --stateless-tool-choice auto \
     --no-async-observer \
     --planner-url "$QWEN_URL" --planner-model "$QWEN_MODEL_ID" \
     --planner-api-key "$RUAINFER_API_KEY" \
     --task-language "$TASK" --output-dir runs/arx5-pick

.. dropdown:: 移动指令和单位

   在桌面坐标系下，``move_pose`` 指定夹爪中心的位置，``move_delta`` 指定位移，``move_path`` 指定一系列夹爪中心路点，单位都是米。需要旋转时，``move_pose`` 可传入单位四元数 ``quaternion_xyzw``，``move_delta`` 可传入桌面坐标系下的旋转向量 ``rotation_vector_world``，单位为弧度。两者省略姿态参数时均保持实测腕姿。``move_path`` 全程保持腕姿。默认最小平移量为 2 mm。

.. _arx5-results:

查看结果
--------

规划器调用 ``finish`` 表示规划结束。抓取是否成功，还需结合现场情况和 ``runs/arx5-pick/`` 中的记录判断。

#. 在 ``code_policy/calls.jsonl`` 中确认抬升动作的 ``result.tool_result.goal_reached`` 为 ``true``。对比抬升前后的 ``result.state.arms.right.tcp_xyz``，桌面坐标系下的 Z 应增加约 0.05 m。
#. 核对 ``result.state.observation_id`` 与下一轮 ``stateless/turn_*.json`` 中三路图像的观测编号。按 ``result.step`` 查看 ``head.png/`` 和 ``right_wrist.png/`` 中的对应画面，确认小熊随夹爪离开桌面并保持在两指之间。
#. 如果缺少回执或图像，先检查 ``run.log`` 和双臂实际位置，再决定是否继续。

.. _arx5-shortfall:

机械臂未到位时如何排查
~~~~~~~~~~~~~~~~~~~~~~

如果机械臂中途停下或 ``goal_reached`` 为 ``false``，请查看 ``code_policy/calls.jsonl`` 中的 ``result.tool_result.status``。

* ``stationary_partial`` 表示机械臂在途中停稳，控制器已确认能保持当前位置。路径上可能有障碍物。机械臂回撤前，系统会阻止它沿原方向继续移动或闭爪。
* ``completed_ik_half_step`` 表示逆运动学求解器未能求出直达目标的轨迹，机械臂只走了一半。

这两种情况下，系统会阻止本轮后续的工具调用。下一轮，规划器会根据新图像和实测位姿自动重新规划。

``completed_with_pose_error`` 表示控制器已就绪，但 ``goal_reached`` 仍为 ``false``。到位超时后，若最新反馈确认机械臂已停稳，夹爪中心和 J6 的位置误差均不超过 15 mm，姿态误差不超过 18°，控制器可以恢复就绪。判定到位要求两处位置误差均不超过 5 mm，姿态误差不超过 3°。

抓取前，核对 ``result.state.arms.right.tcp_xyz``，并查看 ``result.tool_result`` 下的 ``tcp_error_mm``、``j6_error_mm`` 和 ``orientation_error_deg``。

可选的异步观察器
----------------

抓取示例默认同步运行。若要让视觉模型检查动作并在需要时请求重新规划，用下面两行替换抓取命令中含 ``--no-async-observer`` 的整行。示例复用规划器的模型服务，独立部署时请换成观察器的模型 ID、地址与密钥。

.. code-block:: text

   --async-observer --observer-model "$QWEN_MODEL_ID" \
     --observer-url "$QWEN_URL" --observer-api-key "$RUAINFER_API_KEY" \

观察器可能中断当前规划。可在任务输出目录的 ``stateless/async_observer.jsonl`` 中查看事件。现场操作员仍需守在急停装置旁。

停止与恢复
----------

* 要取消任务，在规划器主机的终端按 Ctrl+C。若动作正在执行，控制器会请求保持当前位置并检查反馈。
* 需要立即停机时，使用硬件急停。
* 出现 ``execution_unknown`` 或 ``operator_stop_unconfirmed`` 时，先托稳机械臂，在机器人主机上核对实际姿态和 CAN 反馈，再重启受影响的控制器。
* 动作后的观测失败时，先核对上一次动作回执，检查 SSH 转发和相机数据，再决定是否继续运动。

夹取任务中的 ``stationary_contact`` 表示夹爪在完全闭合前停止收拢，仍需从相机画面确认物体是否夹稳。

取下小熊、清空两臂回程路径后，在机器人主机上执行\ :ref:`双臂复位 <arx5-reset>`。

控制器选项
----------

启动各臂服务时，可按需配置提前复核和轨迹跟踪。

* 默认开启提前复核。执行笛卡尔运动时，如果机械臂连续停稳 0.6 秒，且这段时间内 J6 位置误差不超过 5 mm、姿态误差不超过 6°，控制器可在 4 秒超时前开始复核。``--no-early-recheck`` 会关闭提前复核和中途停稳后的保持功能。
* 启用 ``--tracking-config station.yaml`` 后，可在 ``code_policy/calls.jsonl`` 的 ``result.tool_result.tracking`` 中查看轨迹跟踪误差摘要。调用对应机械臂服务的 ``env.get_last_tracking_trace`` 可获取最近一次记录的笛卡尔轨迹采样数据。
* 启动机械臂服务时，同时指定 ``--tracking-config station.yaml`` 和 ``--adaptive-lift`` 可启用自适应抬升。夹爪张开且 ``move_delta`` 沿桌面 +Z 方向竖直上移 2–15 cm 时，控制器可在跟踪滞后时减速。请仅在空爪且路径畅通时测试。
