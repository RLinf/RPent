ARX5 双臂
=========

先用 Molmo 在桌面上定位目标，再用 Qwen 控制右夹爪沿桌面坐标系的 +Z 方向抬高 3 cm。

.. figure:: https://arx-global.us/assets/img/x5.webp
   :alt: ARX X5 机械臂
   :figclass: rpent-robot-figure
   :align: center

   ARX X5 产品图，图片来源为 ARX。

安装
----

两台 Linux x86_64 主机都需要 Git 和 uv。

* **机器人主机**：使用 Ubuntu 24.04。左右臂各接一个 SocketCAN 适配器，头部和左右腕各接一台 RealSense RGB-D 相机。下文固定版本的厂商 SDK 需要 CPython 3.12。
* **规划器主机**：运行 RPent CLI，通过 SSH 连接机器人主机。规划用的 Qwen 视觉模型须支持 OpenAI Chat Completions 工具调用。定位用的 Molmo Role RPC 服务须支持 ``grounder.ground`` 表面点定位。示例中 Molmo 监听规划器主机的 33683 端口。

在\ **两台主机**\ 的主目录下检出同一版本的 RPent，安装 ARX5 组件。新终端都要进入这个仓库并激活环境。

.. code-block:: bash

   cd "$HOME"
   git clone --branch dev/rpent-lento https://github.com/RLinf/RPent.git
   cd RPent
   ./rpent-install.sh install robot-arx5 --python 3.12 --venv .venv-arx5
   source .venv-arx5/bin/activate

准备机器人主机
~~~~~~~~~~~~~~

在 RPent 仓库目录下，把上游驱动所需的依赖装入当前环境。SDK 仓库自带编译好的 Python 扩展和机械臂模型。

.. code-block:: bash

   git clone https://github.com/RLinf/RLinf.git "$HOME/RLinf"
   git -C "$HOME/RLinf" checkout --detach 534de60e5086563db5ffd2b1eecc30d0897bb238
   git clone https://github.com/ARXroboticsX/ARX5_beta.git "$HOME/ARX5_beta"
   git -C "$HOME/ARX5_beta" checkout --detach 6768e886935c7a8a368e4dc29adfe10a8b7ca473
   uv pip install -r "$HOME/RLinf/requirements/embodied/envs/arx5.txt"

在机器人主机的每个服务终端设置模块搜索路径，检查驱动能否导入。以下检查不会打开设备。

.. code-block:: bash

   export PYTHONPATH="$HOME/RLinf:$HOME/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"
   python -c 'from bimanual import SingleArm; from rlinf.robotics.parts.arms.arx5 import ARX5Arm; from rlinf.robotics.parts.cameras import RealSenseCamera; import pyrealsense2'

按 `厂商 CAN 配置说明 <https://github.com/ARXroboticsX/ARX5_beta/blob/6768e886935c7a8a368e4dc29adfe10a8b7ca473/readme-CN.md>`_ 分别配置并启动两个接口。下文左臂用 ``can1``，右臂用 ``can3``，默认型号为 X5-2023。X5-2025 需在对应服务命令中加上 ``--arm-type 2``。检查接口和相机序列号后复制标定模板。

.. code-block:: bash

   ip -brief link show can1
   ip -brief link show can3
   python -c 'import pyrealsense2 as rs; print([d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()])'
   cp robots/arx5/config/example.yaml station.yaml

将实测标定值填入 ``station.yaml``。平移量用米，桌面坐标系的 +Z 应指向上方。

* **双臂**：``endpoint`` 填各自的本地服务地址。``table_from_base`` 填该臂从基座坐标系到桌面坐标系的 4×4 刚体变换矩阵。需要回到初始姿态时，在各自的 ``home_joints_rad`` 中填入实测的六个关节角，单位为弧度。
* **相机**：三个 ``serial`` 分别填带引号的序列号。``size`` 要选彩色和深度流都支持的分辨率，模板中头部为 1280×720，两腕为 640×480。``parent_from_camera`` 填 4×4 变换矩阵：头部相机从光学坐标系变换到桌面坐标系，腕部相机从光学坐标系变换到同侧 J6 坐标系。
* **夹爪和定位服务**：``j6_to_tcp_m`` 填从 J6 到夹爪中心的实测向量，用 J6 坐标表示。模板值沿局部 +X 方向 0.12 m。``molmo_endpoint`` 填规划器主机能访问的 Molmo 地址。

启动机械臂服务
~~~~~~~~~~~~~~

.. warning::

   即使只读，打开 SDK 也会初始化机械臂。启动服务或执行动作前先清空工作区，并安排现场操作员守在急停装置旁。

先启动左臂服务，再在机器人主机的另一个终端启动右臂服务。两个服务共用同一锁目录。右臂服务负责三台相机，将对齐的 RGB-D 图像和双臂反馈合为一次观测。

.. code-block:: bash

   python -m robots.arx5.env_server --arm left --can-port can1 \
     --port 55283 --lock-dir "$HOME"

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --lock-dir "$HOME" --station-config station.yaml

从规划器主机连接工作站
~~~~~~~~~~~~~~~~~~~~~~

机械臂服务监听机器人主机的回环地址。在规划器主机的 RPent 仓库目录下，把 SSH 用户名和主机名替换为实际值，再复制标定文件。两端使用相同的转发端口，可以共用文件中的服务地址。

.. code-block:: bash

   export ROBOT_HOST="<user>@<robot-host>"
   scp "$ROBOT_HOST:RPent/station.yaml" station.yaml

在当前终端启动并保持 SSH 转发，后续步骤在规划器主机的另一个终端执行。

.. code-block:: bash

   ssh -N -o ExitOnForwardFailure=yes \
     -L 127.0.0.1:55283:127.0.0.1:55283 \
     -L 127.0.0.1:59295:127.0.0.1:59295 "$ROBOT_HOST"

按\ :ref:`PyRUA 沙箱说明 <pyrua-sandbox>`\ 安装并检查沙箱。将示例中的 Qwen 地址和模型 ID 替换为实际值。如果服务需要密钥，取消密钥设置行的注释并填入实际值。将 ``--grounder-url`` 改为 ``station.yaml`` 中的 ``molmo_endpoint``。如果模型服务监听在其他主机的回环地址，先把端口转发至规划器主机。

.. code-block:: bash

   export BASE_URL="http://<qwen-host>:<port>/v1"
   export MODEL_ID="<qwen-model-id>"
   # export OPENAI_API_KEY="<api-key>"
   rpent check-inference --roles planner grounder --planner-url "$BASE_URL" \
     --planner-model "$MODEL_ID" --planner-api-key "${OPENAI_API_KEY:-}" \
     --grounder-url http://127.0.0.1:33683

两个角色都显示 ``[OK]`` 表示服务可达。下文的定位和抬升任务会实际调用模型。

运行一个任务
------------

只读定位
~~~~~~~~

在规划器主机上选定相机，描述画面中可见的表面点。例如，在右腕相机前放一个橙色玩具，运行以下检查。

.. code-block:: bash

   python -m tests.e2e_tests.arx5.ground --config station.yaml \
     --camera right_wrist --query 'center of the orange toy'

成功后返回的 JSON 含 ``"found": true``、``observation_id``、桌面坐标系下以米为单位的 ``xyz``，以及提供深度的 ``depth_camera``。若退出码非零，先检查目标是否可见、深度是否有效以及标定是否正确。

抬高右夹爪 3 cm
~~~~~~~~~~~~~~~

在机器人主机上，托稳右臂并停止右臂只读服务。等服务退出后，在同一终端用原来的 CAN 接口和机械臂型号启动运动服务。X5-2025 须加上 ``--arm-type 2``。左臂服务保持只读。

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --lock-dir "$HOME" --station-config station.yaml --enable-motion

清空右夹爪上方和连杆运动路径。在规划器主机的交互终端运行抬升命令，远程登录可用 ``ssh -t``。每次运行使用新的输出目录。ARX5 不支持 ``--tui`` 或 ``--dashboard``。

.. code-block:: bash

   rpent --robot arx5 --arx-config station.yaml --planner stateless \
     --stateless-backend api --stateless-tool-choice python \
     --model "openai-chat:$MODEL_ID" --base-url "$BASE_URL" \
     --task-language 'Record both TCP positions. Use move_delta once on the right arm with dxyz=[0,0,0.03] in table coordinates and fixed orientation. End the cell. Next turn, report final minus initial right TCP Z and check that the left TCP stayed still. Finish without another move.' \
     --output-dir runs/arx5-lift

在桌面坐标系下，``move_pose`` 指定夹爪中心的位置，``move_delta`` 指定位移，``move_path`` 指定一系列夹爪中心路点，单位都是米。需要旋转时，``move_pose`` 可传入单位四元数 ``quaternion_xyzw``，``move_delta`` 可传入桌面坐标系下的旋转向量 ``rotation_vector_world``，单位为弧度。两者省略姿态参数时均保持实测腕姿。``move_path`` 全程保持腕姿。默认最小平移量为 2 mm。

查看结果
--------

用 ``runs/arx5-lift/`` 中的回执和图像核验本次抬升。

#. 打开 ``code_policy/calls.jsonl``，确认右臂只调用了一次 ``move_delta``，且 ``dxyz`` 为 ``[0, 0, 0.03]``。查看动作回执 ``result.tool_result``，其中的 ``goal_reached`` 应为真。夹爪中心和 J6 的位置误差（``tcp_error_mm`` 和 ``j6_error_mm``）均应不超过 5 mm，姿态误差 ``orientation_error_deg`` 应不超过 3°。
#. 核对动作后的 ``result.state.observation_id`` 与下一轮 ``stateless/turn_*.json`` 中三项 ``images[].observation_id`` 是否一致。根据桌面坐标 ``tcp_xyz`` 计算右夹爪终点与起点的 Z 坐标差，结果应约为 0.03 m。确认左夹爪的位置保持不变。
#. 按 ``result.step`` 在 ``head.png/``、``left_wrist.png/`` 和 ``right_wrist.png/`` 中找到同一步的图片。规划器调用 ``finish`` 后结束运行，操作员对照图片和现场验收。
#. 回执或图片缺失时，先用 ``run.log`` 排查控制器或观测错误，再决定下一步操作。

可选的异步观察器
----------------

要启用第二个视觉模型，在规划器主机的终端设置观察器的模型 ID 和 API 地址。观察器可中断当前动作程序并要求重新规划，事件记录在 ``stateless/async_observer.jsonl``。现场操作员仍需守在急停旁。

.. code-block:: bash

   export OBSERVER_MODEL="<observer-model-id>"
   export OBSERVER_URL="http://<observer-host>:<port>/v1"

运行抬升命令前，在命令末尾追加以下参数。

.. code-block:: text

   --async-observer --observer-model "$OBSERVER_MODEL" --observer-base-url "$OBSERVER_URL"

停止与恢复
----------

* 要取消任务，在规划器主机的终端按 Ctrl+C。若动作正在执行，控制器会请求保持当前位置并检查反馈。
* 需要立即停机时，使用硬件急停。
* 出现 ``execution_unknown`` 或 ``operator_stop_unconfirmed`` 时，先托稳机械臂，在机器人主机上核对实际姿态和 CAN 反馈，再重启受影响的控制器。
* 动作后的观测失败时，先核对上一次动作回执，检查 SSH 转发和相机数据，再决定是否继续运动。

夹取任务中的 ``stationary_contact`` 表示夹爪在完全闭合前停止收拢，仍需从相机画面确认物体是否夹稳。

需要让双臂回位时，先支撑双臂，再给两条服务启动命令加上 ``--enable-motion --enable-joint-home`` 并重启。在规划器主机上预览，核对双臂 J6 和夹爪中心的最低高度、关节行程和预计耗时。

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both

先托住夹爪中的物体，清空双臂的回程路径，再执行回位。控制器会重新预览两条路径，先打开右夹爪并让右臂回位，再对左侧执行相同步骤。确认终端中左右臂都报告回位完成。

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both --execute
