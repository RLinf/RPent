ARX5
====

用右臂抓起棕色小熊，保持腕姿不变，竖直抬高 5 cm。先用头部相机定位小熊的白色腹部，闭爪后再看右腕画面，确认两指夹住了躯干。

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item::
      :columns: 12 12 7 7

      .. figure:: ../../../_static/arx5-pick-head.png
         :alt: 右臂悬在桌面右侧的小熊上方，遮住了部分躯干
         :width: 100%

         头部相机 · 右臂移到小熊上方

   .. grid-item::
      :columns: 12 12 5 5

      .. figure:: ../../../_static/arx5-pick-wrist.png
         :alt: 右爪张开，能看到小熊的粉色蝴蝶结和白色腹部
         :width: 100%

         右腕相机 · 下探前检查两指与躯干的位置

在云端启动 Qwen 和 Molmo
-------------------------

在云端 GPU 服务器上安装\ `RUAInfer <https://github.com/RLinf/RUAInfer>`_，按\ `启动指南 <https://github.com/RLinf/RUAInfer/blob/main/docs/source-zh/rst_source/get_started/quickstart.rst>`_\ 准备模型权重并启动推理服务。已有可用服务时可跳过这一步。

以 8 张 A800 为例，先在\ `Lento 配置文件 <https://github.com/RLinf/RUAInfer/blob/main/configs/lento/a800_8gpu.yaml>`_\ 中将 ``endpoints.qwen27b.model`` 设为 Lento 微调的 Qwen 权重路径，核对 ``endpoints.molmo.model``。该预设还会启动分割服务，请将 ``/path/to/models/FastSAM-x.pt`` 替换为实际路径。然后在 RUAInfer 仓库根目录运行以下命令。

.. code-block:: bash

   ruainfer serve --config configs/lento/a800_8gpu.yaml

端云部署
--------

本例通过\ `RLark <https://rlark.readthedocs.io/zh-cn/latest/quickstart/>`_\ 连接两端。**Local 宿主机**\ 运行 RPent Lento 规划器、双臂控制服务和三路相机采集。**Cloud 节点**\ 上的 Qwen 负责规划推理，Molmo 负责定位。

按\ :doc:`ARX5 双臂配置指南 <../real_world_robots/arx5>`\ 完成\ :ref:`三台相机的标定 <arx5-camera-calibration>`。把棕色小熊放在右臂可达范围内，白色腹部朝上。人员撤出工作区后再\ :ref:`启动机械臂服务 <arx5-arm-services>`。在机器人主机上另开一个终端，运行以下命令。

.. code-block:: bash

   cd ~/RPent
   source .venv-arx5/bin/activate

.. dropdown:: 可选：从独立的规划器主机连接工作站

   如果规划器单独部署在另一台 Linux x86_64 主机上，请先按双臂配置指南的安装步骤安装相同版本的 RPent。机械臂服务只监听机器人主机的回环地址。在规划器主机的 RPent 目录下，替换 SSH 用户名和主机名，复制标定文件并转发两个端口。

   .. code-block:: bash

      export ROBOT_HOST="<user>@<robot-host>"
      scp "$ROBOT_HOST:RPent/station.yaml" station.yaml

   保持 SSH 转发运行。在规划器主机另开一个终端，进入 ``~/RPent`` 并激活 ``.venv-arx5``，再继续下文的检查。使用这种部署时，下文的云端 SSH 转发和规划命令都在这台独立主机上运行。

   .. code-block:: bash

      ssh -N -o ExitOnForwardFailure=yes \
        -L 127.0.0.1:55283:127.0.0.1:55283 \
        -L 127.0.0.1:59295:127.0.0.1:59295 "$ROBOT_HOST"

连接 RUAInfer 上的 Qwen 和 Molmo
--------------------------------

本例在 **Local 宿主机**\ 上运行 SSH、RPent 和下方的服务检查。请在宿主机终端操作，不要进入 RLark 的 Local 容器。云端已添加该用户的 SSH 公钥，本地 SSH 代理需要加载对应的私钥。

.. dropdown:: 通过 SSH 转发云端推理端口（RLark 示例）
   :open:

   在 Local 宿主机上另开一个终端。先从当前 RLark 作业的 Cloud 节点复制 SSH 连接信息，用它替换示例中的跳板机、SSH 端口、用户名和节点名。确认云端服务端口后执行以下命令，保持该终端开启。

   .. code-block:: bash

      export SSH_AUTH_SOCK=/run/user/$(id -u)/gcr/ssh
      ssh -N -o ExitOnForwardFailure=yes \
        -J 8.145.38.113:8306 \
        -p 2222 \
        -L 127.0.0.1:26793:127.0.0.1:26793 \
        -L 127.0.0.1:33683:127.0.0.1:28320 \
        root@jo-89a4eb6709424d1c-cloud-0

   * ``SSH_AUTH_SOCK`` 指向本地 SSH 代理的套接字。``$(id -u)`` 取当前用户的数字 ID。第一行适用于使用该路径的 GNOME GCR 代理。已有可用代理时跳过第一行，可用 ``ssh-add -l`` 检查已加载的密钥。
   * ``-N`` 只建立转发，不启动远程终端。连接后没有输出是正常现象。
   * ``-o ExitOnForwardFailure=yes`` 让 SSH 在无法建立转发时退出，例如本地端口已被占用。模型是否可用仍需在下方检查。
   * ``-J 8.145.38.113:8306`` 指定 RLark 跳板机的地址和 SSH 端口。
   * ``-p 2222`` 指定 Cloud 节点的 SSH 端口。``root@jo-89a4eb6709424d1c-cloud-0`` 中的 ``root`` 是登录用户，``@`` 后面是该作业的 Cloud 节点名。
   * 每个 ``-L`` 都按 ``本地监听地址:本地端口:云端目标地址:云端端口`` 填写。第一个 ``127.0.0.1`` 指 Local 宿主机，第二个指 Cloud 节点。

回到 Local 宿主机的规划器终端，按\ :ref:`PyRUA 沙箱说明 <pyrua-sandbox>`\ 安装并检查沙箱。下面的地址使用 ``-L`` 左侧的本地端口。

.. list-table::
   :header-rows: 1

   * - 服务
     - Cloud 端口
     - Local 端口
     - 规划器配置
   * - Qwen
     - ``26793``
     - ``26793``
     - ``QWEN_URL=http://127.0.0.1:26793/v1``
   * - Molmo
     - ``28320``
     - ``33683``
     - ``MOLMO_URL=http://127.0.0.1:33683``

``rpent check-inference`` 用 ``MOLMO_URL`` 检查服务，实际定位读取 ``station.yaml`` 的 ``molmo_endpoint``。两处都要填 ``http://127.0.0.1:33683``。如果修改本地转发端口，请同步更新这两处。

Qwen 需支持兼容 OpenAI Chat Completions 的工具调用，Molmo 需支持 ``grounder.ground`` 表面点定位。RPent 根据 ``--planner-url`` 和 ``--planner-model`` 连接云端 Qwen，自动添加协议前缀 ``openai-chat:``，无需 OpenAI 账号。

清除当前终端已有的 OpenAI 密钥，再查询云端模型 ID。仅在服务无需认证时使用 ``EMPTY``，否则请使用部署方提供的密钥。

.. code-block:: bash

   unset OPENAI_API_KEY
   export RUAINFER_API_KEY=EMPTY
   export QWEN_URL=http://127.0.0.1:26793/v1
   export MOLMO_URL=http://127.0.0.1:33683
   curl -fsS -H "Authorization: Bearer $RUAINFER_API_KEY" "$QWEN_URL/models" \
     | python -m json.tool

在返回的 ``data`` 列表中找到 Lento 微调的 Qwen 模型，将它的 ``id`` 原样填入下方的 ``<qwen-model-id>``。后续规划命令都在同一终端运行。

.. code-block:: bash

   export QWEN_MODEL_ID="<qwen-model-id>"
   rpent check-inference --roles planner grounder --planner-url "$QWEN_URL" \
     --planner-model "$QWEN_MODEL_ID" --planner-api-key "$RUAINFER_API_KEY" \
     --grounder-url "$MOLMO_URL"

两个角色都显示 ``[OK]`` 表示服务可达。下文的定位和抓取任务会实际调用模型。

定位小熊
--------

在规划器主机上运行以下命令，定位粉色蝴蝶结下方的白色腹部中心。这条命令不会移动机械臂。

.. code-block:: bash

   python -m tests.e2e_tests.arx5.ground --config station.yaml \
     --camera head --query 'center of the white belly of the brown teddy bear just below the pink bow'

成功后返回的 JSON 含 ``"found": true``、``observation_id``、桌面坐标系下以米为单位的 ``xyz``，以及提供深度的 ``depth_camera``。若退出码非零，先检查目标是否可见、深度是否有效以及标定是否正确。

将 ``xyz`` 与该点在桌面坐标系下的实测位置对照。如果腕部相机也能看到这个点，可用 ``--camera left_wrist`` 或 ``--camera right_wrist`` 复测。先看 ``depth_camera``，两次定位都可能使用头部深度。此时即使坐标一致，也无法单独验证腕部标定。

运行抓取任务
------------

.. warning::

   本任务只要求右臂运动，但双臂都能接收运动指令。确认两爪为空，清空双臂运动路径，并安排现场操作员守在急停装置旁。

在规划器主机的交互终端中设置任务提示词，远程登录可用 ``ssh -t``。可以根据实际场景替换目标描述。

.. code-block:: bash

   TASK="Keep the right wrist orientation fixed throughout the task. Locate the \
   brown teddy bear, grasp it with the right arm, then lift it vertically by \
   5 cm. Stop and hold it in place once the lift is complete."

下方命令使用 ``--no-async-observer`` 以同步模式执行抓取。每次运行请使用新的输出目录。ARX5 不支持 ``--tui`` 或 ``--dashboard``。

.. code-block:: bash

   rpent --robot arx5 --arx-config station.yaml \
     --planner stateless --stateless-backend api --stateless-tool-choice python \
     --no-async-observer \
     --planner-url "$QWEN_URL" --planner-model "$QWEN_MODEL_ID" \
     --planner-api-key "$RUAINFER_API_KEY" \
     --task-language "$TASK" --output-dir runs/arx5-pick

.. dropdown:: 移动指令和单位

   在桌面坐标系下，``move_pose`` 指定夹爪中心的位置，``move_delta`` 指定位移，``move_path`` 指定一系列夹爪中心路点，单位都是米。需要旋转时，``move_pose`` 可传入单位四元数 ``quaternion_xyzw``，``move_delta`` 可传入桌面坐标系下的旋转向量 ``rotation_vector_world``，单位为弧度。两者省略姿态参数时均保持实测腕姿。``move_path`` 全程保持腕姿。默认最小平移量为 2 mm。

停止与恢复
----------

* 要取消任务，在规划器主机的终端按 Ctrl+C。若动作正在执行，控制器会请求保持当前位置并检查反馈。
* 需要立即停机时，使用硬件急停。
* 出现 ``execution_unknown`` 或 ``operator_stop_unconfirmed`` 时，先托稳机械臂，在机器人主机上核对实际姿态和 CAN 反馈，再重启受影响的控制器。
* 动作后的观测失败时，先核对上一次动作回执，检查 SSH 转发和相机数据，再决定是否继续运动。

夹取任务中的 ``stationary_contact`` 表示夹爪在完全闭合前停止收拢，仍需从相机画面确认物体是否夹稳。

取下小熊、清空两臂回程路径后，在机器人主机上执行\ :ref:`双臂复位 <arx5-reset>`。
