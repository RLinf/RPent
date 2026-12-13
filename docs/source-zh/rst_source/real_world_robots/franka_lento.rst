.. _franka-native-lento:

用 Lento 部署单臂 Franka
=============================

Lento 是 RPent 的无状态代码规划器。先在机器人主机配置 FR3、Robotiq 和两台相机，再按规划器所在位置选择一种部署方式。

- :ref:`在机器人主机上运行规划器 <franka-lento-rlark>`：SSH 直连和 RLark 均可使用。机器人主机运行 RPent，GPU 服务器运行 RUAInfer。
- :ref:`在 GPU 服务器上运行规划器 <franka-lento-direct>`：通过 SSH 远程端口转发连接机器人主机上的独立硬件服务。

首次配置
---------------

按 :doc:`单臂 Franka <franka>` 安装 ``robot-franka`` 并完成双相机标定。运行 RPent 的主机还需安装 :ref:`Python 沙箱 <pyrua-sandbox>`，确保 ``nono`` 在命令搜索路径中。GPU 服务器按 `RUAInfer 快速开始 <https://rlinf.github.io/RUAInfer/zh/rst_source/get_started/quickstart.html>`_ 启动 Lento。下文使用 H100 示例的端口。

在机器人主机上准备实时内核并激活 Robotiq 夹爪。从 `Orbbec SDK 发布页 <https://github.com/orbbec/OrbbecSDK_v2/releases>`_ 下载 Linux 版，将 ``native.orbbec_sdk`` 设为包含 ``include/`` 和 ``lib/libOrbbecSDK.so`` 的目录。在 Ubuntu 上安装 C++17 编译器、JPEG 开发包和录像所需的 FFmpeg。

.. code-block:: bash

   sudo apt install build-essential libjpeg-turbo8-dev ffmpeg

在仓库根目录激活环境并复制配置模板。

.. code-block:: bash

   source .venv-franka-real/bin/activate
   cp -n robots/franka/config/native.yaml ~/franka-native.yaml

在 ``~/franka-native.yaml`` 中填入所有 ``null`` 项，核对标定文件和 SDK 路径。

- ``robot`` 和 ``cameras.devices`` 填写控制器 IP、夹爪串口和相机序列号。
- ``workspace`` 填写现场测定的末端位姿上下界，单位为米和弧度。
- ``native`` 填写 FR3 的 URDF 路径和指垫中心在法兰系中的实测坐标（米）。``native.femto_rotation_deg`` 必须填整数。Femto 倒装时填 ``180``，正装时填 ``0``。SDK 同步旋转彩色和深度图，采集程序换算内参。调整支架后重新标定。

在启动硬件服务前检查相机。首次检查会自动编译并缓存 Femto 采集程序。

.. code-block:: bash

   python -m robots.franka.native.check_cameras --robot-config ~/franka-native.yaml

检查只打开相机。规划和观察两项都应显示 ``[OK]``，腕部图和全局图的尺寸均为 ``(512, 512, 3)``。规划帧还需包含有效的全局深度。

.. dropdown:: 规划终端的网络环境

   示例使用免密的本机回环地址。若终端继承了代理设置，在该终端中执行一次以下命令。

   .. code-block:: bash

      unset ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy

.. _franka-lento-rlark:

在机器人主机上运行规划器
--------------------------------

在机器人主机上完成首次配置，再通过 SSH 转发 GPU 服务器的推理端口。保持隧道连接即可连续运行任务。

- **SSH 直连**：将下文的 ``rlark-cloud`` 替换为 ``user@gpu-host`` 或 GPU 服务器的 SSH 别名。
- **RLark**：机器人主机对应 Local，GPU 服务器对应 Cloud。将 SSH 别名 ``rlark-cloud`` 的 ``HostName`` 设为 Cloud 内网 IPv4 地址。用 ``ip route get <Cloud-IP>`` 查看路由，RLark 组网应显示 ``dev gnet0``。

.. dropdown:: 建立持久 SSH 隧道（多次任务共用）

   在机器人主机上转发服务发现、Qwen 和 Molmo 的端口。转发端口与 Cloud 返回的角色地址保持一致。规划器和观察器共用 Qwen。

   .. code-block:: bash

      ssh -MNf -S ~/.ssh/rpent-rlark.sock -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
        -L 127.0.0.1:8080:127.0.0.1:8080 \
        -L 127.0.0.1:26793:127.0.0.1:26793 \
        -L 127.0.0.1:28320:127.0.0.1:28320 rlark-cloud

   用 ``ssh -S ~/.ssh/rpent-rlark.sock -O check rlark-cloud`` 查看状态，全部任务结束后用 ``ssh -S ~/.ssh/rpent-rlark.sock -O exit rlark-cloud`` 关闭隧道。

在机器人主机的 RPent 根目录激活环境，确认三个角色都显示 ``[OK]``。

.. code-block:: bash

   source .venv-franka-real/bin/activate
   export OPENAI_API_KEY=EMPTY
   rpent check-inference --ruainfer-url http://127.0.0.1:8080 --roles planner observer grounder

按 :doc:`玉米搬运示例 <../real_world_demos/single_franka>` 布置场景，完成 :ref:`硬件安全检查 <franka-hardware-safety>`。``--franka-native`` 会在任务开始时启动硬件服务，在退出时关闭它。

.. code-block:: bash

   rpent --robot franka --franka-native --robot-config ~/franka-native.yaml \
     --planner stateless --policy-mode code --stateless-backend api --no-am \
     --ruainfer-url http://127.0.0.1:8080 \
     --franka-task "在桌面找到玉米，全程保持夹爪初始朝向。夹稳后竖直抬离桌面，放进红色盘子。放稳后松开夹爪，向上退开，结束任务。"

需要录像时，给上面的 ``rpent`` 命令添加 ``--franka-record-femto``。关闭录像时两路相机仍持续取流。

.. _franka-lento-direct:

在 GPU 服务器上运行规划器
----------------------------------------

两台主机安装同一版本的 RPent。将配置和两份标定文件同步到 GPU 服务器，更新 ``perception.calibration`` 中的本机路径。完成 :ref:`硬件安全检查 <franka-hardware-safety>` 后，在机器人主机启动硬件服务。每次启动使用新的输出目录。

.. code-block:: bash

   HW_DIR="$(mktemp -d "$HOME/franka-hw.XXXXXXXX")" && \
   python -m robots.franka.native.server --robot-config ~/franka-native.yaml \
     --port 9700 --output-dir "$HW_DIR"

在机器人主机另开终端，用允许远程转发的 SSH 账号登录 GPU 服务器。

.. code-block:: bash

   ssh -tt -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
     -R 127.0.0.1:9700:127.0.0.1:9700 user@gpu-host

.. _franka-lento-check:

检查双机连接
-------------------------------

在 GPU 服务器的 RPent 根目录执行。第一项通过隧道读取两路相机，第二项验证 RUAInfer 的三个角色。

.. code-block:: bash

   source .venv-franka-real/bin/activate
   export OPENAI_API_KEY=EMPTY
   python -m robots.franka.native.check_cameras --env-endpoint http://127.0.0.1:9700
   rpent check-inference --ruainfer-url http://127.0.0.1:8080 --roles planner observer grounder

所有检查显示 ``[OK]`` 后，在当前 SSH 会话运行 :doc:`玉米搬运示例 <../real_world_demos/single_franka>`。任务结束后在机器人主机按 Ctrl+C 停止硬件服务，再退出 SSH。

任务间手动操作
----------------

使用 ``--franka-native`` 时，任务退出后会自动释放设备，可直接在机器人主机上执行以下命令。使用 ``--env-endpoint`` 连接独立硬件服务时，先停止该服务。确认机械臂空闲，运动路径和夹指间无人、无障碍物，松爪前托稳负载。以下命令使用 ``~/franka-native.yaml``，可用 ``--robot-config`` 指定其他配置。无需启动相机或推理服务。

先在现场确认初始姿态，执行一次保存命令。它记录当前七个关节角，默认写入配置文件旁的 ``franka-native.home.json``，已有文件会保留。

.. code-block:: bash

   python -m robots.franka.native.manual save-home

按需选择一条夹爪命令。``status`` 读取反馈，``open`` 张开，``close`` 闭合。闭合后 ``gOBJ=2`` 表示检测到物体，``gOBJ=3`` 表示到达请求位置。

.. code-block:: bash

   python -m robots.franka.native.manual status
   python -m robots.franka.native.manual open
   python -m robots.franka.native.manual close

回位采用关节运动，夹爪开合状态保持不变。核对当前和目标关节角，确认整个路径有足够净空后输入 ``HOME``。程序检查实测位姿，不规划避障路径。使用已有位姿时，给命令追加 ``--home-file ~/home.json``。文件中的 ``q`` 为七个关节角，``joint_unit`` 为 ``rad``。使用旧文件前核对所属机械臂。

.. code-block:: bash

   python -m robots.franka.native.manual home

仓库提供了本实验室的 FR3 参考位姿。核对机械臂安装方式、末端工具和运动路径后，可在仓库根目录显式选用它，保留本地保存的初始位姿。

.. code-block:: bash

   python -m robots.franka.native.manual home --home-file robots/franka/config/fr3_home.json

.. _franka-lento-observer:

异步观察与动作中断
----------------------

使用 ``--planner stateless`` 时，按任务选择观察方式。下列选项适用于 SSH 直连和 RLark。

- **关闭异步观察**。默认关闭。省略所有观察器参数，或指定 ``--no-async-observer``。
- **只在规划期间和动作结束后观察**。使用 ``--async-observer --no-observer-mid-act``。发现异常时，观察器可以请求重新规划。
- **动作执行期间也取图**。使用 ``--async-observer --observer-mid-act-poll-interval-s 0.5 --observer-mid-act-min-steps 1``。开启异步观察时默认启用 ``--observer-mid-act``，但定时取图间隔默认为 0。Franka 的阻塞运动需要正数间隔才能在动作中轮询相机。

上述参数让观察器每 0.5 秒轮询一次，从第 1 个采样开始检查。``--observer-mid-act-confirm-count`` 默认为 2，最近 3 次检查中有 2 次确认异常时请求中断当前动作。规划期间的取图间隔由 ``--observer-planning-poll-interval-s`` 单独控制，默认 0.5 秒。查看任务目录中的 ``stateless/async_observer.jsonl`` 核对观察结果。

自部署推理服务的接口
------------------------------

自行实现推理服务时，按 `RUAInfer 服务接口与角色契约 <https://rlinf.github.io/RUAInfer/zh/rst_source/architecture/protocol.html>`_ 对接下列接口。

- **服务发现**　``GET /v1/ruainfer/manifest`` 返回 ``roles``。每个角色提供 ``url``、``protocol`` 和 ``model_id``。独立地址可通过 ``--planner-url``、``--planner-model``、``--observer-url``、``--observer-model`` 和 ``--grounder-url`` 指定。``--observer-model`` 直接填写模型 ID，省略 ``openai-chat:`` 前缀。
- **规划与观察**　``openai_http`` 使用含 ``/v1`` 的基础地址，支持 ``POST /v1/chat/completions`` 多模态输入。规划器支持工具调用。健康检查查询 ``GET /health`` 或 ``GET /v1/models``。
- **视觉定位**　``role_rpc`` 提供 ``GET /health`` 和 ``POST /rpc``。请求包含 ``method`` 和 ``kwargs``。``grounder.describe`` 返回服务信息，``grounder.ground`` 接收 ``image``、``query`` 和 ``mode=manipulation``。响应的 ``result`` 包含 ``found`` 和 ``point_xy``，像素按列、行排列。图像为 PNG 字节，MessagePack 直接传输二进制，JSON 使用 ``{"__bytes__": true, "data": "<base64>"}``。

原生后端配置参考
------------------------

``native.global_depth_offset_base_m`` 修正全局投影点，``native.global_grasp_offset_base_m`` 只修正全局预抓取点。两者均为基座系下的三维平移，单位为米，默认值为 ``[0, 0, 0]``。

输出目录中的 ``native_motion.jsonl`` 记录运动诊断。

.. dropdown:: 可选的 XVisio 腕部相机

   使用仅输出 RGB 图像的 XVisio 时，将 ``cameras.devices.wrist_1.type`` 设为 ``xvisio_fisheye``，省略 ``perception.calibration.wrist``，并将 ``native.xvisio_bridge`` 设为编译后的程序路径。

.. dropdown:: 笔尖标定与书写

   固定笔尖并以多个姿态采样。标定 JSON 中的 ``grasp_tcp_flange_xyz_m`` 必须与配置的指垫中心一致，``result.offset_tcp_m`` 保存实测笔尖偏移。另需测量板面在基座坐标系中的高度，以上长度均以米为单位。

   在硬件服务命令或 ``rpent --franka-native`` 中同时传入 ``--franka-pen-calibration`` 和 ``--franka-board-z-m``。参考图通过 ``rpent`` 的 ``--franka-reference-image`` 指定。运动目标和工作空间边界以笔尖为准，腕部相机投影使用控制器报告的末端位姿。
