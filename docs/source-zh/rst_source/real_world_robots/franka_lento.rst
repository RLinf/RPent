.. _franka-native-lento:

用 Lento 部署单臂 Franka
=============================

在机器人主机启动任务。主机负责相机采集、机械臂和夹爪控制，云端 Worker 运行 Lento 规划器、观察器和定位客户端，就近调用 RUAInfer。主机通过 SSH 启动 Worker，并在任务期间传输观测和动作。

首次配置
---------------

按 :doc:`单臂 Franka <franka>` 安装 ``robot-franka`` 并完成双相机标定。GPU 服务器还需安装 :ref:`Python 沙箱 <pyrua-sandbox>`，确保 ``nono`` 在命令搜索路径中。GPU 服务器按 `RUAInfer 快速开始 <https://rlinf.github.io/RUAInfer/zh/rst_source/get_started/quickstart.html>`_ 启动推理服务。下文使用 H100 示例的端口。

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

在本机使用 CUA Panel 操作 FR3
------------------------------------------------

先完成 :ref:`硬件安全检查 <franka-hardware-safety>`，并停止其他占用机械臂的任务。在机器人主机的终端运行以下命令，直接使用原生控制器，无需启动云端 Worker 或推理服务。

.. code-block:: bash

   python -m robots.franka.native.panel --robot-config ~/franka-native.yaml

在同一台主机上打开终端显示的网址。面板初始处于断开状态。确认工作空间已清空后，在终端输入 ``FR3`` 并按回车键启用控制。

机械臂停稳后，点击画面中深度有效的位置即可查看基座坐标。点击 **Use point** 将 XYZ 填入目标框，点击 **Move to target** 才会执行移动。只输入 XYZ（毫米）会保持当前姿态。若要指定绝对姿态，在后面依次加上滚转角、俯仰角和偏航角（度）。

启动其他任务前，回到终端按回车键断开连接。

准备云端 Worker
------------------------------------------------

在 GPU 服务器的 ``~/RPent`` 检出与机器人主机相同的版本。将现场配置放在 GPU 用户的 ``~/franka-native.yaml``，核对工作空间与本机一致。将 ``perception.calibration`` 中引用的标定文件放到 GPU 上对应路径。硬件设备和 SDK 只在机器人主机使用。

.. code-block:: bash

   cd "$HOME/RPent"
   ./rpent-install.sh install robot-franka --venv .venv-franka-real
   source .venv-franka-real/bin/activate
   rpent check-inference --ruainfer-url http://127.0.0.1:8080 --roles planner observer grounder

确认三个角色均显示 ``[OK]``。将 ``nono`` 放在 GPU 用户的 ``~/.local/bin`` 或 SSH 非交互会话的 PATH 中。需要鉴权时，在 GPU 会话环境配置 ``OPENAI_API_KEY``。

.. _franka-lento-check:

从机器人主机启动
------------------------------------------------

在机器人主机的 ``~/.ssh/config`` 中配置 GPU 主机别名 ``gpu-host``。首次登录时核验主机密钥，确认可以免密执行命令并分配终端。启动器自动建立两个 SSH 会话，一个连接操作终端，一个传输数据。

按 :doc:`玉米搬运示例 <../real_world_demos/single_franka>` 布置场景，完成 :ref:`硬件安全检查 <franka-hardware-safety>` 后，在本机已激活的环境中运行。

.. code-block:: bash

   python -m robots.franka.native.cloud --worker gpu-host --async-observer \
     --franka-task "在桌面找到玉米，全程保持夹爪初始朝向。夹稳后竖直抬离桌面，放进红色盘子。放稳后松开夹爪，向上退开，结束任务。"

云端仓库位置、配置和推理地址分别由 ``--worker-root``、``--worker-config``、``--ruainfer-url`` 指定。仓库路径使用绝对路径或相对远端登录目录的路径。

默认开启观测预取，可通过 ``--no-franka-observation-overlap`` 关闭。

查看结果
------------------------

在规划器主机的 ``logs/<timestamp>_franka_custom/`` 中查看 ``code_policy/calls.jsonl`` 的工具调用、``stateless/report.json`` 的规划结果和 ``stateless/async_observer.jsonl`` 的观察记录。规划器报告 ``success`` 后，仍需现场核对放置结果。

机器人主机将运动日志保存到 ``logs/<timestamp>_franka_native/``，可用 ``--output-dir`` 更换。添加 ``--franka-record-femto`` 可在该目录保存 ``demo_raw.mkv``。关闭录像时相机仍持续取流。

停止与恢复
------------------------

在启动终端按 Ctrl+C 中断任务。启动器在退出时释放硬件并关闭 SSH 会话。

发生意外停止后，按 :ref:`硬件安全要求 <franka-hardware-safety>` 检查现场和控制器。查看硬件输出目录中的 ``native_motion.jsonl``，确认故障已解除再启动新任务。

任务间手动操作
------------------------

.. warning::

   先完成 :ref:`硬件安全检查 <franka-hardware-safety>`。确认机械臂空闲，操作员在工作空间外看护硬件急停。保持运动路径和夹指间净空，松爪前托稳负载。

任务退出后，在机器人主机执行以下操作。默认配置为 ``~/franka-native.yaml``，可通过 ``--robot-config`` 更换。无需启动相机和推理服务。

在初始姿态保存七个关节角。默认写入配置文件旁的 ``franka-native.home.json``，已有文件时拒绝覆盖。

.. code-block:: bash

   python -m robots.franka.native.manual save-home

读取夹爪状态。

.. code-block:: bash

   python -m robots.franka.native.manual status

托稳负载后张开夹爪。

.. code-block:: bash

   python -m robots.franka.native.manual open

确认夹指间净空后闭合夹爪。反馈 ``gOBJ=2`` 表示检测到物体，``gOBJ=3`` 表示已到达请求位置。

.. code-block:: bash

   python -m robots.franka.native.manual close

回位采用关节运动，夹爪开合状态保持不变。核对当前和目标关节角，确认整个路径有足够净空后输入 ``HOME``。程序检查实测位姿，不规划避障路径。使用已有位姿时，给命令追加 ``--home-file ~/home.json``。文件中的 ``q`` 为七个关节角，``joint_unit`` 为 ``rad``。使用旧文件前核对所属机械臂。

.. code-block:: bash

   python -m robots.franka.native.manual home

仓库提供了本实验室的 FR3 参考位姿。核对机械臂安装方式、末端工具和运动路径后，可在仓库根目录显式选用它，保留本地保存的初始位姿。

.. code-block:: bash

   python -m robots.franka.native.manual home --home-file robots/franka/config/fr3_home.json

.. _franka-lento-observer:

异步观察与动作中断
------------------------

启动器默认关闭异步观察。添加 ``--async-observer`` 后，规划期间每 0.5 秒轮询一次，动作执行期间每 0.1 秒轮询一次，从第一个动作样本开始检查。最近三次检查中有两次确认异常时请求中断。

仅在规划期间和动作之间观察时，使用 ``--async-observer --no-observer-mid-act``。可通过 ``--observer-mid-act-poll-interval-s`` 和 ``--observer-mid-act-min-steps`` 调整动作中的轮询间隔和起始步数。

自部署推理服务
------------------------

按 `RUAInfer 服务接口与角色契约 <https://rlinf.github.io/RUAInfer/zh/rst_source/architecture/protocol.html>`_ 部署。

原生后端配置参考
------------------------

``native.global_depth_offset_base_m`` 修正全局投影点，``native.global_grasp_offset_base_m`` 只修正全局预抓取点。两者均为基座系下的三维平移，单位为米，默认值为 ``[0, 0, 0]``。

输出目录中的 ``native_motion.jsonl`` 记录运动诊断。

.. dropdown:: 可选的 XVisio 腕部相机

   使用仅输出 RGB 图像的 XVisio 时，将 ``cameras.devices.wrist_1.type`` 设为 ``xvisio_fisheye``，省略 ``perception.calibration.wrist``，并将 ``native.xvisio_bridge`` 设为编译后的程序路径。

.. dropdown:: 笔尖标定与书写

   固定笔尖并以多个姿态采样。标定 JSON 中的 ``grasp_tcp_flange_xyz_m`` 必须与配置的指垫中心一致，``result.offset_tcp_m`` 保存实测笔尖偏移。另需测量板面在基座坐标系中的高度，以上长度均以米为单位。

   启动时同时传入本机的 ``--franka-pen-calibration`` 和 ``--franka-board-z-m``。``--franka-reference-image`` 指向云端参考图。运动目标和工作空间边界以笔尖为准。
