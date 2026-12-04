LeKiwi
======

LeKiwi 是一个三轮全向移动底盘：三个 Feetech STS3215 轮电机挂在同一条串行总线上，外加一个前置 USB 摄像头。RPent 通过 RLinf 的公开机器人与底盘接口控制它：规划器指定底盘速度与持续时间，或相对旋转角度；环境服务端在每次动作结束后停车，并记录状态与前置摄像头画面。

部署涉及两台计算机：机器人板载计算机（通常是树莓派）连接舵机总线与摄像头，负责运行环境服务端；控制端（通常是同一局域网内的笔记本）运行 RPent 与规划器。

开始前，请先按 `RLinf LeKiwi 指南 <https://rlinf.readthedocs.io/zh-cn/latest/rst_source/examples/embodied/lekiwi.html>`_ 检查电机编号、车轮与摄像头。确认硬件正常后，再按本文安装 RPent、生成机器人配置、启动环境服务端并运行任务。

准备工作
--------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 组件
     - 要求
   * - 底盘
     - LeKiwi 移动底盘，包含三个 Feetech STS3215 轮电机、舵机控制板和套件电源。
   * - 摄像头
     - 安装在底盘前方的 UVC 摄像头，连接到机器人板载计算机。
   * - 机器人板载计算机
     - 安装有 Python 3.10–3.12 与 ``uv`` 的 Linux 计算机，具备舵机控制板 USB 接口与运行环境服务端的内存，无需 GPU。
   * - 控制端
     - 安装有 Python 3.10–3.12 与 ``uv`` 的 Linux 或 macOS 计算机，能通过网络访问机器人板载计算机，本身无需连接硬件。

安装
----

若尚未安装 ``uv``，请先按 :doc:`../get_started/installation` 在两台计算机上安装。随后在机器人板载计算机与控制端上均克隆 RPent 仓库并安装 ``robot-lekiwi`` 组件：

.. code-block:: bash

   git clone https://github.com/RLinf/RPent.git
   cd RPent
   ./rpent-install.sh install robot-lekiwi --venv .venv-lekiwi --torch-backend cpu
   source .venv-lekiwi/bin/activate
   uv pip check

确认控制端能够通过网络访问机器人板载计算机。

生成 LeKiwi YAML
----------------

在机器人板载计算机上运行检测脚本，自动探测串口与摄像头标识符并生成 LeKiwi YAML：

.. code-block:: bash

   python -m robots.lekiwi.detect --output /path/to/lekiwi.yaml

脚本不会驱动底盘运动：它会按各波特率探测串行总线、打开每个摄像头验证取帧，并打印结果：

.. code-block:: text

   == LeKiwi detection ==
   serial ports scanned: ['/dev/ttyACM0']
     /dev/ttyACM0: motor ids [7, 8, 9]
   wheel bus: /dev/ttyACM0
   camera /dev/v4l/by-id/usb-USB_Camera_USB_Camera_2505280051-video-index0: ok at 640x480
   wrote /path/to/lekiwi.yaml
   review before the first run:
     - robot.wheel_radius / robot.base_radius: measure with a ruler (m)
     - drive.max_linear_velocity / max_angular_velocity: policy; start low
     - drive.frame_size: camera output size; raise from 128x128 if needed
     - drive.step_frequency: control rate; 10 Hz suits the STS3215 bus
     - drive.camera_max_age: frame reuse window; 0.05 tracks a 15 fps camera

只探测其中一侧时可传入 ``--skip-motors`` 或 ``--skip-cameras``。生成的 YAML 结构如下：

.. code-block:: yaml

   robot:
     serial_port: /dev/ttyACM0
     wheel_radius: 0.05
     base_radius: 0.125
     max_raw: 3000

   cameras:
     devices:
       front:
         serial: "<front-camera-serial>"
         type: uvc
         main: true

   drive:
     step_frequency: 10.0
     camera_max_age: 0.05
     max_linear_velocity: 0.3
     max_angular_velocity: 60.0
     frame_size: [128, 128]

请实测并填写 ``wheel_radius``\ （车轮半径）和 ``base_radius``\ （底盘中心到车轮的距离），单位均为米。

安全要求
--------

.. warning::

   清理底盘周围地面，让人员、宠物与松散线缆远离运动路径。本工具不提供避障能力。首次运行请设置较低的速度上限，从冒烟测试任务开始，并由操作员在现场值守。

   每次动作返回前都会发送停车指令，请检查返回结果中的 ``status`` 与 ``stop_confirmed`` 字段。在 Dashboard 中取消任务或关闭控制端会请求停车，但断网可能导致请求无法送达机器人板载计算机。请确保能随时切断电机电源；若底盘未停止，应立即断电。接触底盘或重启任务前，务必确认车轮已完全静止。

任务
----

通过 ``--task-id`` 选择任务：

.. list-table::
   :header-rows: 1
   :widths: 10 25 65

   * - ID
     - 任务
     - 任务行为
   * - 0
     - ``drive_smoke_test``
     - 执行一次保守前进和一次原地旋转，并在每次动作后查看摄像头画面；单次驱动不超过 2 秒、0.1 m/s 和 30 deg/s，单次旋转不超过 30 度。
   * - 1
     - ``room_survey``
     - 在房间内分段移动并汇报摄像头观察到的内容；单次驱动不超过 3 秒、0.2 m/s 和 45 deg/s，单次旋转不超过 90 度。

启动环境服务端
--------------

在机器人板载计算机上，将环境服务端绑定到控制端可访问的网卡：

.. code-block:: bash

   python -m robots.lekiwi.env_server \
     --robot-config /path/to/lekiwi.yaml \
     --transport http --host 0.0.0.0 --port 8120

启动后会打印本机就绪地址：

.. code-block:: text

   RPC server listening on http://127.0.0.1:8120

从控制端接入
------------

先按 :doc:`../guides/configure_planner` 配置规划器凭据，再通过机器人板载计算机的网络地址（将 ``<robot-host>`` 替换为实际 IP 或主机名）连接。机器人配置由环境服务端加载，控制端无需提供 YAML：

.. code-block:: bash

   rpent --robot lekiwi --task-id 0 \
     --env-endpoint http://<robot-host>:8120 \
     --planner api --model PROVIDER:MODEL_ID

如需在浏览器中实时查看画面并在运行中取消动作，可加上 ``--dashboard``\ （详见 :doc:`../guides/dashboard`）：

.. code-block:: bash

   rpent --robot lekiwi --task-id 0 --dashboard \
     --env-endpoint http://<robot-host>:8120 \
     --planner api --model PROVIDER:MODEL_ID

查看结果
--------

默认情况下，RPent 会将每次运行的结果写入 ``logs/<timestamp>_lekiwi_t<task_id>/``\ （可通过 ``--output-dir`` 指定目录），其中包含 ``states.json``、按步保存在 ``front.png/`` 下的摄像头图像、``camera_meta.json/`` 下的相机元数据以及规划器日志。由于底盘本身不上报任务成功信号，规划器调用 ``finish`` 或进程正常退出并不代表物理任务已完成，请结合现场观察或保存的图像与状态快照确认结果。

停止与退出
----------

在控制端按 ``Ctrl-C``\ （或在 Dashboard 中点击停止）即可中止当前任务，RPent 会在断开连接前发送停车指令。任务结束后，在机器人板载计算机按 ``Ctrl-C`` 即可安全关闭环境服务端，释放串口与摄像头。

RLinf 遥操与录制
----------------

RLinf 键盘遥操脚本需要从 RLinf 源码目录运行，请切换到与 ``robot-lekiwi`` 一致的提交（``8b6902c45aaf5f806508dc4ef1d1fd77850671c3``）。在机器人板载计算机与接键盘的计算机上分别克隆 RLinf，并激活各自的 ``.venv-lekiwi`` 环境：

.. code-block:: bash

   git clone https://github.com/RLinf/RLinf.git
   cd RLinf
   git checkout 8b6902c45aaf5f806508dc4ef1d1fd77850671c3
   source /path/to/RPent/.venv-lekiwi/bin/activate

请先停止普通环境服务端，确保电机串口仅由 RLinf 接收端占用。如需同时录像，使用 ``--camera-only`` 启动环境服务端；该模式只打开 YAML 中标记为 ``main: true`` 的摄像头，不会驱动底盘。

在机器人板载计算机的两个终端中分别运行以下命令。

终端 1（在 RLinf 源码目录运行，负责电机串口控制）：

.. code-block:: bash

   python -m toolkits.realworld_check.test_lekiwi_env teleop \
     --listen --port /dev/ttyACM0

终端 2（在 RPent 源码目录运行，仅打开主摄像头）：

.. code-block:: bash

   python -m robots.lekiwi.env_server --camera-only \
     --robot-config /path/to/lekiwi.yaml \
     --transport http --host 0.0.0.0 --port 8120

在接键盘的计算机上，进入 RLinf 源码目录（并保持 ``.venv-lekiwi`` 处于激活状态）运行：

.. code-block:: bash

   python -m toolkits.realworld_check.test_lekiwi_env teleop --remote <robot-host>

按键与速度选项见 `RLinf LeKiwi 指南 <https://rlinf.readthedocs.io/zh-cn/latest/rst_source/examples/embodied/lekiwi.html>`_。

独立录制
--------

环境服务端启动后（普通模式或 ``--camera-only`` 模式均可），在能连接它的任意计算机上运行：

.. code-block:: bash

   python -m robots.lekiwi.record \
     --env-endpoint http://<robot-host>:8120 \
     --recording-dir /path/to/recordings

命令会立即开始录像（包含静止画面），文件保存在运行该命令的计算机上。按 ``Ctrl-C`` 或发送 ``SIGTERM`` 会在写完视频后退出；启停录制不影响机器人控制。

默认录制 600 秒、每秒最多 10 帧，可用 ``--duration``\ （最多 3600 秒）和 ``--fps``\ （最多 60）调整。

工具
----

规划器可调用 ``drive``、``rotate``、``stop`` 与只读的 ``view_env_state(step)``。

- ``drive(velocity=[forward, left, turn], duration_s=...)``：``forward``、``left`` 为机体坐标系线速度，单位 ``m/s``\ （正值分别表示向前、向左）；``turn`` 为角速度，单位 ``deg/s``\ （正值为逆时针/左转）。
- ``rotate(angle_deg=...)``：相对旋转角度，单位为度（正值逆时针/左转，负值顺时针/右转）。

调用示例：

.. code-block:: python

   drive(velocity=[0.1, 0.0, 0.0], duration_s=2.0)  # 向前驱动 2 秒。
   drive(velocity=[0.0, 0.1, 0.0], duration_s=1.0)  # 向左平移 1 秒。
   rotate(angle_deg=90)                            # 向左旋转 90 度。
