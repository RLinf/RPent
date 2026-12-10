ARX5 双臂
=========

RPent 通过原生工具模式或 Python 模式操作 ARX5。现场人员分别启动左右臂控制服务。三路相机服务提供头部和双腕的同步 RGB-D 图像，以及曝光时刻的 J6 位姿。Molmo 负责在图像上选点。

台架配置
--------

使用 ``./rpent-install.sh install robot-arx5 --venv .venv-arx5`` 安装 RPent 组件。控制器主机需要 Linux SocketCAN、ARX5 SDK 和 RLinf 环境。移植所用的台架版本为 RLinf 提交 ``dc98374db797d5d56362d049d5a799d7f4f81829``。确认启动控制服务的 Python 能导入这两项依赖。

复制 ``robots/arx5/config/example.yaml``，填写左右臂的 RPC 地址、基座到桌面的标定矩阵、相机序列号和图像尺寸。头部相机填写光学坐标系到桌面坐标系的变换，腕部相机填写光学坐标系到对应 J6 坐标系的变换。需要关节复位时，填写实测的复位关节角，单位为弧度。根据实际夹爪核对 J6 坐标系下的工具偏移。

观测使用台架的同步 ZIP 快照服务，定位使用兼容 ``grounder.ground`` 的 Molmo 服务。快照包含 ``capture.json``、三路 RGB 和对齐深度，以及两个 ``pico-<arm>-pose.json`` 格式的 J6 记录。控制器和相机采集使用同一个边缘主机的单调时钟。若快照服务要求认证，在配置中填写 bearer token 文件路径。台架操作员负责控制和相机服务的启停。

运行任务
--------

为每只臂分别启动服务，填写对应的 CAN 接口、RPC 端口和共用的 CAN 锁目录。``--enable-motion`` 启用动作，``--enable-joint-home`` 启用关节复位。查看控制器参数：

.. code-block:: bash

   python -m robots.arx5.env_server --help

可以复用台架的快照服务，也可以在边缘主机启动 ARX 采集服务。采集服务被动监听 SocketCAN 反馈，电机命令仍由控制服务下发。请填写与控制服务一致的 CAN 接口：

.. code-block:: bash

   python -m robots.arx5.cameras --config station.yaml --left-can can1 --right-can can3

无状态 Python Planner 运行在 Linux 上，需安装 RPent 使用的 ``nono`` 运行时。

控制服务及已标定的快照服务就绪后，从 RPent 仓库运行。以下示例使用已填写的 ``station.yaml`` 和 RPent 的标准 Planner 凭证：

.. code-block:: bash

   rpent --robot arx5 --planner stateless --arx-config station.yaml \
     --task-language 'Identify the objects on the table.'

动作目标用桌面坐标系，位置单位为米，姿态用 ``xyzw`` 单位四元数。默认平移范围为 2 mm 至 50 cm，受工作区、逆解和轨迹预检约束。定位复用当前观测，优先用头部深度。每次动作后，RPent 保存实测回执和新的同步相机画面。Planner 的完成报告与硬件任务验收分别记录。

操作员复位
----------

用以下命令检查双臂回程，预检只读取当前状态：

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both

清空运动范围并确认夹爪可以张开后，使用 ``--execute``，按预检的目标依次张爪并复位。真机运动时由现场人员监护硬件急停。若停止结果无法确认，先检查台架再开始下一单。
