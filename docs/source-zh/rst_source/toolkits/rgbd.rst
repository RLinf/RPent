.. _generic-toolkit:

具身 RGB-D 工具包
=================

使用 RPent 提供的只读 RGB-D 感知工具，从已记录的相机观测中查询像素对应的三维表面位置、分割目标物体或测量物体指定部位。

以杯子为例，选中杯壁上的一个像素后，``back_project`` 可返回对应表面点的三维坐标。规划器也可以把这个像素或“白色杯子”这样的描述传给 ``segment``，获取候选掩膜，并在叠加图上核对掩膜是否覆盖目标杯子的可见区域。观测充分时，``geometry`` 可拟合杯口，给出杯口中心和半径，也可根据杯口和杯底的位置估算杯高。结果中的 ``world_frame_id`` 标明杯壁表面点和杯口中心所在的世界坐标系。点的坐标分量、杯口半径和杯高都以米为单位。

选择工具
--------

.. list-table::
   :header-rows: 1
   :widths: 17 40 43

   * - 工具
     - 功能
     - 结果
   * - ``back_project``
     - 读取指定像素或矩形框内可见表面的三维位置。可以只保留世界坐标系中某个高度范围内的点。
     - 选点时按顺序返回每个点的三维坐标，深度无效或被筛掉的点为 ``null``。框选时返回一个实测表面点的坐标，以及框内可见表面的三维范围。
   * - ``segment``
     - 根据文字描述或目标上的一个像素点，生成候选掩膜。
     - 返回候选掩膜时，结果分别列出掩膜和叠加图的文件名，并附上叠加图供核对。掩膜内有足够多的有效深度点时，还会给出这些点 X、Y、Z 坐标的中位数 ``world_xyz``。
   * - ``geometry``
     - 用 ``query`` 描述目标，可以查询其可见表面上一个点的三维坐标，或目标可见部分的范围。要测量特定部位的位置或尺寸，可在 ``required_geometry`` 中指定测量项。
     - 工具在内部选点并核验是否选中了目标物体。必要时，还会查看同一步已记录的其他相机画面。只有通过质量检查的拟合量才返回数值。

在仿真器中使用
--------------

三个工具都接受观测步号 ``step``，``step=-1`` 表示最近一次记录。在图像上选点时，``image_shape`` 填图像的高和宽，像素按 ``[行, 列]`` 传入。

LIBERO
~~~~~~

在 :doc:`LIBERO 运行命令 <../simulators/libero>` 中加入 ``--rgbd-tools``，规划器即可使用通用版 ``back_project`` 和 ``segment``。工具按相机名（``agentview`` 或 ``wrist``）和步号读取 RGB 图像、世界坐标图和标定数据。

下文的 JSON 是规划器传给工具的参数示例，使用 ``agentview`` 相机的 1024×1024 图像。

用 ``back_project`` 读取某个像素的三维表面位置：

.. code-block:: json

   {"camera": "agentview", "step": 0,
    "selection": {"image_shape": [1024, 1024], "points_rc": [[200, 240]]}}

结果中的 ``samples_xyz`` 按输入顺序给出每个点的三维坐标。要读取一个区域，把 ``points_rc`` 换成矩形框 ``box_rc``，格式为 ``[上, 左, 下, 右]``，下边界和右边界不含在框内。按高度筛选时，把 ``height_m`` 放在 ``selection`` 内。下例保留框中高度在 0.75 至 0.85 米之间的表面点。

.. code-block:: json

   {"camera": "agentview", "step": 0,
    "selection": {"image_shape": [1024, 1024], "box_rc": [180, 220, 240, 280],
                  "height_m": [0.75, 0.85]}}

用 ``segment`` 分割目标物体时，``prompt`` 和 ``point`` 二选一。用文字描述目标示例如下：

.. code-block:: json

   {"camera": "agentview", "step": 0, "prompt": "white cup"}

或指定目标上的一个像素点，此时须同时给出 ``image_shape``：

.. code-block:: json

   {"camera": "agentview", "step": 0, "point": [200, 240],
    "image_shape": [1024, 1024]}

``geometry`` 是一项实验功能，需要 Molmo 服务支持原生选点和目标验证（``molmo.verify``）。服务启动步骤见\ `配置 Molmo <../guides/flash.html#molmo>`_。

将 ``MOLMO_ENDPOINT`` 设为服务地址，在 LIBERO 运行命令中加入 ``--geometry --molmo-endpoint "$MOLMO_ENDPOINT"``。``--geometry`` 也会启用通用版 ``back_project`` 和 ``segment``。

例如，规划器可以用一次 ``geometry`` 调用测量同一个杯子的杯口半径和完整高度。

.. code-block:: json

   {"camera": "agentview", "step": 0, "query": "the white cup on the plate",
    "required_geometry": ["rim_radius", "height"]}

两项拟合都通过时返回 ``usable``。如果杯口清晰，但所有已记录视角都看不到杯底，则返回 ``partial``，给出以米为单位的杯口半径，并在 ``missing_geometry`` 中列出 ``height``。如果两项都能估算，但其中一项触发质量警告，则返回 ``warning``，只给出通过检查的那一项的值。两项都缺乏可靠证据时返回 ``insufficient_evidence``，由规划器选择下一步。

RoboTwin
~~~~~~~~

在 :doc:`RoboTwin 运行命令 <../simulators/robotwin>` 中加入 ``--rgbd-tools``，即可启用 ``back_project`` 和 ``segment``。两个工具都可以读取指定步号下 ``head``、``left_wrist`` 或 ``right_wrist`` 相机记录的画面。例如，要在 240×320 的头部相机图像上分割指定像素处的物体：

.. code-block:: json

   {"camera": "head", "step": 0, "point": [120, 160], "image_shape": [240, 320]}

如需在本机启动 SAM3，将它和 RoboTwin 安装在同一个 Python 3.11 环境。按 RoboTwin 文档配置仿真资源、LingBot 权重和规划器后，将 ``SAM3_CHECKPOINT_PATH`` 设为本机 ``sam3.pt`` 的实际路径，再运行：

.. code-block:: bash

   ./rpent-install.sh install robot-robotwin model-sam3 --venv .venv-robotwin-rgbd
   source .venv-robotwin-rgbd/bin/activate
   export SAM3_CHECKPOINT_PATH="$HOME/models/sam3/sam3.pt"
   rpent --robot robotwin --task-name beat_block_hammer --seed 100000 \
     --planner codex --model gpt-5.5 --rgbd-tools \
     --output-dir "$HOME/rpent-runs/robotwin-rgbd"

已有 SAM3 服务时，在常规 RoboTwin 环境中运行上面的 ``rpent`` 命令，追加 ``--sam3-endpoint http://127.0.0.1:8114`` 并换成服务的实际地址。服务启动方法见 :doc:`../guides/advanced_deployment`。

.. _generic-toolkit-registration:

为机器人接入工具
----------------

在真实机器人或新仿真器上启用这些工具时，需要实现观测适配器，按步号读取 RGB-D 帧与世界坐标系下的标定数据（若相机随机械臂移动，使用采集时刻的相机位姿），并在机器人的 ``toolkit`` 中注册工具。

.. dropdown:: 观测适配器接口与工具注册示例

   接入仿真器或真机时，由该平台的观测适配器实现 ``get_observation(camera=..., step=...)``，通过一个 ``components.tools.rgbd.observation.GeometryObservation`` 对象返回指定相机在该步的 RGB 图像和对应的三维数据。适配器可以直接提供与图像对齐的世界坐标图，给出每个像素对应的三维坐标（单位为米），也可以提供与图像对齐的光轴深度图（单位为米），并附上相机内参和相机到世界坐标系的变换。

   用 ``back_project`` 按高度筛选采样点时，适配器还需提供世界坐标系的向上方向 ``up_direction``。用 ``geometry`` 测量 ``query`` 中描述的物体时，观测适配器需要同时提供 ``up_direction`` 和相机位姿 ``camera_to_world``。若有多台标定相机，可实现 ``additional_observations(primary)``，提供同一步、同一世界坐标系的其他视角。

   在平台的 ``toolkit`` 中注册工具前，先准备观测适配器 ``observations``、当前会话的状态对象 ``state``\ （``EnvState`` 实例）和已初始化的分割客户端 ``segmenter``。

   下面的示例在平台初始化 ``toolkit`` 时注册 ``back_project`` 和 ``segment``，供规划器在任务中调用。只使用这两个工具时，将 ``grounder`` 设为 ``None``。提供 ``grounder`` 时，还会注册 ``geometry``。

   .. code-block:: python

      from functools import partial

      from components.tools.rgbd.back_project import back_project
      from components.tools.rgbd.segment import SegmentTool

      sample = back_project.with_handler(partial(back_project, observations=observations))
      toolkit.add_tool(sample)
      masks = SegmentTool(observations=observations, state=state, segmenter=segmenter)
      toolkit.add_tool(masks.segment)

      if grounder is not None:
          from components.tools.rgbd.geometry.geometry_tool import GeometryTool

          geometry = GeometryTool(
              observations=observations, state=state, segmenter=segmenter,
              grounder=grounder, check_cancelled=toolkit.raise_if_cancelled,
          )
          toolkit.add_tool(geometry.geometry)

   ``geometry`` 会缓存当前观测步的测量结果。如果新 episode 会从相同的步号重新计数，且沿用同一个几何工具实例，请在新 episode 开始时调用 ``geometry.reset_cache()`` 清除旧缓存。
