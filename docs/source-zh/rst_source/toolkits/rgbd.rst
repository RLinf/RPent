.. _generic-toolkit:

具身 RGB-D 工具包
=================

RPent 提供的只读 RGB-D 感知工具，可以从已记录的相机观测中查询像素对应的三维表面位置、分割目标物体或获取物体指定部位的几何信息。

以杯子为例，选中杯壁上的一个像素后，``back_project`` 可返回对应表面点的三维坐标。规划器也可以把这个像素或“白色杯子”这样的描述传给 ``segment``，获取候选掩膜。需要杯口中心时，可用 ``geometry`` 拟合杯口内沿，证据充分时返回中心坐标。杯壁表面点和杯口中心都以米为单位，所在的世界坐标系由 ``world_frame_id`` 标明。

选择工具
--------

三个工具都接受相机名 ``camera`` 和观测步号 ``step``。传入 ``step=-1`` 表示最近一次记录。在预览图上选点时，用预览图的高和宽填写 ``image_shape``，像素按 [行, 列] 传入。

.. list-table::
   :header-rows: 1
   :widths: 17 39 44

   * - 工具
     - 功能
     - 结果
   * - ``back_project``
     - 在 ``selection`` 中传入 ``image_shape``，并给出点列 ``points_rc`` 或矩形框 ``box_rc``。只想保留某个高度范围内的点时，可以设置 ``height_m``，高度按世界坐标系计算。
     - 选点时按顺序返回三维坐标，深度无效或被筛掉的点记为 ``null``。框选时返回一个实测表面点的坐标和框内可见表面的三维范围。
   * - ``segment``
     - 用 ``prompt`` 描述目标，或用 ``point`` 指定目标上的一个像素点。两者都提供时，工具先按文字描述生成候选掩膜，确认所选点落在掩膜内后才返回该掩膜。
     - 结果包含候选掩膜和叠加图的保存路径。当掩膜内有足够多的有效深度点时，``world_xyz`` 的三个分量分别取这些点的 X、Y、Z 坐标的中位数。
   * - ``geometry``
     - 目前是一个实验性工具。先定位整个物体，再拟合它的指定部位，返回杯口中心、盘面中心等几何量。
     - 返回通过质量检查的几何量，未通过的列在 ``missing_geometry`` 中。

geometry 支持的测量
~~~~~~~~~~~~~~~~~~~

``geometry`` 用 ``required_geometry`` 指定要测的几何量，用 ``feature`` 指定看物体的哪个部位。目前已实现的几何量如下：

.. list-table::
   :header-rows: 1
   :widths: 32 28 40

   * - 可测量的几何量
     - ``required_geometry``
     - ``feature``
   * - 圆形口沿的圆心
     - ``ring_center``
     - ``upper_inner_ring``、``upper_outer_ring``
   * - 圆面的圆心
     - ``disk_center``
     - ``upper_face``
   * - 矩形面的中心
     - ``rectangle_center``
     - ``upper_face``
   * - 直立圆形物体的底部中心
     - ``base_center``
     - ``supported_round_base``

geometry 测试效果
~~~~~~~~~~~~~~~~~

目前在 LIBERO 上做了第一轮固定帧测试，覆盖 16 个任务。每个任务取 seed 1 至 5，共 80 个场景。每个场景用 ``agentview`` 第 0 步的 RGB-D 帧测量两个目标，共 160 条请求。

.. list-table::
   :header-rows: 1

   * - 请求数
     - 返回数
     - 误差均值
     - 误差中位数
     - 最大误差
   * - 160
     - 160
     - 1.359 mm
     - 1.184 mm
     - 2.947 mm

160 条请求均返回结果，状态均为 ``usable``，与参考位置的三维距离都小于 3 mm。完整的请求清单和结果见 `RPent-geometry-test <https://github.com/nanji17/RPent-geometry-test>`_。

在仿真器中使用
--------------

LIBERO
~~~~~~

LIBERO 的适配器按相机名和步号读取 RGB 图像、世界坐标图和标定数据。通用工具 ``back_project`` 和 ``segment`` 支持 ``agentview`` 和 ``wrist`` 两个视角，实验工具 ``geometry`` 只支持主视角 ``agentview``。

LIBERO 默认仍使用自身的 ``back_project`` 和 ``segment``。加入 ``--rgbd-tools`` 后，改用通用版 ``back_project`` 和 ``segment`` 及其参数格式。加入 ``--geometry`` 后，会启用 ``geometry``，同时启用通用版 ``back_project`` 和 ``segment``。

启用 ``--geometry`` 时，必须用 ``--molmo-endpoint`` 指定 Molmo 服务地址。Molmo 的启动方法见\ `配置 Molmo <../guides/flash.html#molmo>`_。LIBERO 默认在本地启动 SAM3，也可用 ``--sam3-endpoint`` 连接已有服务。

规划器使用 ``geometry`` 请求杯口内沿圆心的示例如下：

.. code-block:: json

   {"camera": "agentview", "step": 0, "query": "the white cup on the plate",
    "object_prompt": "white cup", "required_geometry": ["ring_center"],
    "feature": "upper_inner_ring"}

请求的几何量全部通过检查时返回 ``usable``；全部通过但有选物或拟合警告时返回 ``warning``。部分通过时返回 ``partial``，全部未通过时返回 ``insufficient_evidence``。

为机器人接入工具
----------------

在真实机器人或新仿真器上启用这些工具时，需要实现观测适配器，按步号读取 RGB-D 帧与世界坐标系下的标定数据（若相机随机械臂移动，使用采集时刻的相机位姿），并在机器人的 ``toolkit`` 中注册工具。

.. dropdown:: 观测适配器接口与工具注册示例

   接入仿真器或真机时，由该平台的观测适配器实现 ``get_observation(camera=..., step=...)``，通过一个 ``components.tools.rgbd.observation.GeometryObservation`` 对象返回指定相机在该步的 RGB 图像和对应的三维数据。适配器可以直接提供与图像对齐的世界坐标图，给出每个像素对应的三维坐标（单位为米），也可以提供与图像对齐的光轴深度图（单位为米），并附上相机内参和相机到世界坐标系的变换。

   用 ``back_project`` 按高度筛选采样点时，适配器还需提供世界坐标系的向上方向 ``up_direction``。用 ``geometry`` 测量目标物体时，适配器需要同时提供 ``up_direction`` 和相机位姿 ``camera_to_world``。要限定几何测量使用的主视角，可通过 ``primary_camera`` 指定相机名称。

   在平台的 ``toolkit`` 中注册工具前，先准备观测适配器 ``observations``、当前会话的状态对象 ``state``\ （``EnvState`` 实例）和已初始化的分割客户端 ``segmenter``。

   下面的示例在平台初始化 ``toolkit`` 时注册 ``back_project`` 和 ``segment``，供规划器在任务中调用。如果还要启用 ``geometry``，请提供能在原图上选点的 ``grounder``。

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
