.. _generic-toolkit:

具身 RGB-D 工具包
=================

RPent 提供三个只读工具，供规划器从已记录的 RGB-D 图像中获取三维信息。``back_project`` 查询表面点坐标，``segment`` 分割物体，``geometry`` 测量圆形口沿的圆心。

在 LIBERO 中运行任务
--------------------

LIBERO 已内置这三个工具。其他仿真环境和真实机器人的接入方法见 :ref:`generic-toolkit-registration`。

运行前，按 :doc:`../simulators/libero` 配置仿真环境、模型权重和规划器。LIBERO 默认使用自带的 ``back_project`` 和 ``segment``。以下命令通过 ``--rgbd-tools`` 切换到工具包中的对应工具，两者都支持 ``agentview`` 和 ``wrist`` 相机。

.. code-block:: bash

   rpent --robot libero --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --rgbd-tools \
     --output-dir /tmp/rpent-libero-rgbd

要同时启用三个工具，使用 ``--geometry``。实验工具 ``geometry`` 仅使用主相机 ``agentview`` 测量口沿。SAM3 没找到候选物体或找到多个候选物体时，工具需要 Molmo 在图中指出目标位置。请按 :doc:`../guides/flash` 中的“配置 Molmo”启动服务，再用 ``--molmo-endpoint`` 指定服务地址。

.. code-block:: bash

   rpent --robot libero --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --geometry \
     --molmo-endpoint http://127.0.0.1:20703 \
     --output-dir /tmp/rpent-libero-geometry

LIBERO 默认在本地启动 SAM3。若通过 ``--sam3-endpoint`` 连接已有服务，使用 ``geometry`` 时该服务须能返回候选掩膜。

规划器需要查看叠加图。使用 ``--planner api`` 时，请选择支持图像的模型。若同时传入 ``--geometry`` 和 ``--no-images``，任务将无法启动。

规划器调用工具后，可在 ``--output-dir`` 指定的运行目录下按步号查看结果。例如，第 0 步的口沿测量记录保存在 ``geometry_*.json/00.json``，选中物体后还会生成叠加图 ``geometry_overlay_*.png/00.png``。分割工具生成的掩膜保存在 ``segment_mask_*.npz/00.npz``。目录结构见 :ref:`run-output-files`。

选择工具
--------

已知像素位置时，用 ``back_project`` 查询三维坐标。要定位整个物体的可见表面或口沿圆心，可分别用 ``segment`` 或 ``geometry``。

三个工具都需要相机名 ``camera``。步号 ``step`` 省略或设为 ``-1`` 时，工具读取最新一帧。三维坐标以米为单位，所属的世界坐标系由 ``world_frame_id`` 标明。

.. list-table::
   :header-rows: 1
   :widths: 17 39 44

   * - 工具
     - 输入与用途
     - 结果
   * - ``back_project``
     - 在 ``selection`` 中用 ``image_shape`` 指定图像尺寸 ``[height, width]``，并给出点列 ``points_rc`` 或矩形框 ``box_rc``。点坐标按 ``[row, column]`` 排列。只想保留某个高度范围内的点时，可以设置 ``height_m``，高度按世界坐标系计算。
     - 选点时按顺序返回三维坐标，深度无效或被筛掉的点记为 ``null``。框选时返回一个实测表面点的坐标和框内可见表面的三维范围。
   * - ``segment``
     - 用 ``prompt`` 描述目标，或用 ``point`` 指定目标上的一个像素点。像素点按 ``[row, column]`` 传入，并用 ``image_shape`` 指定图像的 ``[height, width]``。同时传入 ``prompt`` 和 ``point`` 时，工具按描述生成候选掩膜，仅在选点落在掩膜内时才返回掩膜。
     - 结果包含候选掩膜和叠加图的保存路径。当掩膜内有足够多的有效深度点时，``world_xyz`` 的三个分量分别取这些点的 X、Y、Z 坐标的中位数。
   * - ``geometry``
     - 用单帧图像拟合杯、碗或盘子的圆形口沿。传入 ``object_prompt``、``query`` 和 ``required_geometry``。
     - 工具用叠加图高亮选中的物体。拟合通过后，``geometry.ring_center.value`` 给出口沿所在高度的圆心坐标。

测量圆形口沿
~~~~~~~~~~~~

以盘子上的白色杯子为例，规划器在 ``object_prompt`` 中填写整个物体的名称，在 ``query`` 中补充位置，区分外观相似的杯子。``required_geometry`` 目前只接受 ``["ring_center"]``。

.. code-block:: json

   {"camera": "agentview", "step": 0, "query": "the white cup on the plate",
    "object_prompt": "white cup", "required_geometry": ["ring_center"]}

``status`` 为 ``usable`` 或 ``warning`` 时，工具都会返回圆心坐标。``warning`` 表示测量中存在不确定因素，例如目标不唯一。无法拟合口沿时，工具返回 ``insufficient_evidence`` 并说明原因，结果中不含圆心坐标。

SAM3 只找到一个候选物体时，工具会跳过 Molmo 核验，因此即使状态为 ``usable``，圆心也可能属于其他物体。规划器在使用坐标前会核对叠加图中高亮物体的外观和位置是否符合 ``query`` 的完整描述。若不匹配或无法确认，规划器会丢弃坐标并重新定位目标。

.. dropdown:: LIBERO-PRO 固定帧口沿测量精度

   `固定帧清单 <https://github.com/nanji17/RPent-geometry-test/blob/1faf64e069c7a7fc331e3dfb609f476dcf99c230/checklists/libero/libero-fixed-frame-tests-r1.json>`_ 覆盖 LIBERO-PRO 的 12 个任务，来自 Spatial、Goal 和 LIBERO-10 各自的 task 和 swap 套件。每个任务取 seed 1 至 5，共 60 个场景。其中 5 个场景各测两个马克杯，共有 65 条请求，目标为杯子、马克杯和碗。

   使用 SAM3 和 Molmo2-8B 处理第 0 步的 ``agentview`` 图像，65 条请求均返回圆心且无警告。与 MuJoCo 参考圆心相比，三维误差的均值为 0.854 mm，中位数为 0.823 mm，最大值为 1.163 mm。这组数据衡量单帧口沿测量精度。端到端任务成功以 LIBERO 的 ``terminated`` 为准。详见 `结果摘要 <https://github.com/nanji17/RPent-geometry-test/blob/1faf64e069c7a7fc331e3dfb609f476dcf99c230/README.md#L21-L27>`_。

.. _generic-toolkit-registration:

为机器人接入工具
----------------

在机器人的工具包中注册工具，并提供观测适配器，按相机名和步号读取 RGB 图像及与图像对齐的三维数据。

.. dropdown:: 观测适配器接口与工具注册示例

   调用 ``get_observation(camera=..., step=...)`` 时，观测适配器返回 RGB 图像和以下两种三维数据中的一种。

   - 世界坐标图 ``world_xyz`` 直接给出每个像素对应的三维坐标，单位为米。此时可以省略相机位姿。
   - 深度图 ``depth_m`` 记录沿相机光轴的深度，单位为米。将深度换算为世界坐标需要相机内参 ``intrinsics`` 和相机到世界坐标系的变换 ``camera_to_world``。相机移动时，使用拍摄这一帧时的相机位姿。

   用 ``geometry`` 测量口沿或用 ``back_project`` 按高度筛选采样点时，还需提供世界坐标系的向上方向 ``up_direction``。

   在平台的 ``toolkit`` 中注册工具前，先准备观测适配器 ``observations``、当前会话的状态对象 ``state``\ （``EnvState`` 实例）和已初始化的分割客户端 ``segmenter``。

   只注册 ``back_project`` 和 ``segment`` 时，设置 ``grounder = None``。若还要启用 ``geometry``，请提供能在原图上选点的 ``grounder``。

   设置 ``primary_camera=None`` 时，工具可使用适配器支持的任意相机。指定相机名后，工具只使用这台相机测量。

   .. code-block:: python

      from functools import partial

      from components.tools.rgbd.back_project import back_project
      from components.tools.rgbd.segment import SegmentTool

      # observations.get_observation() 返回 GeometryObservation 对象。
      sample = back_project.with_handler(partial(back_project, observations=observations))
      toolkit.add_tool(sample)
      masks = SegmentTool(observations=observations, state=state, segmenter=segmenter)
      toolkit.add_tool(masks.segment)

      if grounder is not None:
          from components.tools.rgbd.geometry.geometry_tool import GeometryTool

          # 自定义分割器需实现 segment() 和 segment_candidates()。
          # 若使用外接 SAM3 服务，其 sam3.capabilities 须包含 sam3.segment_candidates。
          geometry = GeometryTool(
              observations=observations, state=state, segmenter=segmenter,
              grounder=grounder, check_cancelled=toolkit.raise_if_cancelled,
              primary_camera=None,
          )
          toolkit.add_tool(geometry.geometry)

   如果每轮任务的步号都从头计数，且多轮任务共用同一个工具实例，请在每轮开始时清空测量缓存。

   .. code-block:: python

      geometry.reset_cache()
