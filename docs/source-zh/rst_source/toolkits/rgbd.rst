.. _generic-toolkit:

具身 RGB-D 工具包
=================

规划器可以用这三个只读工具从已记录的 RGB-D 帧中查询表面点、分割物体和测量口沿圆心。三维坐标以米为单位，所属的世界坐标系由 ``world_frame_id`` 标明。

选择工具
--------

三个工具都需要相机名 ``camera``，可通过 ``step`` 选择观测步。省略 ``step`` 或传入 ``-1`` 时使用最新一帧。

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
     - 用 ``prompt`` 描述目标，或用 ``point`` 指定目标上的一个像素点。像素点按 ``[row, column]`` 传入，并用 ``image_shape`` 指定图像的 ``[height, width]``。两者都提供时，工具先按文字描述生成候选掩膜，确认所选点落在掩膜内后才返回该掩膜。
     - 结果包含候选掩膜和叠加图的保存路径。当掩膜内有足够多的有效深度点时，``world_xyz`` 的三个分量分别取这些点的 X、Y、Z 坐标的中位数。
   * - ``geometry``
     - 用单帧图像拟合杯、碗或盘子的圆形口沿。传入 ``object_prompt``、``query`` 和 ``required_geometry``。
     - 拟合通过后，从 ``geometry.ring_center.value`` 读取圆心。选中物体后，工具返回高亮该物体的叠加图。

测量圆形口沿
~~~~~~~~~~~~

调用 ``geometry`` 时，在 ``object_prompt`` 中写整个物体的名称，在 ``query`` 中用外观或位置区分目标。``required_geometry`` 只接受 ``["ring_center"]``。

.. code-block:: json

   {"camera": "agentview", "step": 0, "query": "the white cup on the plate",
    "object_prompt": "white cup", "required_geometry": ["ring_center"]}

拟合通过就会返回圆心坐标。无警告时状态为 ``usable``，有警告时（例如目标物体不明确）状态为 ``warning``。使用坐标前，先核对叠加图中高亮的物体是否符合完整的 ``query``。匹配错误或不明确时，丢弃坐标并重新定位。

证据不足时，工具返回 ``insufficient_evidence`` 并说明原因，结果中不含圆心坐标。

在仿真器中使用
--------------

LIBERO
~~~~~~

运行前，按 :doc:`../simulators/libero` 完成仿真环境、模型权重和规划器配置。

LIBERO 默认使用自带的 ``back_project`` 和 ``segment``。加上 ``--rgbd-tools`` 后，切换到 RGB-D 工具包中的对应工具。

.. code-block:: bash

   rpent --robot libero --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --rgbd-tools \
     --output-dir /tmp/rpent-libero-rgbd

用 ``--geometry`` 可以同时启用实验工具 ``geometry`` 和另外两个工具。按 :doc:`../guides/flash` 中的“配置 Molmo”启动服务，再用 ``--molmo-endpoint`` 指定服务地址。

.. code-block:: bash

   rpent --robot libero --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --geometry \
     --molmo-endpoint http://127.0.0.1:20703 \
     --output-dir /tmp/rpent-libero-geometry

使用 ``--planner api`` 时，请选择支持图像的模型。启用 ``--geometry`` 后，启动时会拒绝 ``--no-images``，因为规划器需要查看叠加图。

工具包中的 ``back_project`` 和 ``segment`` 支持 ``agentview`` 和 ``wrist`` 两个视角，``geometry`` 只支持主相机 ``agentview``。

LIBERO 默认在本地启动 SAM3。通过 ``--sam3-endpoint`` 可以连接已有服务。使用 ``geometry`` 时，外接服务须能返回候选掩膜。

掩膜、叠加图和测量记录保存在 ``--output-dir`` 指定的运行目录下。目录结构见 :ref:`run-output-files`。

.. dropdown:: LIBERO-PRO 固定帧口沿测量精度

   `固定帧清单 <https://github.com/nanji17/RPent-geometry-test/blob/1faf64e069c7a7fc331e3dfb609f476dcf99c230/checklists/libero/libero-fixed-frame-tests-r1.json>`_ 覆盖 LIBERO-PRO 的 12 个任务，来自 Spatial、Goal 和 LIBERO-10 各自的 task 和 swap 套件。每个任务取 seed 1 至 5，共 60 个场景。其中 5 个场景各测两个马克杯，共有 65 条请求，目标为杯子、马克杯和碗。

   使用 SAM3 和 Molmo2-8B 处理第 0 步的 ``agentview`` 图像，65 条请求均返回圆心且无警告。与 MuJoCo 参考圆心相比，三维误差的均值为 0.854 mm，中位数为 0.823 mm，最大值为 1.163 mm。这组数据衡量单帧口沿测量精度。端到端任务成功以 LIBERO 的 ``terminated`` 为准。详见 `结果摘要 <https://github.com/nanji17/RPent-geometry-test/blob/1faf64e069c7a7fc331e3dfb609f476dcf99c230/README.md#L21-L27>`_。

.. _generic-toolkit-registration:

为机器人接入工具
----------------

在真实机器人或新仿真器上启用这些工具时，需要实现观测适配器，按步号读取 RGB-D 帧与世界坐标系下的标定数据（若相机随机械臂移动，使用采集时刻的相机位姿），并在机器人的 ``toolkit`` 中注册工具。

.. dropdown:: 观测适配器接口与工具注册示例

   接入仿真器或真机时，由该平台的观测适配器实现 ``get_observation(camera=..., step=...)``，通过一个 ``components.tools.rgbd.observation.GeometryObservation`` 对象返回指定相机在该步的 RGB 图像和对应的三维数据。适配器可以直接提供与图像对齐的世界坐标图，给出每个像素对应的三维坐标（单位为米），也可以提供与图像对齐的光轴深度图（单位为米），并附上相机内参和相机到世界坐标系的变换。

   用 ``back_project`` 按高度筛选采样点时，适配器还需提供世界坐标系的向上方向 ``up_direction``。用 ``geometry`` 测量目标物体时，适配器需要同时提供 ``up_direction`` 和相机位姿 ``camera_to_world``。

   在平台的 ``toolkit`` 中注册工具前，先准备观测适配器 ``observations``、当前会话的状态对象 ``state``\ （``EnvState`` 实例）和已初始化的分割客户端 ``segmenter``。

   下面的示例在平台初始化 ``toolkit`` 时注册 ``back_project`` 和 ``segment``，供规划器在任务中调用。只注册这两个工具时，先设置 ``grounder = None``。如果还要启用 ``geometry``，请提供能在原图上选点的 ``grounder``。若要将几何测量限定在平台的主相机上，请将下方的 ``primary_camera`` 改为相机名称。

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

          # 自定义分割器需实现 segment() 和 segment_candidates()，
          # 外接 SAM3 服务的 sam3.capabilities 须列出后者对应的 sam3.segment_candidates。
          geometry = GeometryTool(
              observations=observations, state=state, segmenter=segmenter,
              grounder=grounder, check_cancelled=toolkit.raise_if_cancelled,
              primary_camera=None,
          )
          toolkit.add_tool(geometry.geometry)

   ``geometry`` 会缓存当前观测步的测量结果。如果新 episode 会从相同的步号重新计数，且沿用同一个几何工具实例，请在新 episode 开始时调用 ``geometry.reset_cache()`` 清除旧缓存。
