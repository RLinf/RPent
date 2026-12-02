.. _generic-toolkit:

具身 RGB-D 工具包
=================

在记录好的 RGB-D 图像上，用 ``back_project`` 可以测量杯壁上一个点的三维坐标，用 ``segment`` 可以分割整只杯子，用 ``geometry`` 可以找到杯口圆心。坐标单位为米，所属的世界坐标系由 ``world_frame_id`` 标明。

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
     - 用单帧图像拟合杯、碗或盘子的圆形口沿。
     - 拟合通过后，从 ``geometry.ring_center.value`` 读取圆心。

测量口沿圆心
~~~~~~~~~~~~

将 ``required_geometry`` 设为 ``["ring_center"]``。圆心位于口沿所在的平面。口沿部分出画或缺少深度时，工具可以用测到的圆弧拟合。默认要求落在拟合圆周上的有效深度点覆盖至少 225°，杯内或盘内可以没有深度。若需要凹盘的承托面高度，可用 ``back_project`` 在盘面上取点。

口沿圆心测量结果
~~~~~~~~~~~~~~~~

固定帧清单 ``plan-65-v002.json`` 测量杯口和碗口，覆盖 12 个 LIBERO 任务、60 个场景，种子为 1 至 5。使用 SAM3 和 Molmo2-8B 处理第 0 步的 ``agentview`` 图像，65 条请求均返回圆心，均无警告。圆心与 MuJoCo 参考坐标的三维距离平均为 0.854 mm，中位数为 0.823 mm，最大值为 1.163 mm。完整清单和测试结果见 `RPent-geometry-test <https://github.com/nanji17/RPent-geometry-test>`_。

在仿真器中使用
--------------

LIBERO
~~~~~~

通用工具 ``back_project`` 和 ``segment`` 支持 ``agentview`` 和 ``wrist`` 两个视角，实验工具 ``geometry`` 只支持主视角 ``agentview``。

LIBERO 默认仍使用自身的 ``back_project`` 和 ``segment``。加入 ``--rgbd-tools`` 后，改用通用版 ``back_project`` 和 ``segment`` 及其参数格式。加入 ``--geometry`` 后，会启用 ``geometry``，同时启用通用版 ``back_project`` 和 ``segment``。

启用 ``--geometry`` 前，先用本版 RPent 启动支持原生选点的 Molmo 服务。启动步骤见 :doc:`../guides/flash` 中的配置 Molmo 一节。

LIBERO 默认在本地启动 SAM3，也可以用 ``--sam3-endpoint`` 连接已有服务。配合 ``--geometry`` 使用的外接 SAM3 服务须在 ``sam3.capabilities`` 返回的清单中声明候选掩膜接口，例如 ``["sam3.segment", "sam3.segment_candidates"]``。

将 ``MOLMO_ENDPOINT`` 设为 Molmo 服务地址，再启动 LIBERO。

.. code-block:: bash

   export MOLMO_ENDPOINT=http://127.0.0.1:20703
   rpent --robot libero \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --model claude-opus-4-8 \
     --geometry --molmo-endpoint "$MOLMO_ENDPOINT" \
     --output-dir "$HOME/rpent-runs/libero-geometry"

在 ``object_prompt`` 中写整个物体的名称，在 ``query`` 中用颜色、位置等线索区分目标。

.. code-block:: json

   {"camera": "agentview", "step": 0, "query": "the white cup on the plate",
    "object_prompt": "white cup", "required_geometry": ["ring_center"]}

使用圆心前，先核对返回的叠加图中高亮的物体。拟合通过后，选物有歧义时返回 ``warning``\ ，否则返回 ``usable``。拟合未通过质量检查时，工具返回 ``insufficient_evidence`` 并说明原因，结果中没有圆心坐标。

.. _generic-toolkit-registration:

为机器人接入工具
----------------

在真实机器人或新仿真器上启用这些工具时，需要实现观测适配器，按步号读取 RGB-D 帧与世界坐标系下的标定数据（若相机随机械臂移动，使用采集时刻的相机位姿），并在机器人的 ``toolkit`` 中注册工具。

.. dropdown:: 观测适配器接口与工具注册示例

   接入仿真器或真机时，由该平台的观测适配器实现 ``get_observation(camera=..., step=...)``，通过一个 ``components.tools.rgbd.observation.GeometryObservation`` 对象返回指定相机在该步的 RGB 图像和对应的三维数据。适配器可以直接提供与图像对齐的世界坐标图，给出每个像素对应的三维坐标（单位为米），也可以提供与图像对齐的光轴深度图（单位为米），并附上相机内参和相机到世界坐标系的变换。

   用 ``back_project`` 按高度筛选采样点时，适配器还需提供世界坐标系的向上方向 ``up_direction``。用 ``geometry`` 测量目标物体时，适配器需要同时提供 ``up_direction`` 和相机位姿 ``camera_to_world``。要限定几何测量使用的主视角，可通过 ``primary_camera`` 指定相机名称。

   在平台的 ``toolkit`` 中注册工具前，先准备观测适配器 ``observations``、当前会话的状态对象 ``state``\ （``EnvState`` 实例）和已初始化的分割客户端 ``segmenter``。

   下面的示例在平台初始化 ``toolkit`` 时注册 ``back_project`` 和 ``segment``，供规划器在任务中调用。只注册这两个工具时，先设置 ``grounder = None``。如果还要启用 ``geometry``，请提供能在原图上选点的 ``grounder``。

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
          # 后者对应 SAM3 的 sam3.segment_candidates 接口。
          geometry = GeometryTool(
              observations=observations, state=state, segmenter=segmenter,
              grounder=grounder, check_cancelled=toolkit.raise_if_cancelled,
          )
          toolkit.add_tool(geometry.geometry)

   ``geometry`` 会缓存当前观测步的测量结果。如果新 episode 会从相同的步号重新计数，且沿用同一个几何工具实例，请在新 episode 开始时调用 ``geometry.reset_cache()`` 清除旧缓存。
