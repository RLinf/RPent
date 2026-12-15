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
     - 读取最多 16 个像素的三维坐标，或统计框内可见表面的位置。
     - 选点时，``samples_xyz`` 按输入顺序列出坐标，深度无效的位置保留 ``null``。框选时返回有效像素数，样本充足时还会给出两种位置估计。
   * - ``segment``
     - 根据文字描述或目标上的一个像素点，生成候选掩膜。
     - 返回候选掩膜时，结果分别列出掩膜和叠加图的文件名，并附上叠加图供核对。掩膜内至少有 10 个像素的深度有效时，还会给出这些点 X、Y、Z 坐标的中位数 ``world_xyz``。
   * - ``geometry``
     - 根据 ``query`` 定位物体并核对选点。在 LIBERO 中，还可以用 ``required_geometry`` 指定要测量的部位和尺寸。
     - 返回表面点坐标、可见范围或通过质量检查的测量值。必要时，工具还会查看同一步其他相机的画面。

在仿真器中使用
--------------

用 ``camera`` 指定相机，用 ``step`` 指定观测步号，``step=-1`` 表示最近一次记录。像素坐标按行、列的顺序填写。从 ``view_env_state`` 返回的 ``view_specs`` 读取图像的高和宽，按此顺序填入 ``back_project`` 的 ``selection.image_shape`` 或 ``segment`` 选点时的 ``image_shape``。两个工具都不会自动缩放坐标。

LIBERO
~~~~~~

在 :doc:`LIBERO 运行命令 <../simulators/libero>` 中加入 ``--rgbd-tools``，将 LIBERO 的 ``back_project`` 和 ``segment`` 替换为共用的 RGB-D 工具。工具按相机名（``agentview`` 或 ``wrist``）和步号读取 RGB 图像、世界坐标图和标定数据。

下文的 JSON 是规划器传给工具的参数示例，使用 ``agentview`` 相机的 1024×1024 图像。

用 ``back_project`` 读取某个像素的三维表面位置：

.. code-block:: json

   {"camera": "agentview", "step": 0,
    "selection": {"image_shape": [1024, 1024], "points_rc": [[200, 240]]}}

``selection.image_shape`` 必须与已记录图像的高、宽完全一致。``points_rc`` 和 ``box_rc`` 二选一。框选时依次填写上、左、下、右四条边界，下边界和右边界不计入框内。``n_valid`` 统计框内所有深度有效的像素。背景也会计入，选框应尽量贴合目标。有效像素少于 8 个时，工具会提示重新观测。否则，``median_xyz`` 给出三个轴各自的中位数。``center_xyz`` 的 X、Y 分别取各自范围的中点，Z 取中位数。两种估计都可能落在目标外，执行动作前应核对画面。

.. code-block:: json

   {"camera": "agentview", "step": 0,
    "selection": {"image_shape": [1024, 1024], "box_rc": [180, 220, 240, 280]}}

用 ``segment`` 分割目标物体时，``prompt`` 和 ``point`` 二选一。用文字描述目标示例如下：

.. code-block:: json

   {"camera": "agentview", "step": 0, "prompt": "white cup"}

用像素选点时，``image_shape`` 和 ``point`` 放在同一层。如果相机记录了多种分辨率，工具会选取尺寸完全匹配的 RGB-D 图像。找不到对应的记录时，工具直接报错，不调用 SAM3。

.. code-block:: json

   {"camera": "agentview", "step": 0, "point": [200, 240],
    "image_shape": [1024, 1024]}

在 LIBERO 中，实验性的 ``geometry`` 工具需要支持原生选点和目标验证（``molmo.verify``）的 Molmo 服务。配置方法见 :doc:`../guides/flash`。

将 ``MOLMO_ENDPOINT`` 设为服务地址，在 LIBERO 运行命令中加入 ``--geometry --molmo-endpoint "$MOLMO_ENDPOINT"``。``--geometry`` 也会启用共用的 ``back_project`` 和 ``segment``。

例如，规划器可以用一次 ``geometry`` 调用测量同一个杯子的杯口半径和完整高度。

.. code-block:: json

   {"camera": "agentview", "step": 0, "query": "the white cup on the plate",
    "required_geometry": ["rim_radius", "height"]}

两项拟合都通过时返回 ``usable``。如果杯口清晰，但所有已记录视角都看不到杯底，则返回 ``partial``，给出以米为单位的杯口半径，并在 ``missing_geometry`` 中列出 ``height``。如果两项都能估算，但其中一项未通过质量检查，则返回 ``warning``，只给出通过检查的那一项的值。两项都缺乏可靠证据时返回 ``insufficient_evidence``，由规划器选择下一步。

RoboTwin
~~~~~~~~

在 :doc:`RoboTwin 运行命令 <../simulators/robotwin>` 中加入 ``--rgbd-tools``，用 ``back_project`` 替换 ``sample_world_xyz`` 和 ``query_world_map``。无需 SAM3 即可查询 ``head``、``left_wrist`` 和 ``right_wrist`` 画面中的三维坐标。``sample_world_xyz`` 一次最多查 256 个像素，默认取每点周围 3×3 区域的中位数。``back_project`` 一次最多查 16 个像素，直接读取各像素对应的三维坐标，框选时只返回统计结果。配置 SAM3 后还可使用 ``segment``。下例在 240×320 的头部相机画面中选点分割物体。

.. code-block:: json

   {"camera": "head", "step": 0, "point": [120, 160], "image_shape": [240, 320]}

如需在本机分割，用 ``./rpent-install.sh install robot-robotwin model-sam3 --venv .venv-robotwin`` 把两个组件装到同一个 Python 3.11 环境。运行 ``source .venv-robotwin/bin/activate`` 激活环境，按 RoboTwin 指南配置仿真资源、LingBot 权重和规划器。从 `facebook/sam3 <https://huggingface.co/facebook/sam3>`_ 下载 ``sam3.pt`` 到 ``$HOME/checkpoints/sam3`` 目录，运行 ``export SAM3_CHECKPOINT_PATH="$HOME/checkpoints/sam3/sam3.pt"``。可用 ``--sam3-cuda-device`` 指定本地 GPU。

已有 :doc:`SAM3 服务 <../guides/advanced_deployment>` 时，用 ``--sam3-endpoint`` 指定服务地址，RPent 会跳过本地启动。``--sam3-cuda-device`` 和 ``--sam3-endpoint`` 都要求开启 ``--rgbd-tools``，且不能同时使用。只需查坐标时，省略这两个参数，并确保环境中没有设置 ``SAM3_CHECKPOINT_PATH``。

.. _generic-toolkit-registration:

为机器人接入工具
----------------

在真实机器人或新仿真器上启用这些工具时，需要实现观测适配器，按步号读取 RGB-D 帧与世界坐标系下的标定数据（若相机随机械臂移动，使用采集时刻的相机位姿），并在机器人的 ``toolkit`` 中注册工具。

.. dropdown:: 观测适配器接口与工具注册示例

   接入仿真器或真机时，由该平台的观测适配器实现 ``get_observation(camera=..., step=...)``，通过一个 ``components.tools.rgbd.observation.GeometryObservation`` 对象返回指定相机在该步的 RGB 图像和对应的三维数据。适配器可以直接提供与图像对齐的世界坐标图，给出每个像素对应的三维坐标（单位为米），也可以提供与图像对齐的光轴深度图（单位为米），并附上相机内参和相机到世界坐标系的变换。

   如果同一相机记录了多种分辨率，请按 ``back_project`` 的 ``selection.image_shape`` 或 ``segment`` 的 ``image_shape`` 读取尺寸完全匹配的画面和三维数据。用 ``geometry`` 测量 ``query`` 中描述的物体时，观测适配器需要同时提供 ``up_direction`` 和相机位姿 ``camera_to_world``。若有多台标定相机，可实现 ``additional_observations(primary)``，提供同一步、同一世界坐标系的其他视角。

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
