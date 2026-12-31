.. _offline-mapping:

离线建图
========

使用 RTAB-Map 从录制的 RGB-D 或双目数据离线生成地图数据库、二维占据栅格和彩色三维点云，供室内移动机器人定位、导航或场景核验使用。

.. note::

   本流程已在轮式移动机器人采集的 ZED 2i 数据上验证。

前置条件
--------

* **RTAB-Map 独立工具**：按\ `上游独立版安装说明 <https://github.com/introlab/rtabmap/wiki/Installation#standalone-version>`_\ 安装，并确认命令行工具已在 ``PATH`` 中：

  .. code-block:: bash

     command -v rtabmap-dataRecorder rtabmap-reprocess rtabmap-export

* **RPent 建图工具**：在 RPent 源码目录下任选一版安装（见 :doc:`../get_started/installation`）。

  * ``--tool mapping`` 安装基础版，可生成配置模板、处理双目数据。
  * ``--tool mapping_lingbot`` 包含全部基础工具，还可用 :ref:`LingBot-Depth 优化深度图 <mapping-lingbot-depth>`。此版本需要 Linux 和支持 CUDA 的 NVIDIA GPU。

  按所选版本设置安装命令中的 ``--tool`` 参数。

  .. code-block:: bash

     cd /path/to/RPent
     rpent install --tool mapping --venv .venv-mapping
     source .venv-mapping/bin/activate

  切换版本时，用 ``--venv`` 指定新目录以保留原环境。

.. _mapping-custom-depth:

1. 准备 RGB-D 数据
------------------

准备包含对齐彩色图、深度图和相机标定的 ``rgbd/`` 目录：

.. code-block:: text

   rgbd/
     rgb/1.0.png
     rgb/1.2.png
     depth/1.0.png
     depth/1.2.png
     camera.yaml

* ``rgb/``：去畸变彩色 PNG。
* ``depth/``：与 ``rgb/`` 同分辨率且逐像素对齐的单通道 ``uint16`` PNG，单位为毫米；无效像素和超过 ``65.535`` m 的深度填 ``0``。
* ``camera.yaml``：对应 ``rgb/`` 的 OpenCV/RTAB-Map 标定文件。
* **文件名**：RGB 与深度图同名，使用严格递增的正数秒时间戳且小数位数一致，如 ``1.0.png``、``1.2.png``。

如果已有符合上述目录结构的 RGB-D 数据，可直接跳至 :ref:`mapping-config`\ （或先展开下方 :ref:`用 LingBot-Depth 优化深度图 <mapping-lingbot-depth>`）；否则展开方式 A 或方式 B 生成 ``rgbd/``。

.. _mapping-sdk-depth:

.. dropdown:: 方式 A：使用相机 SDK 导出深度

   使用相机厂商 SDK 将录制数据导出为上述 ``rgbd/`` 目录结构，然后跳至 :ref:`mapping-config`\ （或先在下方 :ref:`优化深度图 <mapping-lingbot-depth>`）。ZED 相机可参考 `ZED SDK 深度示例 <https://github.com/stereolabs/zed-sdk/blob/master/tutorials/tutorial%203%20-%20depth%20sensing/python/depth_sensing.py>`_\ 逐帧读取 ``VIEW.LEFT`` 和 ``MEASURE.DEPTH``。

.. _mapping-raft-depth:

.. dropdown:: 方式 B：使用 RAFT-Stereo 从双目估计深度

   若输入为同步的 ``left/``、``right/`` 图像目录（PNG、JPEG、TIFF）或本地左右并排双目视频（MP4、AVI、MKV、MOV，左目在左），可按以下四步生成 ``rgbd/``。

   **额外前置条件**：在配备 NVIDIA GPU 的机器上克隆 `RAFT-Stereo <https://github.com/princeton-vl/RAFT-Stereo#requirements>`_，创建 ``raftstereo`` Conda 环境（Python 3.7.6），并准备权重 ``models/raftstereo-middlebury.pth``\ （在 RAFT-Stereo 目录运行 ``bash download_models.sh``，或直接下载 `raftstereo-middlebury.pth <https://drive.google.com/file/d/1m3KoukUmKDoMv-ySOO6vBzYfWLyj9yqd/view>`_\ 放入 ``models/``）。

   1. **填写双目标定**：在已激活的 ``.venv-mapping`` 环境中导出内置标定模板，并填入相机实际参数：

      .. code-block:: bash

         rpent mapping init-template --kind stereo --output /path/to/stereo.yaml

      * ``image_size``：单侧（单目）图像像素尺寸 ``[width, height]``，如 ``2560 × 720`` 并排视频填 ``[1280, 720]``。
      * ``left`` 与 ``right``：OpenCV 针孔相机内参 ``K`` 和畸变 ``D``。鱼眼相机请先用厂商工具导出已校正的针孔双目图像。
      * ``R`` 与 ``T_m``：水平双目下左目到右目光学坐标系的变换 ``X_right = R * X_left + T_m``，``T_m`` 单位为米。

      .. dropdown:: 已校正双目图像与 ``R_rect``

         若图像已完成双目校正，填写校正后 ``K``、全零 ``D``、单位矩阵 ``R`` 和 ``T_m: [-baseline_m, 0, 0]``。仅在下方 ``--camera-pose`` 按未校正的物理相机而非校正后左目视图测量时，补充含 9 个元素的行优先矩阵 ``R_rect``\ （满足 ``X_rect = R_rect * X_raw``）。

   2. **校正双目图像对**：将双目序列校正到 ``--input`` 之外的新 ``--output`` 目录。输入为图像目录时，将包含 ``left/`` 与 ``right/`` 的父目录传给 ``--input``，并指定 ``--fps``\ （若文件名已是秒时间戳，改为 ``--timestamps-from-names``）。将 ``--camera-pose 0 0 0.5 0 0 0`` 替换为机器人坐标系（``x`` 向前、``y`` 向左、``z`` 向上）下的左目相机安装位姿 ``x y z roll pitch yaw``，单位为\ **米和度**：

      .. code-block:: bash

         rpent mapping prepare-stereo \
           --input /path/to/sequence \
           --calibration /path/to/stereo.yaml \
           --camera-pose 0 0 0.5 0 0 0 \
           --fps 5 \
           --output /path/to/prepared

      使用 ``--fps`` 时，如果所有文件名去掉扩展名后都只含数字，命令会按帧号从小到大排序，例如 ``9.png`` 排在 ``10.png`` 前面。否则，所有文件名按字典序排列。

      命令在 ``prepared/`` 下生成 ``camera.yaml`` 和 ``stereo.json``\ （其中已保存经校正补偿后的 ``local_transform``），并在 ``prepared/pairs/<timestamp>/`` 下生成 ``im0.png`` 和 ``im1.png``。

      .. dropdown:: 左右并排视频输入与抽帧（``--step``）

         从恒定帧率并排视频读取时，传入 ``--step 3`` 可每 3 帧取 1 对：

         .. code-block:: bash

            rpent mapping prepare-stereo \
              --input /path/to/stereo.mp4 \
              --calibration /path/to/stereo.yaml \
              --camera-pose 0 0 0.5 0 0 0 \
              --step 3 \
              --output /path/to/prepared

         可变帧率视频请先导出为带时间戳的图像对。

   3. **运行 RAFT-Stereo**：若当前终端仍激活着 ``.venv-mapping``，先退出该环境，再进入 ``raftstereo`` Conda 环境运行推理：

      .. code-block:: bash

         type deactivate >/dev/null 2>&1 && deactivate
         cd /path/to/RAFT-Stereo
         conda activate raftstereo
         python demo.py \
           --restore_ckpt models/raftstereo-middlebury.pth \
           --left_imgs "/path/to/prepared/pairs/*/im0.png" \
           --right_imgs "/path/to/prepared/pairs/*/im1.png" \
           --save_numpy \
           --output_directory /path/to/flow

      保留 ``--left_imgs`` 和 ``--right_imgs`` 两侧的引号，以便 ``demo.py`` 展开通配符并输出 ``flow/<timestamp>.npy``。

   4. **转换为 RGB-D**：退出 Conda 环境并重新激活 ``.venv-mapping``，将 ``prepared/`` 与 ``flow/`` 转换为 ``rgbd/``：

      .. code-block:: bash

         conda deactivate
         cd /path/to/RPent
         source .venv-mapping/bin/activate
         rpent mapping raft-to-rgbd \
           --input /path/to/prepared \
           --flow-dir /path/to/flow \
           --output /path/to/rgbd

.. _mapping-lingbot-depth:

.. dropdown:: 用 LingBot-Depth 优化深度图（可选）

   安装 ``mapping_lingbot`` 后，可在同一环境中运行 ``refine-depth`` 优化 ``rgbd/depth/`` 中的深度图。``rgbd/rgb/`` 中的彩色图须为 ``uint8`` RGB 或 RGBA 格式。将 ``--output`` 设为 ``--input`` 之外的新目录。

   .. code-block:: bash

      rpent mapping refine-depth \
        --input /path/to/rgbd \
        --output /path/to/refined-rgbd

   首次运行默认从 Hugging Face 下载 ``robbyant/lingbot-depth-pretrain-vitl-14-v0.5``；可通过 ``--model`` 指定本地 ``model.pt`` 权重或 Hugging Face 模型 ID。``refined-rgbd/`` 保留原始彩色图、``camera.yaml`` 和时间戳；在 :ref:`mapping-config` 运行 ``rpent mapping init-template`` 时改传 ``--rgbd /path/to/refined-rgbd``\ （若 ``rgbd/`` 来自 RAFT-Stereo，仍保留 ``--prepared /path/to/prepared``）。

.. _mapping-config:

2. 配置 RTAB-Map
----------------

使用 ``rpent mapping init-template`` 为新地图目录生成 ``rtabmap.ini``，传入 ``--rgbd /path/to/rgbd``\ （深度优化后改传 ``--rgbd /path/to/refined-rgbd``）填入数据路径：

* **SDK 导出或已有 RGB-D**：用 ``--camera-pose`` 指定拍摄 ``rgb/`` 图像的相机在机器人坐标系下的实测安装位姿。位置 ``x y z`` 以米为单位（``x`` 向前、``y`` 向左、``z`` 向上），角度 ``roll pitch yaw`` 以度为单位。

  如果 ``camera.yaml`` 中有 ``local_transform`` 字段，RTAB-Map 会优先使用该字段中的位姿，忽略 ``--camera-pose`` 的设置。要使用实测位姿，请保留原始标定文件，在副本中删除 ``local_transform`` 字段，并将副本用作数据集的 ``camera.yaml``。

  .. code-block:: bash

     rpent mapping init-template \
       --kind rtabmap \
       --rgbd /path/to/rgbd \
       --camera-pose 0 0 0.5 0 15 0 \
       --output /path/to/new-map/rtabmap.ini

* **RAFT-Stereo 输出**：传入 ``--prepared /path/to/prepared``，从 :ref:`方式 B：使用 RAFT-Stereo 从双目估计深度 <mapping-raft-depth>` 生成的 ``stereo.json`` 读取 ``local_transform``。命令直接沿用双目校正后保存的弧度值。

  .. code-block:: bash

     rpent mapping init-template \
       --kind rtabmap \
       --rgbd /path/to/rgbd \
       --prepared /path/to/prepared \
       --output /path/to/new-map/rtabmap.ini

开始建图前，核对 ``/path/to/new-map/rtabmap.ini`` 中的路径与 ``localTransform``。下例中，``--camera-pose`` 输入的 15 度俯仰角在配置文件中约为 0.262 弧度。

.. code-block:: ini

   [Core]
   Rtabmap\WorkingDirectory=/path/to/new-map

   [Camera]
   calibrationName=/path/to/rgbd/camera.yaml
   localTransform=0.0 0.0 0.5 0.0 0.2617993877991494 0.0
   RGBDImages\path_rgb=/path/to/rgbd/rgb
   RGBDImages\path_depth=/path/to/rgbd/depth

.. _mapping-build:

3. 建图与导出
-------------

导入 RGB-D 帧，运行视觉里程计与图优化，并导出二维占据栅格和三维点云：

.. code-block:: bash

   (
     cd /path/to/new-map &&
     set -o pipefail &&
     export QT_QPA_PLATFORM=offscreen &&
     rtabmap-dataRecorder -hide rtabmap.ini raw.db 2>&1 | tee import.log &&
     rtabmap-reprocess -default -odom -c rtabmap.ini raw.db rtabmap.db 2>&1 | tee mapping.log &&
     rtabmap-export --map --cloud --opt 2 --output map rtabmap.db 2>&1 | tee export.log
   )

* ``rtabmap-dataRecorder``：以无界面模式（``-hide``）将 ``rgb/`` 与 ``depth/`` 导入 ``raw.db``。
* ``rtabmap-reprocess``：按 ``rtabmap.ini`` 运行视觉里程计（``-odom``）与回环优化，生成 ``rtabmap.db``。
* ``rtabmap-export``：完成全局位姿图优化（``--opt 2``）后导出二维占据栅格（``--map``）和彩色三维点云（``--cloud``）。

.. dropdown:: 可选导出（优化轨迹与平面三自由度地图）

   * **优化轨迹**：导出 ``trajectory_poses.txt``，每行格式为 ``stamp x y z qx qy qz qw``\ （单位为米，``x`` 向前、``y`` 向左、``z`` 向上）：

     .. code-block:: bash

        (
          cd /path/to/new-map &&
          export QT_QPA_PLATFORM=offscreen &&
          rtabmap-export --poses --poses_format 10 --opt 2 --output trajectory rtabmap.db
        )

   * **平面运动约束**：在平坦地面行驶的轮式机器人可额外运行一次三自由度优化，生成 ``planar.db`` 并导出 ``planar.*``：

     .. code-block:: bash

        (
          cd /path/to/new-map &&
          export QT_QPA_PLATFORM=offscreen &&
          rtabmap-reprocess -c rtabmap.ini -noimu \
            --Reg/Force3DoF true --RGBD/ForceOdom3DoF true rtabmap.db planar.db &&
          rtabmap-export --map --cloud --opt 2 --output planar planar.db
        )

.. _mapping-results:

4. 查看结果
-----------

可在 RTAB-Map 查看器中打开并检查地图数据库（也可用 CloudCompare 或 MeshLab 查看 ``map_cloud.ply``）：

.. code-block:: bash

   rtabmap-databaseViewer /path/to/new-map/rtabmap.db

导出完成后，``/path/to/new-map/`` 包含以下文件：

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 文件
     - 用途
   * - ``rtabmap.db``
     - 包含视觉特征与位姿图的地图数据库，可用于查看、重处理或后续 RTAB-Map 定位。
   * - ``map.pgm`` + ``map.yaml``
     - 二维占据栅格及元数据，可直接供 ROS / Nav2 地图服务器加载。
   * - ``map_cloud.ply``
     - 彩色三维点云，用于检查场景几何结构与覆盖范围。
   * - ``trajectory_poses.txt``
     - 优化后的机器人基座位姿（运行可选轨迹导出后生成；传入 ``--poses_camera`` 可导出相机位姿）。
   * - ``planar.db``、``planar.pgm`` + ``planar.yaml``、``planar_cloud.ply``
     - 三自由度平面约束对应的地图数据库、二维占据栅格和三维点云（运行可选平面约束后生成）。
   * - ``raw.db``
     - 导入的原始 RGB-D 帧，便于调整参数后重新建图。
   * - ``import.log``、``mapping.log``、``export.log``
     - 各阶段运行日志。

用于定位或导航前，先对照实测尺寸核对地图尺度、障碍物边界和覆盖区域。若地图为空或断裂，查看 ``mapping.log`` 是否出现视觉里程计跟丢，并检查画面模糊、场景纹理及 ``camera.yaml`` 内参。
