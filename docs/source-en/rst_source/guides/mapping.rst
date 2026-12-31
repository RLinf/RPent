.. _offline-mapping:

Offline Mapping
===============

Build an RTAB-Map database, 2D occupancy grid, and colored 3D point cloud offline
from recorded RGB-D or stereo data for indoor mobile-robot localization,
navigation, or scene verification.

.. note::

   This workflow has been validated on ZED 2i recordings from a wheeled mobile robot.

Prerequisites
-------------

* **RTAB-Map standalone tools:** Follow the `upstream standalone installation guide <https://github.com/introlab/rtabmap/wiki/Installation#standalone-version>`_ and confirm the CLI tools are on ``PATH``:

  .. code-block:: bash

     command -v rtabmap-dataRecorder rtabmap-reprocess rtabmap-export

* **RPent mapping CLI:** Choose one option in your RPent checkout (see :doc:`../get_started/installation`).

  * ``--tool mapping`` installs the tools for generating configuration templates and processing stereo data.
  * ``--tool mapping_lingbot`` includes those tools and :ref:`LingBot-Depth <mapping-lingbot-depth>`. It requires Linux and a CUDA-capable NVIDIA GPU.

  Use your chosen ``--tool`` value in the install command.

  .. code-block:: bash

     cd /path/to/RPent
     rpent install --tool mapping --venv .venv-mapping
     source .venv-mapping/bin/activate

  If you switch between the two options, use a fresh ``--venv`` directory to keep the existing environment.

.. _mapping-custom-depth:

1. Prepare RGB-D Data
---------------------

Prepare an ``rgbd/`` directory containing aligned color images, depth images, and camera calibration:

.. code-block:: text

   rgbd/
     rgb/1.0.png
     rgb/1.2.png
     depth/1.0.png
     depth/1.2.png
     camera.yaml

* ``rgb/``: Undistorted color PNGs.
* ``depth/``: Pixel-aligned single-channel ``uint16`` PNGs at the same resolution, in millimeters. Set invalid pixels and depths above ``65.535`` m to ``0``.
* ``camera.yaml``: OpenCV/RTAB-Map calibration for ``rgb/``.
* **Filenames:** Matching positive, strictly increasing timestamps in seconds with consistent decimal places, such as ``1.0.png`` and ``1.2.png``.

If you already have an RGB-D dataset in this layout, continue directly to :ref:`mapping-config` (or expand :ref:`Refine Depth with LingBot-Depth <mapping-lingbot-depth>` below first). Otherwise, expand Option A or Option B to generate ``rgbd/``.

.. _mapping-sdk-depth:

.. dropdown:: Option A: Export Depth with a Camera SDK

   Export your recording into the ``rgbd/`` layout above with your camera vendor's SDK, then continue to :ref:`mapping-config` (or :ref:`refine depth <mapping-lingbot-depth>` below first). For ZED cameras, see the `ZED SDK depth sensing tutorial <https://github.com/stereolabs/zed-sdk/blob/master/tutorials/tutorial%203%20-%20depth%20sensing/python/depth_sensing.py>`_, which reads ``VIEW.LEFT`` and ``MEASURE.DEPTH`` from each frame.

.. _mapping-raft-depth:

.. dropdown:: Option B: Estimate Depth from Stereo with RAFT-Stereo

   Use this branch if your recording has synchronized ``left/`` and ``right/`` image directories (PNG, JPEG, TIFF) or a local side-by-side stereo video (MP4, AVI, MKV, MOV; left view on the left).

   **Extra prerequisites:** On a machine with an NVIDIA GPU, clone `RAFT-Stereo <https://github.com/princeton-vl/RAFT-Stereo#requirements>`_, create its ``raftstereo`` Conda environment (Python 3.7.6), and prepare ``models/raftstereo-middlebury.pth`` (run ``bash download_models.sh`` in the RAFT-Stereo checkout or save `raftstereo-middlebury.pth <https://drive.google.com/file/d/1m3KoukUmKDoMv-ySOO6vBzYfWLyj9yqd/view>`_ into ``models/``).

   1. **Fill in stereo calibration:** With ``.venv-mapping`` active, write the packaged calibration template and replace its placeholders with your camera parameters:

      .. code-block:: bash

         rpent mapping init-template --kind stereo --output /path/to/stereo.yaml

      * ``image_size``: Single-eye ``[width, height]`` in pixels, such as ``[1280, 720]`` for a ``2560 × 720`` side-by-side video.
      * ``left`` and ``right``: OpenCV pinhole intrinsics ``K`` and distortion ``D``. For fisheye cameras, export rectified pinhole pairs with vendor tools first.
      * ``R`` and ``T_m``: Left-to-right optical transform ``X_right = R * X_left + T_m`` for a horizontal stereo pair, with ``T_m`` in meters.

      .. dropdown:: Pre-rectified Stereo Pairs and ``R_rect``

         For already rectified pairs, set rectified ``K``, zero ``D``, identity ``R``, and ``T_m: [-baseline_m, 0, 0]``. Add ``R_rect`` (9-element row-major matrix satisfying ``X_rect = R_rect * X_raw``) only if ``--camera-pose`` below is measured on the unrectified physical camera rather than the rectified left view.

   2. **Rectify stereo pairs:** Rectify the stereo sequence into a new ``--output`` directory outside ``--input``. For image directories, pass the parent directory containing ``left/`` and ``right/`` as ``--input`` and specify ``--fps`` (or ``--timestamps-from-names`` when filenames are already timestamps in seconds). Replace ``--camera-pose 0 0 0.5 0 0 0`` with your left camera mounting pose in the robot frame (``x`` forward, ``y`` left, ``z`` up) as ``x y z roll pitch yaw`` in **meters and degrees**:

      .. code-block:: bash

         rpent mapping prepare-stereo \
           --input /path/to/sequence \
           --calibration /path/to/stereo.yaml \
           --camera-pose 0 0 0.5 0 0 0 \
           --fps 5 \
           --output /path/to/prepared

      With ``--fps``, the command sorts frames by number if every filename has a numeric stem (for example, ``9.png`` comes before ``10.png``). Otherwise it sorts filenames lexicographically.

      This writes ``camera.yaml`` and ``stereo.json`` (including the rectification-adjusted ``local_transform``) under ``prepared/``, and ``im0.png`` and ``im1.png`` under ``prepared/pairs/<timestamp>/``.

      .. dropdown:: Side-by-Side Video Input and Subsampling (``--step``)

         From a constant-frame-rate side-by-side video, pass ``--step 3`` to keep every third frame:

         .. code-block:: bash

            rpent mapping prepare-stereo \
              --input /path/to/stereo.mp4 \
              --calibration /path/to/stereo.yaml \
              --camera-pose 0 0 0.5 0 0 0 \
              --step 3 \
              --output /path/to/prepared

         Convert variable-frame-rate videos to timestamped image pairs first.

   3. **Run RAFT-Stereo:** Exit ``.venv-mapping`` if active in the current shell, then run inference in the ``raftstereo`` Conda environment:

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

      Keep the quotes around ``--left_imgs`` and ``--right_imgs`` so ``demo.py`` expands the wildcards and writes ``flow/<timestamp>.npy``.

   4. **Convert flow to RGB-D:** Deactivate Conda, reactivate ``.venv-mapping``, and convert ``prepared/`` and ``flow/`` into ``rgbd/``:

      .. code-block:: bash

         conda deactivate
         cd /path/to/RPent
         source .venv-mapping/bin/activate
         rpent mapping raft-to-rgbd \
           --input /path/to/prepared \
           --flow-dir /path/to/flow \
           --output /path/to/rgbd

.. _mapping-lingbot-depth:

.. dropdown:: Refine Depth with LingBot-Depth (Optional)

   With ``mapping_lingbot`` installed, run ``refine-depth`` in the same environment to refine the depth images in ``rgbd/depth/``. The images in ``rgbd/rgb/`` must be ``uint8`` RGB or RGBA. Choose a new ``--output`` directory outside ``--input``.

   .. code-block:: bash

      rpent mapping refine-depth \
        --input /path/to/rgbd \
        --output /path/to/refined-rgbd

   The first run downloads ``robbyant/lingbot-depth-pretrain-vitl-14-v0.5`` from Hugging Face by default; pass ``--model`` to use a local ``model.pt`` checkpoint or another Hugging Face model ID. ``refined-rgbd/`` preserves the original color images, ``camera.yaml``, and timestamps; pass ``--rgbd /path/to/refined-rgbd`` to ``rpent mapping init-template`` in :ref:`mapping-config` (keeping ``--prepared /path/to/prepared`` if ``rgbd/`` came from RAFT-Stereo).

.. _mapping-config:

2. Configure RTAB-Map
---------------------

Generate ``rtabmap.ini`` for a new map directory with ``rpent mapping init-template``. Pass ``--rgbd /path/to/rgbd`` (or ``--rgbd /path/to/refined-rgbd`` if refined above) to populate the dataset paths:

* **SDK or existing RGB-D:** Use ``--camera-pose`` to specify the measured mounting pose of the camera that captured ``rgb/``. Enter ``x y z`` in meters in the robot frame (``x`` forward, ``y`` left, ``z`` up) and ``roll pitch yaw`` in degrees.

  If ``camera.yaml`` contains ``local_transform``, RTAB-Map uses that pose even when you pass ``--camera-pose``. To use the measured pose, keep the original calibration file and use a copy without ``local_transform`` as the dataset's ``camera.yaml``.

  .. code-block:: bash

     rpent mapping init-template \
       --kind rtabmap \
       --rgbd /path/to/rgbd \
       --camera-pose 0 0 0.5 0 15 0 \
       --output /path/to/new-map/rtabmap.ini

* **RAFT-Stereo output:** Pass ``--prepared /path/to/prepared`` to read ``local_transform`` from the ``stereo.json`` file generated in :ref:`Option B: Estimate Depth from Stereo with RAFT-Stereo <mapping-raft-depth>`. The command uses the rectification-adjusted angles already stored in radians.

  .. code-block:: bash

     rpent mapping init-template \
       --kind rtabmap \
       --rgbd /path/to/rgbd \
       --prepared /path/to/prepared \
       --output /path/to/new-map/rtabmap.ini

Verify the paths and ``localTransform`` in ``/path/to/new-map/rtabmap.ini`` before building the map. In the ``--camera-pose`` example, the command converts the 15-degree pitch to approximately 0.262 radians.

.. code-block:: ini

   [Core]
   Rtabmap\WorkingDirectory=/path/to/new-map

   [Camera]
   calibrationName=/path/to/rgbd/camera.yaml
   localTransform=0.0 0.0 0.5 0.0 0.2617993877991494 0.0
   RGBDImages\path_rgb=/path/to/rgbd/rgb
   RGBDImages\path_depth=/path/to/rgbd/depth

.. _mapping-build:

3. Build and Export the Map
---------------------------

Import the RGB-D frames, run visual odometry and graph optimization, and export the 2D occupancy grid and 3D point cloud:

.. code-block:: bash

   (
     cd /path/to/new-map &&
     set -o pipefail &&
     export QT_QPA_PLATFORM=offscreen &&
     rtabmap-dataRecorder -hide rtabmap.ini raw.db 2>&1 | tee import.log &&
     rtabmap-reprocess -default -odom -c rtabmap.ini raw.db rtabmap.db 2>&1 | tee mapping.log &&
     rtabmap-export --map --cloud --opt 2 --output map rtabmap.db 2>&1 | tee export.log
   )

* ``rtabmap-dataRecorder``: Imports ``rgb/`` and ``depth/`` into ``raw.db`` headlessly (``-hide``).
* ``rtabmap-reprocess``: Runs visual odometry (``-odom``) and loop-closure optimization with ``rtabmap.ini`` to produce ``rtabmap.db``.
* ``rtabmap-export``: Optimizes the full pose graph (``--opt 2``) and writes the 2D occupancy grid (``--map``) and colored 3D point cloud (``--cloud``).

.. dropdown:: Optional Exports (Optimized Trajectory and Planar 3-DoF Map)

   * **Optimized trajectory:** Export ``trajectory_poses.txt`` with ``stamp x y z qx qy qz qw`` rows in meters (``x`` forward, ``y`` left, ``z`` up):

     .. code-block:: bash

        (
          cd /path/to/new-map &&
          export QT_QPA_PLATFORM=offscreen &&
          rtabmap-export --poses --poses_format 10 --opt 2 --output trajectory rtabmap.db
        )

   * **Planar motion constraints:** For wheeled robots moving on a flat floor, run an extra 3-DoF pass into ``planar.db`` and export ``planar.*``:

     .. code-block:: bash

        (
          cd /path/to/new-map &&
          export QT_QPA_PLATFORM=offscreen &&
          rtabmap-reprocess -c rtabmap.ini -noimu \
            --Reg/Force3DoF true --RGBD/ForceOdom3DoF true rtabmap.db planar.db &&
          rtabmap-export --map --cloud --opt 2 --output planar planar.db
        )

.. _mapping-results:

4. View Results
---------------

Inspect the generated database interactively with the RTAB-Map viewer (or open ``map_cloud.ply`` in a point-cloud viewer such as CloudCompare or MeshLab):

.. code-block:: bash

   rtabmap-databaseViewer /path/to/new-map/rtabmap.db

After export, ``/path/to/new-map/`` contains:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - File
     - Purpose
   * - ``rtabmap.db``
     - Map database with visual features and pose graph, reusable for inspection, reprocessing, or RTAB-Map localization.
   * - ``map.pgm`` + ``map.yaml``
     - 2D occupancy grid and metadata ready for ROS / Nav2 map servers.
   * - ``map_cloud.ply``
     - Colored 3D point cloud for checking scene geometry and coverage.
   * - ``trajectory_poses.txt``
     - Optimized robot base poses (from the optional trajectory export; pass ``--poses_camera`` for camera poses).
   * - ``planar.db``, ``planar.pgm`` + ``planar.yaml``, ``planar_cloud.ply``
     - 3-DoF planar database, 2D occupancy grid, and 3D point cloud (from the optional planar pass).
   * - ``raw.db``
     - Imported RGB-D frames for rerunning mapping with different parameters.
   * - ``import.log``, ``mapping.log``, ``export.log``
     - Logs from each RTAB-Map stage.

Check map scale, obstacle boundaries, and coverage against physical measurements before using the map for localization or navigation. If a map is empty or fragmented, inspect ``mapping.log`` for lost visual odometry tracking and check image blur, scene texture, and ``camera.yaml`` intrinsics.
