.. _offline-mapping:

Offline Mapping
===============

Use RTAB-Map to build a map database, 2D occupancy grid, and colored 3D point cloud offline from recorded RGB-D or stereo data.

.. note::

   Validated on ZED 2i recordings from LeKiwi.

Prerequisites
-------------

* **RTAB-Map standalone tools:** Follow the `upstream standalone installation guide <https://github.com/introlab/rtabmap/wiki/Installation#standalone-version>`_ and confirm the CLI tools are on ``PATH``:

  .. code-block:: bash

     command -v rtabmap-dataRecorder rtabmap-reprocess rtabmap-export

* **RPent mapping tools (stereo input only):** Create and activate an isolated environment from the RPent checkout (see :doc:`../get_started/installation`):

  .. code-block:: bash

     ./rpent-install.sh install tool-mapping --venv .venv-mapping
     source .venv-mapping/bin/activate

* **RAFT-Stereo (stereo input only):** Clone `RAFT-Stereo <https://github.com/princeton-vl/RAFT-Stereo#requirements>`_ on a machine with an NVIDIA GPU and create its ``raftstereo`` Conda environment (Python 3.7.6).

.. _mapping-custom-depth:

1. Prepare RGB-D Data
---------------------

Prepare an ``rgbd/`` directory with aligned color images, depth images, and camera calibration:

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

Choose the path that matches your recording:

* **Existing RGB-D dataset:** Verify the layout above, then jump to :ref:`mapping-config`.
* **Camera SDK depth:** Follow :ref:`mapping-sdk-depth`.
* **Stereo images or side-by-side video:** Follow :ref:`mapping-raft-depth`.

.. _mapping-sdk-depth:

Export Depth with a Camera SDK
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Export your recording into the ``rgbd/`` layout above with your camera vendor's SDK, then continue to :ref:`mapping-config`. For ZED cameras, see the `ZED SDK depth sensing tutorial <https://github.com/stereolabs/zed-sdk/blob/master/tutorials/tutorial%203%20-%20depth%20sensing/python/depth_sensing.py>`_, which reads ``VIEW.LEFT`` and ``MEASURE.DEPTH`` from each frame.

.. _mapping-raft-depth:

Estimate Depth from Stereo with RAFT-Stereo
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If your recording has synchronized ``left/`` and ``right/`` image directories (PNG, JPEG, TIFF) or a local side-by-side stereo video (MP4, AVI, MKV, MOV; left view on the left), convert it to ``rgbd/`` in four steps.

**Step 1: Fill in stereo calibration**

Copy the calibration template and replace its placeholders with your camera parameters:

.. code-block:: bash

   cd /path/to/RPent
   cp components/tools/mapping/stereo.yaml /path/to/stereo.yaml

* ``image_size``: Single-eye ``[width, height]`` in pixels, such as ``[1280, 720]`` for a ``2560 × 720`` side-by-side video.
* ``left`` and ``right``: OpenCV pinhole intrinsics ``K`` and distortion ``D``. For fisheye cameras, export rectified pinhole pairs with vendor tools first.
* ``R`` and ``T_m``: Left-to-right optical transform ``X_right = R * X_left + T_m`` for a horizontal stereo pair, with ``T_m`` in meters.
* **Already rectified pairs:** Set rectified ``K``, zero ``D``, identity ``R``, and ``T_m: [-baseline_m, 0, 0]``. Add ``R_rect`` only if ``--camera-pose`` in Step 2 is measured on the physical camera rather than the rectified left view.

**Step 2: Rectify stereo pairs**

With ``.venv-mapping`` active, rectify the stereo sequence into a new ``--output`` directory outside ``--input``. Replace ``--camera-pose 0 0 0.5 0 0 0`` with your camera mounting pose in the robot frame (``x`` forward, ``y`` left, ``z`` up) as ``x y z roll pitch yaw`` in **meters and degrees**.

From an image directory, set ``--fps``, or pass ``--timestamps-from-names`` when filenames are already timestamps in seconds:

.. code-block:: bash

   cd /path/to/RPent
   python -m components.tools.mapping.prepare_stereo \
     --input /path/to/sequence \
     --calibration /path/to/stereo.yaml \
     --camera-pose 0 0 0.5 0 0 0 \
     --fps 5 \
     --output /path/to/prepared

From a constant-frame-rate side-by-side video, ``--step 3`` keeps every third frame. Convert variable-frame-rate videos to timestamped image pairs first:

.. code-block:: bash

   cd /path/to/RPent
   python -m components.tools.mapping.prepare_stereo \
     --input /path/to/stereo.mp4 \
     --calibration /path/to/stereo.yaml \
     --camera-pose 0 0 0.5 0 0 0 \
     --step 3 \
     --output /path/to/prepared

This writes ``pairs/<timestamp>/im0.png``, ``im1.png``, ``camera.yaml``, and ``stereo.json`` under ``prepared/``, and prints ``RTAB-Map localTransform=...`` for :ref:`mapping-config`.

**Step 3: Run RAFT-Stereo**

Download the weights with ``download_models.sh`` (or save `raftstereo-middlebury.pth <https://drive.google.com/file/d/1m3KoukUmKDoMv-ySOO6vBzYfWLyj9yqd/view>`_ directly into ``models/``), then run inference in the ``raftstereo`` environment:

.. code-block:: bash

   cd /path/to/RAFT-Stereo
   bash download_models.sh
   conda activate raftstereo
   python demo.py \
     --restore_ckpt models/raftstereo-middlebury.pth \
     --left_imgs "/path/to/prepared/pairs/*/im0.png" \
     --right_imgs "/path/to/prepared/pairs/*/im1.png" \
     --save_numpy \
     --output_directory /path/to/flow

Keep the quotes around ``--left_imgs`` and ``--right_imgs`` so ``demo.py`` expands the wildcards and writes ``flow/<timestamp>.npy``.

**Step 4: Convert flow to RGB-D**

Reactivate ``.venv-mapping`` and convert ``prepared/`` and ``flow/`` into ``rgbd/``:

.. code-block:: bash

   cd /path/to/RPent
   source .venv-mapping/bin/activate
   python -m components.tools.mapping.raft_to_rgbd \
     --input /path/to/prepared \
     --flow-dir /path/to/flow \
     --output /path/to/rgbd

.. _mapping-config:

2. Configure RTAB-Map
---------------------

Copy the configuration template into a new working directory:

.. code-block:: bash

   cd /path/to/RPent
   mkdir -p /path/to/new-map
   cp components/tools/mapping/rtabmap_rgbd.ini /path/to/new-map/rtabmap.ini

In ``/path/to/new-map/rtabmap.ini``, update the paths and camera pose below, leaving all other keys unchanged:

.. code-block:: ini

   [Core]
   Rtabmap\WorkingDirectory=/path/to/new-map

   [Camera]
   calibrationName=/path/to/rgbd/camera.yaml
   localTransform=0 0 0.5 0 0 0
   RGBDImages\path_rgb=/path/to/rgbd/rgb
   RGBDImages\path_depth=/path/to/rgbd/depth

``localTransform`` is the camera pose in the robot frame (``x`` forward, ``y`` left, ``z`` up) as ``x y z roll pitch yaw`` in **meters and radians**:

* **RAFT-Stereo output:** Copy the ``localTransform=...`` value printed in Step 2.
* **SDK or existing RGB-D:** Enter the measured pose of the exported RGB camera.

.. _mapping-build:

3. Build and Export the Map
---------------------------

Import the RGB-D frames, run visual odometry and graph optimization, and export the 2D grid and 3D point cloud:

.. code-block:: bash

   cd /path/to/new-map
   set -o pipefail
   export QT_QPA_PLATFORM=offscreen
   rtabmap-dataRecorder -hide rtabmap.ini raw.db 2>&1 | tee import.log &&
   rtabmap-reprocess -default -odom -c rtabmap.ini raw.db rtabmap.db 2>&1 | tee mapping.log &&
   rtabmap-export --map --cloud --opt 2 --output map rtabmap.db 2>&1 | tee export.log

Optional Exports
~~~~~~~~~~~~~~~~

* **Optimized trajectory:** Export ``trajectory_poses.txt`` with ``stamp x y z qx qy qz qw`` rows in meters (``x`` forward, ``y`` left, ``z`` up):

  .. code-block:: bash

     cd /path/to/new-map
     rtabmap-export --poses --poses_format 10 --opt 2 --output trajectory rtabmap.db

* **Planar motion constraints:** For wheeled robots moving on a flat floor, run an extra 3-DoF pass into ``planar.db`` and export ``planar.*``:

  .. code-block:: bash

     cd /path/to/new-map
     rtabmap-reprocess -c rtabmap.ini -noimu \
       --Reg/Force3DoF true --RGBD/ForceOdom3DoF true rtabmap.db planar.db &&
     rtabmap-export --map --cloud --opt 2 --output planar planar.db

.. _mapping-results:

4. View Results
---------------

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
     - Optimized camera poses (from the optional trajectory export).
   * - ``raw.db``
     - Imported RGB-D frames for rerunning mapping with different parameters.
   * - ``import.log``, ``mapping.log``, ``export.log``
     - Logs from each RTAB-Map stage.

Check map scale, obstacle boundaries, and coverage against physical measurements before using the map for localization or navigation. If a map is empty or fragmented, inspect ``mapping.log`` for lost visual odometry tracking and check image blur, scene texture, and ``camera.yaml`` intrinsics.
