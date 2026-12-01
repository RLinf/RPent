.. _generic-toolkit:

Embodied RGB-D Toolkit
======================

Use RPent's read-only RGB-D perception tools to look up 3D surface positions at
image pixels, segment objects, or measure object parts from recorded camera
observations.

For example, if the planner selects a pixel on the side of a cup,
``back_project`` can return the 3D coordinates of that surface point.
Given that pixel or the description "white cup", ``segment`` can return a
candidate mask for the cup's visible region. The planner can inspect the
overlay to check whether the mask covers the intended cup.
With sufficient observations, ``geometry`` can fit the rim to find its center and
radius, or estimate the cup's height from its rim and base centers. The
``world_frame_id`` in the result identifies the world frame for the surface
point and the rim center. The coordinate components, rim radius and cup height
are all in metres.

Choose a Tool
-------------

.. list-table::
   :header-rows: 1
   :widths: 17 40 43

   * - Tool
     - What it does
     - Result
   * - ``back_project``
     - Reads the 3D position of visible surfaces at selected pixels or inside a rectangular box. It can keep only points within a height range in the world frame.
     - For selected points, the 3D coordinates in input order, with ``null`` for points with invalid depth or points excluded by the filter. For a box, the coordinates of one measured surface point and the 3D bounds of the visible surfaces inside the box.
   * - ``segment``
     - Segments a candidate mask of the target from a text description or from one pixel on the target.
     - When the target is found, the file names of the mask and overlay image, with the overlay attached for review. If enough points inside the mask have valid depth, also ``world_xyz``, the medians of their X, Y and Z coordinates.
   * - ``geometry``
     - Describe the target in ``query``. You can request the 3D coordinates of a point on its visible surface or the bounds of its visible region. To measure the position or size of a specific part, list the measurements in ``required_geometry``.
     - The tool selects image points internally and checks whether they lie on the target object. If needed, it also examines images recorded by other cameras at the same step. It returns a numerical value for a fitted quantity only if the fit passes its quality checks.

Use the Tools in a Simulator
----------------------------

All three tools take a recorded ``step``. Use ``step=-1`` for the latest
record. When selecting a pixel on an image, set ``image_shape`` to that image's
height and width and give the pixel as [row, column]. The examples below
use LIBERO's ``agentview`` camera and its 1024×1024 image.

To read the 3D surface position at a pixel, call ``back_project``:

.. code-block:: json

   {"camera": "agentview", "step": 0,
    "selection": {"image_shape": [1024, 1024], "points_rc": [[200, 240]]}}

``samples_xyz`` in the result lists the 3D coordinates in input order. To read
a region, replace ``points_rc`` with a rectangular box ``box_rc`` as
[top, left, bottom, right]. The bottom and right edges are exclusive. To keep
only points within a height range, put ``height_m`` inside ``selection``.
This box selects surfaces between 0.75 and 0.85 metres high.

.. code-block:: json

   {"camera": "agentview", "step": 0,
    "selection": {"image_shape": [1024, 1024], "box_rc": [180, 220, 240, 280],
                  "height_m": [0.75, 0.85]}}

To segment an object, call ``segment`` with exactly one of ``prompt`` or
``point``. To describe the target in text:

.. code-block:: json

   {"camera": "agentview", "step": 0, "prompt": "white cup"}

Or give one pixel on the target, together with ``image_shape``:

.. code-block:: json

   {"camera": "agentview", "step": 0, "point": [200, 240],
    "image_shape": [1024, 1024]}

LIBERO
~~~~~~

For the requested camera (``agentview`` or ``wrist``) and step, LIBERO's
adapter loads the RGB image, world XYZ map and calibration. LIBERO runs keep
their own ``back_project`` and ``segment`` unless you add ``--rgbd-tools``,
which replaces them with the generic tools and their schemas for any planner.

``geometry`` is experimental and requires a Molmo service that supports native
pointing and target verification (``molmo.verify``). For startup instructions,
see `Configure Molmo <../guides/flash.html#configure-molmo>`_.

Set ``MOLMO_ENDPOINT`` to the service address and add
``--geometry --molmo-endpoint "$MOLMO_ENDPOINT"`` to the LIBERO run command.
``--geometry`` also enables the generic ``back_project`` and ``segment`` tools.

For example, a planner can request the rim radius and full height of the same cup
in one ``geometry`` call.

.. code-block:: json

   {"camera": "agentview", "step": 0, "query": "the white cup on the plate",
    "required_geometry": ["rim_radius", "height"]}

If both fits pass, the status is ``usable``. If the rim can be fitted but the base
is hidden in every recorded view, the planner gets ``partial`` with the rim radius
in metres and ``height`` in ``missing_geometry``. If both quantities
can be estimated but one fails a quality check, ``warning`` includes only the
accepted value. If neither passes, ``insufficient_evidence`` lets the planner
choose another action.

RoboTwin
~~~~~~~~

Add ``--rgbd-tools`` to a :doc:`RoboTwin run <../simulators/robotwin>` to
enable ``back_project`` and ``segment``. Both tools read the recorded
``head``, ``left_wrist`` or ``right_wrist`` camera at the requested step.
For example, to segment the object under a pixel in a 240×320 head image:

.. code-block:: json

   {"camera": "head", "step": 0, "point": [120, 160], "image_shape": [240, 320]}

For a local SAM3 worker, install SAM3 in the same Python 3.11 environment
as RoboTwin. After configuring the RoboTwin assets, LingBot checkpoint and
planner, set the checkpoint path to your copy of ``sam3.pt`` and run:

.. code-block:: bash

   ./rpent-install.sh install robot-robotwin model-sam3 --venv .venv-robotwin-rgbd
   source .venv-robotwin-rgbd/bin/activate
   export SAM3_CHECKPOINT_PATH="$HOME/models/sam3/sam3.pt"
   rpent --robot robotwin --task-name beat_block_hammer --seed 100000 \
     --planner codex --model gpt-5.5 --rgbd-tools \
     --output-dir "$HOME/rpent-runs/robotwin-rgbd"

With a running SAM3 service, use the standard RoboTwin environment and add
``--sam3-endpoint http://127.0.0.1:8114`` to the same ``rpent`` command,
substituting the service address. See :doc:`../guides/advanced_deployment`
for service setup.

.. _generic-toolkit-registration:

Integrate on a Robot
--------------------

To enable these tools on a real robot or a new simulator, implement an
observation adapter that returns each step's RGB-D frame and calibration in the
world frame (using the arm's capture-time pose for wrist cameras) and register
the tools on the robot's toolkit.

.. dropdown:: Observation adapter contract and registration example

   For a simulator or a real robot, implement ``get_observation(camera=..., step=...)``
   on the platform's observation adapter. The method returns a
   ``components.tools.rgbd.observation.GeometryObservation`` containing the RGB image and its
   3D data for that camera and step. The adapter can supply an
   aligned world XYZ map giving each pixel's surface coordinates in metres, or an
   aligned optical-axis depth map in metres together with the camera intrinsics
   and the camera-to-world transform.

   To filter ``back_project`` samples by height, supply the world up direction
   (``up_direction``). When ``geometry`` measures the object described in ``query``,
   the observation adapter must supply both ``up_direction`` and the camera pose
   (``camera_to_world``).
   For platforms with multiple calibrated cameras, the adapter can implement
   ``additional_observations(primary)`` to return other views from the same step
   in the same world frame.

   Before registering tools with the platform's ``toolkit``, prepare the observation
   adapter ``observations``, the current session's state object ``state`` (an
   ``EnvState`` instance), and an initialized segmentation client ``segmenter``.

   The example below registers ``back_project`` and ``segment`` when the platform
   initializes its ``toolkit``, so the planner can call them during a task. To use
   only these two tools, set ``grounder`` to ``None``. If you provide a ``grounder``,
   the example also registers ``geometry``.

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

   ``geometry`` caches measurement results for the current observation step. If
   you reuse the same geometry tool instance across episodes and step numbers
   restart, call ``geometry.reset_cache()`` at the start of each new episode to
   clear the cache.
