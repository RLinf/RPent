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
are all in meters.

Choose a Tool
-------------

.. list-table::
   :header-rows: 1
   :widths: 17 40 43

   * - Tool
     - What it does
     - Result
   * - ``back_project``
     - Reads the 3D coordinates of up to 16 pixels or summarizes the visible surfaces in a box.
     - ``samples_xyz`` lists coordinates in input order, with ``null`` for invalid depth. A box returns the valid pixel count and, with enough depth samples, two estimates of the surface position.
   * - ``segment``
     - Produces a candidate mask from a text description or a pixel on the target.
     - When the tool returns a candidate mask, it lists the filenames for the mask and overlay and attaches the overlay for review. If at least 10 pixels in the mask have valid depth, ``world_xyz`` gives the medians of their X, Y and Z coordinates.
   * - ``geometry``
     - Locates the object described in ``query`` and checks that selected points lie on it. In LIBERO, list part measurements in ``required_geometry``.
     - Returns a surface point, visible bounds or measurements that pass quality checks. The tool can use other cameras at the same step.

Use the Tools in a Simulator
----------------------------

Specify the ``camera`` and recorded ``step`` for each tool. Use ``step=-1``
for the latest record. Pick pixels in row, column order. Copy the recorded
[height, width] from ``view_specs`` in ``view_env_state`` into
``selection.image_shape`` for ``back_project`` or ``image_shape`` for a
``segment`` point prompt. Neither tool rescales pixels.

LIBERO
~~~~~~

Add ``--rgbd-tools`` to the :doc:`LIBERO run command <../simulators/libero>`
to replace LIBERO's ``back_project`` and ``segment`` with the shared RGB-D
versions. Both read the RGB image, world XYZ map and calibration for the camera
(``agentview`` or ``wrist``) and step.

The JSON examples below show the arguments the planner passes to each tool.
They use a 1024×1024 image from ``agentview``.

To read the 3D surface position at a pixel, call ``back_project``:

.. code-block:: json

   {"camera": "agentview", "step": 0,
    "selection": {"image_shape": [1024, 1024], "points_rc": [[200, 240]]}}

Set ``selection.image_shape`` to the exact height and width of the recorded
image. Choose either ``points_rc`` or a tight ``box_rc`` in top, left, bottom,
right order. The bottom and right edges are excluded. The box counts all valid
pixels (``n_valid``), including background. With fewer than eight, the tool
requests a new observation. Otherwise, ``median_xyz`` gives the median on each
axis. ``center_xyz`` uses the midpoints of the X and Y ranges and the median Z.
Check the image before acting because either estimate can fall outside the target.

.. code-block:: json

   {"camera": "agentview", "step": 0,
    "selection": {"image_shape": [1024, 1024], "box_rc": [180, 220, 240, 280]}}

To segment an object, call ``segment`` with exactly one of ``prompt`` or
``point``. To describe the target in text:

.. code-block:: json

   {"camera": "agentview", "step": 0, "prompt": "white cup"}

For a point prompt, pass ``image_shape`` alongside ``point``. If the camera
recorded more than one resolution, the tool selects the matching RGB-D pair.
An unrecorded size returns an error before SAM3 runs.

.. code-block:: json

   {"camera": "agentview", "step": 0, "point": [200, 240],
    "image_shape": [1024, 1024]}

In LIBERO, the experimental ``geometry`` tool requires a Molmo service with
native pointing and target verification (``molmo.verify``). For setup, see
:doc:`../guides/flash`.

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
in meters and ``height`` in ``missing_geometry``. If both quantities
can be estimated but one fails a quality check, ``warning`` includes only the
accepted value. If neither passes, ``insufficient_evidence`` lets the planner
choose another action.

RoboTwin
~~~~~~~~

Add ``--rgbd-tools`` to a :doc:`RoboTwin run <../simulators/robotwin>` to
replace ``sample_world_xyz`` and ``query_world_map`` with ``back_project``.
This works without SAM3 on recorded ``head``, ``left_wrist`` and ``right_wrist``
images. The default ``sample_world_xyz`` takes a 3×3 neighborhood median for
up to 256 pixels. ``back_project`` reads the 3D coordinates at up to 16
individual pixels or summarizes a box. Configuring SAM3 also enables
``segment``. This example selects an object in a 240×320 head image.

.. code-block:: json

   {"camera": "head", "step": 0, "point": [120, 160], "image_shape": [240, 320]}

For local segmentation, install both components in one Python 3.11 environment
with ``./rpent-install.sh install robot-robotwin model-sam3 --venv .venv-robotwin``.
Activate it with ``source .venv-robotwin/bin/activate`` and follow the RoboTwin
guide for assets, LingBot and planner setup. Download ``sam3.pt`` from
`facebook/sam3 <https://huggingface.co/facebook/sam3>`_ into ``$HOME/checkpoints/sam3``
and run ``export SAM3_CHECKPOINT_PATH="$HOME/checkpoints/sam3/sam3.pt"``.
Use ``--sam3-cuda-device`` to select the local GPU.

To reuse a :doc:`running SAM3 service <../guides/advanced_deployment>`,
pass its address with ``--sam3-endpoint``. This skips local SAM3 startup.
``--sam3-cuda-device`` and ``--sam3-endpoint`` require ``--rgbd-tools``
and cannot be combined. To use only ``back_project``, leave
``SAM3_CHECKPOINT_PATH`` unset and omit both options.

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
   aligned world XYZ map giving each pixel's surface coordinates in meters, or an
   aligned optical-axis depth map in meters together with the camera intrinsics
   and the camera-to-world transform.

   If a camera records multiple resolutions, return the frame that matches
   ``selection.image_shape`` for ``back_project`` or ``image_shape`` for
   ``segment``. Use the exact recorded pixel grid. For ``geometry``,
   supply the world up direction (``up_direction``) and camera pose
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
