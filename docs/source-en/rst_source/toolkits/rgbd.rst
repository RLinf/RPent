.. _generic-toolkit:

Embodied RGB-D Toolkit
======================

RPent gives the planner three read-only tools for recorded RGB-D frames.
``back_project`` locates surface points, ``segment`` outlines objects, and
``geometry`` measures the center of a circular rim.

Run a LIBERO Task
-----------------

LIBERO supports all three tools out of the box. For other simulators and real
robots, see :ref:`generic-toolkit-registration`.

Complete the simulator, checkpoint, and planner setup in :doc:`../simulators/libero`.
By default, LIBERO uses its own ``back_project`` and ``segment``. This command
switches to the toolkit versions on both ``agentview`` and ``wrist``.

.. code-block:: bash

   rpent --robot libero --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --rgbd-tools \
     --output-dir /tmp/rpent-libero-rgbd

To enable all three tools, use ``--geometry``. The experimental ``geometry``
tool measures rims on the primary camera (``agentview``) only. It needs Molmo
to point to the target if SAM3 finds no candidates or more than one. Start
the service as described in **Configure Molmo** in :doc:`../guides/flash`
and pass its address with ``--molmo-endpoint``.

.. code-block:: bash

   rpent --robot libero --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --geometry \
     --molmo-endpoint http://127.0.0.1:20703 \
     --output-dir /tmp/rpent-libero-geometry

LIBERO starts SAM3 locally by default. If you connect an existing service with
``--sam3-endpoint``, it must support candidate masks for ``geometry``.
With ``--planner api``, choose a model that accepts images. Startup rejects
``--no-images`` with ``--geometry`` because the planner needs to check the overlay.

Look under ``--output-dir`` for the results of each tool call. For step 0,
a rim measurement saves ``geometry_*.json/00.json`` and, if the tool selects
an object, ``geometry_overlay_*.png/00.png``. For a segmentation mask, look
for ``segment_mask_*.npz/00.npz``. See :ref:`run-output-files`.

Choose a Tool
-------------

Choose a tool based on what you know about the target and which point you
need. All three tools take a ``camera`` name and an optional step number
(``step``). Omitting ``step`` or passing ``-1`` selects the latest frame.
Coordinates are in meters in the world frame identified by ``world_frame_id``.

.. list-table::
   :header-rows: 1
   :widths: 17 39 44

   * - Tool
     - Inputs and Purpose
     - Result
   * - ``back_project``
     - In ``selection``, provide ``image_shape`` as the image's ``[height, width]`` and either a list of points (``points_rc``, in ``[row, column]`` order) or a rectangular box (``box_rc``). Set ``height_m`` to keep only points within a given height range in the world frame.
     - For selected points, the tool returns 3D coordinates in input order, with ``null`` for points with invalid depth or points excluded by the filter. For a box, it returns the coordinates of one measured surface point and the 3D bounds of the visible surfaces inside the box.
   * - ``segment``
     - Use ``prompt`` to describe the target or ``point`` to specify a pixel on it. For a point, use ``[row, column]`` and provide the image's ``image_shape`` as ``[height, width]``. If you supply both ``prompt`` and ``point``, the tool returns the mask generated from the text only if it contains the point.
     - The result includes the paths to the saved candidate mask and overlay image. If enough points inside the mask have valid depth, the three components of ``world_xyz`` are the medians of their X, Y and Z coordinates, respectively.
   * - ``geometry``
     - Fit the upper circular rim of a cup, bowl or plate from one frame. Pass ``object_prompt``, ``query``, and ``required_geometry``.
     - The overlay highlights the selected object. If the fit passes, ``geometry.ring_center.value`` gives the center at the height of the rim.

Measure a Circular Rim
~~~~~~~~~~~~~~~~~~~~~~

To locate the white cup on a plate, the planner names the whole object in
``object_prompt`` and adds its position in ``query``. The only supported
``required_geometry`` value is ``["ring_center"]``.

.. code-block:: json

   {"camera": "agentview", "step": 0, "query": "the white cup on the plate",
    "object_prompt": "white cup", "required_geometry": ["ring_center"]}

The tool returns the rim center when ``status`` is ``usable`` or ``warning``.
A warning can indicate an ambiguous match. If the fit fails, the tool returns
``insufficient_evidence`` with a reason and no coordinates.

When SAM3 finds one candidate, the tool skips the Molmo check. Even a
``usable`` center can therefore belong to the wrong object. Before using the
coordinates, the planner checks the highlighted object against the full
``query``. If the match is wrong or unclear, the planner discards the
coordinates and locates the target again.

.. dropdown:: Fixed-Frame Rim Accuracy in LIBERO-PRO

   The `fixed-frame checklist <https://github.com/nanji17/RPent-geometry-test/blob/1faf64e069c7a7fc331e3dfb609f476dcf99c230/checklists/libero/libero-fixed-frame-tests-r1.json>`_
   covers 12 tasks from the task and swap suites for LIBERO-PRO Spatial, Goal,
   and LIBERO-10. Seeds 1–5 give 60 scenes. Five scenes include requests for
   two mugs each, for a total of 65 requests covering cups, mugs, and bowls.

   With SAM3 and Molmo2-8B on the step-0 ``agentview`` frames, all 65 requests
   returned a center without warnings. Against the MuJoCo reference, the mean,
   median, and maximum 3D errors were 0.854 mm, 0.823 mm, and 1.163 mm.
   These figures measure single-frame rim accuracy. End-to-end task success
   uses LIBERO's ``terminated`` signal. See the
   `results summary <https://github.com/nanji17/RPent-geometry-test/blob/1faf64e069c7a7fc331e3dfb609f476dcf99c230/README.md#L21-L27>`_.

.. _generic-toolkit-registration:

Integrate on a Robot
--------------------

Register the tools with the robot's toolkit and supply an observation adapter
that reads the RGB image and aligned 3D data for the requested camera and step.

.. dropdown:: Observation adapter contract and registration example

   For each call to ``get_observation(camera=..., step=...)``, the adapter
   returns an RGB image and one of the following forms of aligned 3D data.

   - ``world_xyz`` gives each pixel's world coordinates in meters. The camera
     pose is optional.
   - ``depth_m`` gives depth along the optical axis in meters. Converting depth
     to world coordinates requires ``intrinsics`` and ``camera_to_world``.
     For a moving camera, use its pose at capture time.

   Supply the world up direction (``up_direction``) for rim measurements and
   for height filtering with ``back_project``.

   Before registering tools with the platform's ``toolkit``, prepare the observation
   adapter ``observations``, the current session's state object ``state`` (an
   ``EnvState`` instance), and an initialized segmentation client ``segmenter``.

   Set ``grounder = None`` to register only ``back_project`` and ``segment``.
   To enable ``geometry``, supply a ``grounder`` that selects points on the
   original image. With ``primary_camera=None``, the tool accepts any
   camera the adapter provides. Set ``primary_camera`` to a camera name to
   restrict measurements to that camera.

   .. code-block:: python

      from functools import partial

      from components.tools.rgbd.back_project import back_project
      from components.tools.rgbd.segment import SegmentTool

      # observations.get_observation() returns a GeometryObservation.
      sample = back_project.with_handler(partial(back_project, observations=observations))
      toolkit.add_tool(sample)
      masks = SegmentTool(observations=observations, state=state, segmenter=segmenter)
      toolkit.add_tool(masks.segment)

      if grounder is not None:
          from components.tools.rgbd.geometry.geometry_tool import GeometryTool

          # A custom segmenter must implement segment() and segment_candidates().
          # For external SAM3, sam3.capabilities must list sam3.segment_candidates.
          geometry = GeometryTool(
              observations=observations, state=state, segmenter=segmenter,
              grounder=grounder, check_cancelled=toolkit.raise_if_cancelled,
              primary_camera=None,
          )
          toolkit.add_tool(geometry.geometry)

   If step numbers restart in each episode, clear the cached measurements
   at the start of each episode when reusing the same tool.

   .. code-block:: python

      geometry.reset_cache()
