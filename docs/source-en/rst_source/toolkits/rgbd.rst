.. _generic-toolkit:

Embodied RGB-D Toolkit
======================

Use these read-only tools to give the planner surface points, object masks, and
rim centers from recorded RGB-D frames. The tools return 3D coordinates in meters
in the world frame identified by ``world_frame_id``.

Choose a Tool
-------------

All three tools take a ``camera``. Use ``step`` to select a recorded frame.
Omit it or pass ``-1`` to use the latest frame.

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
     - Use ``prompt`` to describe the target or ``point`` to specify a pixel on it. For a point, use ``[row, column]`` and provide the image's ``image_shape`` as ``[height, width]``. If you provide both, the tool generates a candidate mask from the description and returns it only after confirming that it contains the selected point.
     - The result includes the paths to the saved candidate mask and overlay image. If enough points inside the mask have valid depth, the three components of ``world_xyz`` are the medians of their X, Y and Z coordinates, respectively.
   * - ``geometry``
     - Fit the upper circular rim of a cup, bowl or plate from one frame. Pass ``object_prompt``, ``query``, and ``required_geometry``.
     - An accepted fit returns the center in ``geometry.ring_center.value``. If the tool selects an object, it returns an overlay that highlights it.

Measure a Circular Rim
~~~~~~~~~~~~~~~~~~~~~~

In a ``geometry`` call, name the whole object in ``object_prompt``. Use
``query`` to distinguish it by appearance or location. The supported
``required_geometry`` value is ``["ring_center"]``.

.. code-block:: json

   {"camera": "agentview", "step": 0, "query": "the white cup on the plate",
    "object_prompt": "white cup", "required_geometry": ["ring_center"]}

``usable`` and ``warning`` both return the center of an accepted fit.
``warning`` can signal an ambiguous object match. Before using
the coordinates, check that the highlighted object in the overlay matches the
full ``query``. If the match is wrong or unclear, discard the coordinates and
locate the target again.

If the tool lacks enough evidence to measure the rim, it returns
``insufficient_evidence`` with a reason and omits the coordinates.

Use the Tools in a Simulator
----------------------------

LIBERO
~~~~~~

Complete the simulator, model checkpoint, and planner setup in
:doc:`../simulators/libero` first.

LIBERO uses its own ``back_project`` and ``segment`` by default. Use
``--rgbd-tools`` to switch to the RGB-D toolkit versions:

.. code-block:: bash

   rpent --robot libero --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --rgbd-tools \
     --output-dir /tmp/rpent-libero-rgbd

Use ``--geometry`` to enable all three tools, including the experimental
geometry tool. Start the Molmo service as described in **Configure Molmo** in
:doc:`../guides/flash` and pass its address with ``--molmo-endpoint``:

.. code-block:: bash

   rpent --robot libero --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --geometry \
     --molmo-endpoint http://127.0.0.1:20703 \
     --output-dir /tmp/rpent-libero-geometry

With ``--planner api``, use a model that accepts images. Startup rejects
``--no-images`` with ``--geometry`` because the planner needs the overlay.

The toolkit versions of ``back_project`` and ``segment`` support both
``agentview`` and ``wrist``. Geometry uses only the primary ``agentview`` camera.

LIBERO starts SAM3 locally by default. To connect an existing service, pass
``--sam3-endpoint``. For geometry, the external service must support returning
candidate masks.

Saved masks, overlays, and measurement records are under the run directory
set by ``--output-dir``. See :ref:`run-output-files`.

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

   To filter ``back_project`` samples by height, supply the world up direction
   (``up_direction``). When ``geometry`` measures the object described in ``query``,
   the observation adapter must supply both ``up_direction`` and the camera pose
   (``camera_to_world``).

   Before registering tools with the platform's ``toolkit``, prepare the observation
   adapter ``observations``, the current session's state object ``state`` (an
   ``EnvState`` instance), and an initialized segmentation client ``segmenter``.

   The example below registers ``back_project`` and ``segment`` when the platform
   initializes its ``toolkit``, so the planner can call them during a task. To
   register only these two tools, set ``grounder = None``. To also enable
   ``geometry``, provide a ``grounder`` that selects points on the original image.
   To restrict geometry to the platform's primary camera, replace the
   ``primary_camera`` value below with that camera's name.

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

          # A custom segmenter needs segment() and segment_candidates()
          # (sam3.segment_candidates over RPC, listed in sam3.capabilities for external SAM3).
          geometry = GeometryTool(
              observations=observations, state=state, segmenter=segmenter,
              grounder=grounder, check_cancelled=toolkit.raise_if_cancelled,
              primary_camera=None,
          )
          toolkit.add_tool(geometry.geometry)

   ``geometry`` caches measurement results for the current observation step. If
   you reuse the same geometry tool instance across episodes and step numbers
   restart, call ``geometry.reset_cache()`` at the start of each new episode to
   clear the cache.
