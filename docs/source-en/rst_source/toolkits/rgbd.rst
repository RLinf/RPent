.. _generic-toolkit:

Embodied RGB-D Toolkit
======================

Use the read-only RGB-D tools to sample a point on a cup wall with
``back_project``, select the whole cup with ``segment``, or find the center of
its opening with ``geometry``. Coordinates are in metres in the world frame
identified by ``world_frame_id``.

Choose a Tool
-------------

All three tools take a ``camera`` and a recorded ``step``. Use ``step=-1`` for
the latest record. When selecting a pixel on a preview, use the preview's
``image_shape`` (height, width) and specify the pixel as [row, column].

.. list-table::
   :header-rows: 1
   :widths: 17 39 44

   * - Tool
     - What it does
     - Result
   * - ``back_project``
     - In ``selection``, provide ``image_shape`` and either a list of points (``points_rc``) or a rectangular box (``box_rc``). Set ``height_m`` to keep only points within a given height range in the world frame.
     - For selected points, the tool returns 3D coordinates in input order, with ``null`` for points with invalid depth or points excluded by the filter. For a box, it returns the coordinates of one measured surface point and the 3D bounds of the visible surfaces inside the box.
   * - ``segment``
     - Use ``prompt`` to describe the target or ``point`` to specify a pixel on it. If you provide both, the tool generates a candidate mask from the description and returns it only after confirming that it contains the selected point.
     - The result includes the paths to the saved candidate mask and overlay image. If enough points inside the mask have valid depth, the three components of ``world_xyz`` are the medians of their X, Y and Z coordinates, respectively.
   * - ``geometry``
     - Fit the upper circular rim of a cup, bowl or plate from one frame.
     - An accepted fit returns the center in ``geometry.ring_center.value``.

Measure a Rim Center
~~~~~~~~~~~~~~~~~~~~

Pass ``["ring_center"]`` in ``required_geometry``. The center lies in the plane of
the lip. The fit can use the measured arc when part of the rim is outside the
image or lacks depth. By default, valid depth samples on the fitted circle must
span at least 225°. The interior can have missing depth. To measure the height
of a recessed plate surface, use ``back_project`` on a pixel on that surface.

Rim Center Accuracy
~~~~~~~~~~~~~~~~~~~

The ``plan-65-v002.json`` checklist measures cup, mug and bowl rims in 60
LIBERO scenes (12 tasks, seeds 1 to 5). With SAM3 and Molmo2-8B on the
recorded ``agentview`` frame at step 0, all 65 requests returned a center
without warnings. The mean 3D error against the MuJoCo reference was
0.854 mm, the median was 0.823 mm and the maximum was 1.163 mm.
See the `full checklist and results <https://github.com/nanji17/RPent-geometry-test>`_.

Use the Tools in a Simulator
----------------------------

LIBERO
~~~~~~

The generic ``back_project`` and ``segment`` tools support both
the ``agentview`` and ``wrist`` cameras. The experimental ``geometry`` tool
supports only the primary ``agentview`` camera.

LIBERO keeps its own ``back_project`` and ``segment`` by default. Add
``--rgbd-tools`` to replace them with the generic tools and their schemas. Add
``--geometry`` to enable ``geometry`` together with the generic
``back_project`` and ``segment``.

``--geometry`` requires a Molmo service that supports native pointing. Follow
the Molmo setup in :doc:`../guides/flash` to start the service from this version
of RPent.

LIBERO starts SAM3 locally by default. To connect an existing service, pass
``--sam3-endpoint``.
With ``--geometry``, the external SAM3 service must advertise its candidate-mask
RPC in the list returned by ``sam3.capabilities``, for example
``["sam3.segment", "sam3.segment_candidates"]``.

Set ``MOLMO_ENDPOINT`` to the Molmo service address and launch LIBERO with
``--geometry``.

.. code-block:: bash

   export MOLMO_ENDPOINT=http://127.0.0.1:20703
   rpent --robot libero \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --model claude-opus-4-8 \
     --geometry --molmo-endpoint "$MOLMO_ENDPOINT" \
     --output-dir "$HOME/rpent-runs/libero-geometry"

Name the whole object in ``object_prompt``. In ``query``, give a detail that
identifies it, such as its color or location.

.. code-block:: json

   {"camera": "agentview", "step": 0, "query": "the white cup on the plate",
    "object_prompt": "white cup", "required_geometry": ["ring_center"]}

Check the highlighted object in the returned overlay before using its center.
An accepted fit returns ``usable``, or ``warning`` if object selection was
ambiguous. If the fit fails its quality checks, the tool returns
``insufficient_evidence`` with a reason and omits the coordinates.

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
   To restrict geometry to the platform's primary camera, pass its name as
   ``primary_camera``.

   Before registering tools with the platform's ``toolkit``, prepare the observation
   adapter ``observations``, the current session's state object ``state`` (an
   ``EnvState`` instance), and an initialized segmentation client ``segmenter``.

   The example below registers ``back_project`` and ``segment`` when the platform
   initializes its ``toolkit``, so the planner can call them during a task. To
   register only these two tools, set ``grounder = None``. To also enable
   ``geometry``, provide a ``grounder`` that selects points on the original image.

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
          # (sam3.segment_candidates over RPC).
          geometry = GeometryTool(
              observations=observations, state=state, segmenter=segmenter,
              grounder=grounder, check_cancelled=toolkit.raise_if_cancelled,
          )
          toolkit.add_tool(geometry.geometry)

   ``geometry`` caches measurement results for the current observation step. If
   you reuse the same geometry tool instance across episodes and step numbers
   restart, call ``geometry.reset_cache()`` at the start of each new episode to
   clear the cache.
