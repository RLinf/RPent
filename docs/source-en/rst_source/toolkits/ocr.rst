Read Labels with OCR
====================

Use ``read_text_ocr`` to read printed labels and numeric displays in recorded LIBERO camera images. Recognition runs locally on RGB pixels and does not require the RGB-D toolkit.

Enable OCR
----------

Follow the :doc:`LIBERO setup <../simulators/libero>` for the simulator, model checkpoint, and planner. On the host running RPent, install Tesseract and its language data. On Debian or Ubuntu:

.. code-block:: bash

   sudo apt install tesseract-ocr tesseract-ocr-eng
   tesseract --list-langs

The list should include ``eng``. Launch LIBERO with OCR enabled:

.. code-block:: bash

   rpent --robot libero --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --model claude-opus-4-8 --ocr

OCR uses English by default. Select another installed Tesseract language with ``--ocr-language``. When the executable or configured data cannot load, RPent logs a warning and leaves OCR out of the planner's tools.

Select a Region
---------------

Use ``view_env_state`` to inspect the ``agentview`` or ``wrist`` image and find its recorded step. OCR uses the high-resolution RGB image for that step when available and the ordinary camera image otherwise. Draw the box on the full camera image or a resized preview at the same aspect ratio. Do not use the policy image or an already cropped preview.

For example, suppose a synthetic 1024 × 1024 ``agentview_high.png`` preview at step 0 shows a mock label at the coordinates below. This is an illustrative box, not a saved benchmark frame. Paste the request into the planner, then substitute the frame and box you actually inspected.

.. code-block:: text

   Use the recorded agentview image at step 0 as visual evidence. Call read_text_ocr
   with the arguments below to read the printed label. Report the text and confidence;
   if no text passes the filter, say so rather than guessing.

.. code-block:: json

   {"camera": "agentview", "step": 0, "layout": "line",
    "region": {"image_shape": [1024, 1024], "box_rc": [96, 128, 240, 544]}}

Replace ``image_shape`` with the height and width of the image you inspected. The box is ``[top, left, bottom, right]``; bottom and right are exclusive. Preview coordinates scale to the full-resolution image, rounding top and left down and bottom and right up. Results use native full-frame coordinates.

.. dropdown:: Inputs and results

   - ``camera`` is required. ``step=-1`` selects the newest recording.
   - Omit ``region`` to read the whole frame. Use ``layout`` set to ``block`` (default) for a compact block, ``line`` for one row, or ``sparse`` for scattered text.
   - ``upscale`` is an integer from 1 to 4 (default 2). Each processed edge must be at most 2048 pixels. Select a smaller box or reduce enlargement if needed.
   - ``min_confidence`` ranges from 0 to 1 (default 0.5).
   - ``read`` returns the transcription and word boxes; ``no_text`` means no words passed the filter. Both report the resolved camera and step, native image shape, and source box. ``error`` includes the cause of failure.
   - The response keeps up to 64 words and 1500 characters. When ``truncated`` is true, select a tighter box and read the rest in a separate call.

Check partial or ambiguous text against the recording before relying on it.
