Read Text with OCR
==================

Use ``read_text_ocr`` to read printed labels and display digits from recorded LIBERO camera images. Tesseract runs locally and returns text, confidence scores, and word boxes.

Enable OCR
----------

Complete the :doc:`LIBERO setup <../simulators/libero>` and configure a :doc:`planner <../guides/configure_planner>`. On the host running RPent, install Tesseract and the language pack you need. For Debian or Ubuntu, install the English pack and check that ``eng`` appears in the list:

.. code-block:: bash

   sudo apt install tesseract-ocr tesseract-ocr-eng
   tesseract --list-langs

Run a LIBERO task with OCR available to the planner:

.. code-block:: bash

   rpent --robot libero --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --model claude-opus-4-8 --ocr

With ``--ocr``, the default language is ``eng``. To switch languages, install the corresponding pack and add its code, for example ``--ocr-language chi_sim`` for Simplified Chinese. Keep ``--ocr`` in the command. If Tesseract or the selected language pack is unavailable, RPent stops at startup with a configuration error. Check ``tesseract --list-langs`` in the same environment before retrying.

An enabled run lists ``read_text_ocr`` among the planner's tools. When the planner calls it, look for the call in ``transcript_*.json`` in the :ref:`run directory <run-output-files>`. Enabling OCR makes the tool available; whether it is called depends on the task.

Read a Frame or Region
----------------------

The planner uses ``view_env_state`` to inspect the camera image and find its recorded step. When the planner calls ``read_text_ocr``, the tool reads the high-resolution RGB image for that camera and step if available, or the standard RGB image from the same step otherwise. The tool reads recorded images without advancing the simulation or capturing a new observation.

For example, to read a line in a 1024 × 1024 full-frame preview of ``agentview`` at step 0, the planner can send these arguments:

.. code-block:: json

   {"camera": "agentview", "step": 0, "layout": "line",
    "region": {"image_shape": [1024, 1024], "box_rc": [96, 128, 240, 544]}}

Use the height and width of the inspected image in ``image_shape``: the native dimensions for the original image, or the preview dimensions for a full-frame resize with the same aspect ratio. Use ``[top, left, bottom, right]`` for ``box_rc``, in pixels, excluding the bottom and right edges. The tool converts the region to original-image coordinates by rounding top and left down and bottom and right up. Both the returned crop (``source_box_rc``) and each word's ``box_rc`` use original full-frame coordinates.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Parameter or field
     - Meaning
   * - ``camera``
     - Required on LIBERO: ``agentview`` or ``wrist``.
   * - ``step``
     - Defaults to ``-1`` for the latest recorded step. Pass a non-negative integer for a specific step.
   * - ``region``
     - Optional rectangle on the full frame or a same-aspect-ratio preview. Omit it to read the whole frame.
   * - ``layout``
     - ``block`` (default) for a compact block, ``line`` for a single row, or ``sparse`` for scattered text.
   * - ``status``
     - ``read`` returns the recognized ``text`` and ``words`` with confidence scores and boxes. ``no_text`` returns an empty result when no words qualify. Both include the resolved ``camera``, ``step``, original ``image_shape``, and ``source_box_rc``. ``error`` gives the reason in the ``error`` field.

.. dropdown:: Tuning and Limits

   - ``upscale`` is an integer from 1 to 4 (default 2). After enlargement, the crop must fit within 2048 × 2048 pixels. Reduce ``upscale`` or use a smaller region if needed.
   - ``min_confidence`` is the minimum word confidence, from 0 to 1 (default 0.5).
   - The tool returns at most 64 words and 1500 characters. If ``truncated`` is ``true``, read smaller regions. Check ambiguous text against the original image.
