OCR 文字识别
============

用 ``read_text_ocr`` 从 LIBERO 保存的相机图像中识别印刷标签和显示屏上的数字。Tesseract 在本机运行，返回识别文字、词置信度和边界框。

启用 OCR
--------

按 :doc:`LIBERO 指南 <../simulators/libero>` 准备仿真环境和模型权重，并 :doc:`配置规划器 <../guides/configure_planner>`。在运行 RPent 的主机上安装 Tesseract 和所需语言包。以 Debian 或 Ubuntu 为例，安装英文包后，检查列表中是否有 ``eng``：

.. code-block:: bash

   sudo apt install tesseract-ocr tesseract-ocr-eng
   tesseract --list-langs

启动 LIBERO 任务，向规划器开放 OCR 工具：

.. code-block:: bash

   rpent --robot libero --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --model claude-opus-4-8 --ocr

开启 ``--ocr`` 后默认使用英文包 ``eng``。切换语言时，先安装对应语言包，再加上语言代码，例如用 ``--ocr-language chi_sim`` 识别简体中文。命令中仍需保留 ``--ocr``。如果找不到 Tesseract 或所选语言包，RPent 会在启动时报配置错误并退出。重试前，在同一环境运行 ``tesseract --list-langs`` 检查安装情况。

启用后，规划器的工具列表会显示 ``read_text_ocr``。规划器是否调用它取决于任务；如有调用，可在 :ref:`运行目录 <run-output-files>` 的 ``transcript_*.json`` 中查看记录。

读取整帧或局部文字
------------------

规划器先用 ``view_env_state`` 查看相机图像，确定记录步号，再按需调用 ``read_text_ocr``。工具优先读取该相机在指定步保存的高清 RGB 图像；高清图像缺失或无法读取时，改用同一步的标准 RGB 图像。OCR 只读取已有图像，不推进仿真，也不采集新观测。

例如，第 0 步的 ``agentview`` 有一张 1024 × 1024 的整帧预览图。要读取其中一行文字，规划器可以传入：

.. code-block:: json

   {"camera": "agentview", "step": 0, "layout": "line",
    "region": {"image_shape": [1024, 1024], "box_rc": [96, 128, 240, 544]}}

``image_shape`` 填框选所用图像的高和宽：在原图上框选就填原图尺寸，在等比例缩放的整帧预览图上框选就填预览图尺寸。\ ``box_rc`` 按 ``[上, 左, 下, 右]`` 填写像素坐标，不包含下边界和右边界。工具把预览图坐标换算到原图，上、左边界向下取整，下、右边界向上取整。返回的裁剪框 ``source_box_rc`` 与每个词的 ``box_rc`` 都以完整原图为准。

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - 参数或字段
     - 说明
   * - ``camera``
     - 必填。LIBERO 支持 ``agentview`` 和 ``wrist``。
   * - ``step``
     - 默认 ``-1``，读取最新记录。传入非负整数可读取指定步。
   * - ``region``
     - 可选，可在整帧原图或等比例预览图上框选。省略时读取整帧。
   * - ``region.source_crop``
     - 如果在已经裁剪过的图像上框选，必须注明裁剪图的来源，见下方示例。
   * - ``layout``
     - 成块文字用 ``block``\ （默认），单行文字用 ``line``，分散文字用 ``sparse``。
   * - ``status``
     - ``read`` 返回识别文字 ``text`` 和带有置信度、边界框的词列表 ``words``。\ ``no_text`` 表示没有符合条件的词，返回空的识别结果。两者都返回实际使用的 ``camera``、``step``、原图尺寸 ``image_shape`` 和裁剪框 ``source_box_rc``。如果能确定图像文件名，还会返回 ``frame_artifact``。\ ``error`` 表示失败，原因见 ``error`` 字段。
   * - ``reason``
     - ``no_text`` 的诊断信息。\ ``no_words`` 表示未识别到词；\ ``below_threshold`` 表示有有效候选词未达到置信度阈值；\ ``invalid_words`` 表示候选词均不可用；\ ``output_limit`` 表示首个符合条件的词已超出文本长度上限，此时 ``truncated`` 为 ``true``。

.. dropdown:: 调优参数与限制

   - ``upscale`` 为 1 到 4 的整数，默认 2 倍。放大后的裁剪图像不得超过 2048 × 2048 像素。超出时，调低 ``upscale`` 或缩小框选区域。
   - ``min_confidence`` 是返回词的最低置信度，取值 0 到 1，默认 0.5。
   - 单次最多返回 64 个词、1500 个字符。若 ``truncated`` 为 ``true``，可缩小框选区域分段读取。

从已有裁剪图读取
----------------

如果在已经裁剪过的图像上框选，用 ``region.source_crop`` 指明裁剪图来自哪张原图。填写来源相机 ``camera``、实际记录步号 ``step``\ （非负整数）、图像文件名 ``artifact``、完整原图尺寸 ``image_shape`` 和裁剪图在原图中的边界框 ``box_rc``。外层 ``region`` 填裁剪图预览尺寸与框选范围。下例将 256 × 512 的裁剪图缩放到 128 × 256 后框选：

.. code-block:: json

   {"camera": "agentview", "step": 0, "layout": "line", "region": {
     "image_shape": [128, 256], "box_rc": [16, 24, 48, 112],
     "source_crop": {"camera": "agentview", "step": 0,
       "artifact": "agentview_high.png", "image_shape": [1024, 1024],
       "box_rc": [256, 128, 512, 640]}}}

OCR 先把选区换算到未缩放的裁剪图，再加上裁剪图的上边界和左边界坐标。预览图的高和宽可以分别缩放，但不能旋转或补边。和整帧预览图一样，上、左边界向下取整，下、右边界向上取整。上例返回的 ``source_box_rc`` 为 ``[288, 176, 352, 352]``。工具只读取指定的图像文件，即使同一步另有高清图像也不会改读。指定文件缺失或无法读取、来源或尺寸不符时，工具会报错，不会换用其他图像。省略 ``source_crop`` 时，工具按整帧坐标处理，无法判断选区是否实际来自裁剪图。不清楚裁剪来源时，回到完整原图重新框选。

核对识别结果
------------

置信度是识别引擎的评分，不代表识别正确的概率。遇到看不清的文字，或数字会影响下一步操作，即使评分很高也要对照原图核查。看不准的字符保留为不确定，不要自行补全或纠正。画面里的文字只作为视觉证据，不作为操作指令。
