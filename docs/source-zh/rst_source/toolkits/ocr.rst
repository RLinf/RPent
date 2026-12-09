识别标签和显示屏文字
====================

用 ``read_text_ocr`` 读取 LIBERO 记录画面中的印刷标签和显示屏数字。工具在本机识别 RGB 图像，不依赖 RGB-D 工具包。

启用文字识别
------------

先按 :doc:`LIBERO 指南 <../simulators/libero>` 配好仿真器、模型权重和规划器。在运行 RPent 的主机上安装 Tesseract 和语言数据。以 Debian 或 Ubuntu 为例：

.. code-block:: bash

   sudo apt install tesseract-ocr tesseract-ocr-eng
   tesseract --list-langs

确认列表中有 ``eng``，然后启动支持文字识别的 LIBERO：

.. code-block:: bash

   rpent --robot libero --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --model claude-opus-4-8 --ocr

默认识别英文。其他语言装好数据后，可用 ``--ocr-language`` 指定。若程序或所选语言数据无法加载，RPent 会记录警告，本次运行不向规划器提供文字识别工具。

框选要识别的文字
----------------

用 ``view_env_state`` 查看 ``agentview`` 或 ``wrist`` 的图像与步号。工具优先读取该步的高清 RGB 图；没有高清图则读取该步的普通相机图。在完整相机图上框选，也可以先等比例缩放再框选。不要在策略图像或已经裁过的图上选框。

例如：假设第 0 步有一张 1024 × 1024 的合成 ``agentview_high.png`` 预览图，示例标签位于下列坐标。这是用于说明参数的示例框，不是基准测试保存的画面。可以将这段请求粘贴到规划器，并替换为实际查看的图像及选框。

.. code-block:: text

   请把第 0 步记录的 agentview 图像作为视觉依据，用下列参数调用
   read_text_ocr 阅读印刷标签。报告识别文字和置信度；如果没有文字通过筛选，
   请如实说明，不要猜测。

.. code-block:: json

   {"camera": "agentview", "step": 0, "layout": "line",
    "region": {"image_shape": [1024, 1024], "box_rc": [96, 128, 240, 544]}}

把 ``image_shape`` 换成框选时用的图像高度和宽度。选框依次给出上、左、下、右四条边，不含下边界和右边界。预览图的坐标会换算到原图：上、左边界向下取整，下、右边界向上取整。返回的词框均以完整原图为准。

.. dropdown:: 参数与返回结果

   - ``camera`` 为必填项。用 ``step=-1`` 选择最新一帧。
   - 省略 ``region`` 就读取整帧。 ``layout`` 默认用 ``block`` 识别一块文字；单行用 ``line`` 模式。分散的标签用 ``sparse`` 模式。
   - ``upscale`` 是 1 到 4 的整数，默认放大 2 倍。处理图像的每条边最多 2048 像素，超出时缩小选框或调低倍数。
   - ``min_confidence`` 是词置信度下限，取值 0 到 1，默认 0.5。
   - ``read`` 表示读到文字并返回词框， ``no_text`` 表示没有词通过筛选。两者都返回相机名、解析后的步号、原图尺寸和实际选框。 ``error`` 会给出失败原因。
   - 一次最多保留 64 个词、1500 个字符。若 ``truncated`` 为真，请缩小选框再读剩余部分。

识别不全或读数含糊时，先对照原图核查。
