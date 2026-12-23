Skim
============

`代码 <https://github.com/Code-Hit-ai/RPent-public/tree/feat/skim-core/rpent/planner/context/skim>`__ · LIBERO 适配（计划中） · :ref:`skim-quick-start`

.. note::

   当前版本提供阈值配置、特征提取和评分函数。下文预览完整用法。LIBERO 适配、经验筛选和 Codex 接入将在后续版本中提供，当前版本尚不能运行示例中的 Skim 命令。

概述
------------

长程机器人任务中，相似的画面和重复的动作记录会不断累积。Skim 在每次模型请求前筛选历史图像、动作和文本，保留近期观测与关键执行反馈。

Skim 沿用 RPent 的提示词、工具和经验库。默认保留全部已读取的经验，并将识别出的完整经验放在提示词之后，便于复用缓存前缀。需要筛选经验时，可调低 ``--rho-memory``，按章节保留相关内容。

.. _skim-quick-start:

快速开始
------------

当前支持 LIBERO 的 Codex 账号模式。请先准备 LIBERO 资源并登录 Codex，使用默认上下文策略和直接工具调用模式，保持 ``CODEX_API_KEY`` 和 ``CODEX_BASE_URL`` 未设置。

安装
~~~~~~~~~~~~

.. code-block:: bash

   rpent-install install robot-libero infra-skim --venv .venv-libero-skim
   source .venv-libero-skim/bin/activate

运行
~~~~~~~~~~~~

以 LIBERO-Pro Object 任务 1、种子 0 为例。

.. code-block:: bash

   rpent --robot libero --planner codex --libero-type pro \
     --suite libero_object_task --task 1 --seed 0 \
     --rho-image 0.1 --rho-action 0.1 --rho-text 0.1 --rho-memory 1

图像、动作和文本阈值须同时指定，取值范围为 ``(0, 1]``。阈值越小，通常保留的历史越少。``0.1`` 表示累计分数占比，实际保留数量随任务变化。省略全部 Skim 参数即可运行官方基线。

查看结果
~~~~~~~~~~~~

在 ``transcript_*.json`` 的 ``stats.skim`` 中查看编码器预热耗时 ``warmup_s`` 和每次请求的筛选耗时 ``selection_s``。Token 用量以模型返回值为准。

参数详见 :doc:`cli`。
