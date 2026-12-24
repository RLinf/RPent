Skim
============

`代码 <https://github.com/Code-Hit-ai/RPent-public/tree/feat/skim/rpent/planner/context/skim>`__ · `LIBERO 适配 <https://github.com/Code-Hit-ai/RPent-public/blob/feat/skim/robots/libero/context.py>`__ · :ref:`skim-quick-start`

概述
------------

长程机器人任务中，相似的画面和重复的动作记录会不断累积。Skim 在每次模型请求前筛选历史图像、动作和文本，保留近期观测与关键执行反馈。

Skim 沿用 RPent 的提示词、工具和经验库。默认保留全部已读取的经验，并将识别出的完整经验放在提示词之后，便于复用缓存前缀。需要筛选经验时，可调低 ``--rho-memory``，按章节保留相关内容。

.. _skim-quick-start:

快速开始
------------

当前支持 LIBERO、RoboCasa、Dual-Franka 和 YAM 的 Codex 账号模式。请先准备 LIBERO 资源并登录 Codex，使用默认上下文策略和直接工具调用模式，保持 ``CODEX_API_KEY`` 和 ``CODEX_BASE_URL`` 未设置。

安装
~~~~~~~~~~~~

.. code-block:: bash

   rpent-install install robot-libero infra-skim --venv .venv-libero-skim
   source .venv-libero-skim/bin/activate

运行
~~~~~~~~~~~~

以 LIBERO-PRO Object 任务 1、种子 0 为例。

.. code-block:: bash

   rpent --robot libero --planner codex --libero-type pro \
     --suite libero_object_task --task 1 --seed 0 \
     --rho-image 0.1 --rho-action 0.1 --rho-text 0.1 --rho-memory 1

图像、动作和文本阈值须同时指定，取值范围为 ``(0, 1]``。阈值越小，通常保留的历史越少。``0.1`` 表示累计分数占比，实际保留数量随任务变化。省略全部 Skim 参数即可运行官方基线。

查看结果
~~~~~~~~~~~~

在 ``transcript_*.json`` 的 ``stats.skim`` 中查看编码器预热耗时 ``warmup_s`` 和每次请求的筛选耗时 ``selection_s``。Token 用量以模型返回值为准。

参数详见 :doc:`cli`。

动态阈值与训练
--------------

LIBERO 和 RoboCasa 支持加载本地策略权重。Dual-Franka 和 YAM 只支持固定阈值。YAM 观测通过 ``image_block_order`` 记录实际返回的相机顺序，避免某路图片缺失时错配。

以下命令生成未训练的策略，供验证推理流程使用。将 JSON 保存为权重同目录下的 ``skim.json``，把前面示例的各项阈值参数替换为 ``--skim-config skim.json``。

.. code-block:: bash

   python -m rpent.planner.context.skim.rl.policy --output actor.pt --fixed-memory

.. code-block:: json

   {"rho_image": 0.2, "rho_text": 0.1, "rho_action": 0.1, "rho_memory": 1,
    "policy_checkpoint": "actor.pt", "sample": false, "seed": 0}

配置中的阈值用于初始化首次观测，随后由策略逐轮决定。连续重试相同请求会复用上次决策。示例策略始终保留全部经验。在线代理会拒绝依赖原生 VLA 任务计时和累计成本的权重。

训练自适应 SAC 时，采集配置设为 ``"sample": true``。将运行记录路径换成实际路径，并为每次实验指定唯一编号。导出时检查环境结果、用量与耗时。示例以 100,000 个 token 为成本基准，执行一次更新并导出新权重。正式训练应使用多条完整轨迹。依赖额外任务阶段特征的旧权重不兼容。

.. code-block:: bash

   python -m rpent.planner.context.skim.rl.trajectory --transcript transcript_demo.json --episode-id demo --output episode.json

.. code-block:: python

   import json
   from pathlib import Path

   from rpent.planner.context.skim.rl.policy import MLPController
   from rpent.planner.context.skim.rl.returns import CostRewardConfig
   from rpent.planner.context.skim.rl.sac import SACTrainer

   trainer = SACTrainer(MLPController(Path("actor.pt")))
   trainer.add(json.loads(Path("episode.json").read_text()), CostRewardConfig(100000))
   trainer.update()
   trainer.export(Path("next.pt"))
