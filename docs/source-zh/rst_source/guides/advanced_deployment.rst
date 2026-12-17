远程服务与并行运行
===========================

以下示例使用 LIBERO、Pi0.5 VLA 和 SAM3。默认情况下，RPent 随每次运行启动并关闭这些服务和环境。服务分布在不同主机或需要跨任务复用时，可配置外部 endpoint。WAM worker 的部署见 :ref:`action-model-deployment`。

三个参数分别设置对应服务的 endpoint：LIBERO 环境用 ``--env-endpoint``，所选动作模型用 ``--am-endpoint``，SAM3 用 ``--sam3-endpoint``。每个都取 ``[protocol://]HOST:PORT``，省略 protocol 时默认 HTTP，也可用 ``socket://`` 改走 socket RPC。

Dashboard Session 不支持 ``--env-endpoint``，因为每个 TaskRun 都需要使用新的环境服务；Dashboard 模式仍可使用 ``--am-endpoint`` 和 ``--sam3-endpoint``。

.. _remote-libero-environment:

LIBERO 环境服务
---------------

一个环境服务固定对应一组 suite、task、seed 和最大 episode 步数，这些参数必须与 RPent 客户端完全一致。在环境主机上安装 ``sim-libero`` 并启动服务：

.. code-block:: bash

   ./rpent-install.sh install sim-libero --venv .venv-sim-libero
   source .venv-sim-libero/bin/activate
   export LIBERO_TYPE=pro
   python -m components.sim.libero.env_server \
     --suite libero_object_swap --task 2 --seed 0 \
     --max-episode-steps 10000 \
     --cuda-device 0 \
     --transport http --host 0.0.0.0 --port ENV_PORT

环境服务与任务绑定。需要修改上述任一参数时，请先停止旧服务再重新启动。

Pi0.5 VLA 服务
--------------

在 VLA 主机上把模型服务装进独立的环境，再设置 checkpoint 路径并启动 HTTP 服务：

.. code-block:: bash

   ./rpent-install.sh install model-openpi infra-rlinf --venv .venv-openpi
   source .venv-openpi/bin/activate
   export PI05_CHECKPOINT_PATH=/path/to/rlinf-pi05-libero-130-fullshot-sft
   python -m components.models.openpi.server \
     --embodiment libero \
     --cuda-device 0 \
     --transport http --host 0.0.0.0 --port VLA_PORT

VLA 服务只加载一次模型，可以由多个 RPent 运行复用。

.. _apxinf-vla-service-optional:

APXInf VLA 服务（可选）
------------------------------

APXInf 适配器可以替代 Pi0.5 服务。在已安装 RPent 的环境中，按照 `APXinf-robo 安装说明 <https://github.com/RLinf/APXinf-robo#build-apxinf-robo>`_ 安装推理依赖。上游安装说明中的 ``libero`` 和 ``serve`` extras 并非此 RPent RPC endpoint 的必需依赖。规划器和环境可以继续使用原有 LIBERO 安装及其 OpenPI 依赖。

准备兼容的 Pi0.5 LIBERO 模型权重、SentencePiece tokenizer 和归一化统计文件。

使用该环境的 Python 启动服务：

.. code-block:: bash

   python -m components.models.apxinf.server \
     --embodiment libero \
     --model-path /path/to/pi05-libero \
     --tokenizer-path /path/to/tokenizer.model \
     --norm-stats-path /path/to/norm_stats.json \
     --precision bf16 \
     --transport http --host 127.0.0.1 --port 8220

在 LIBERO 命令中增加 ``--am-endpoint http://127.0.0.1:8220``。跨主机访问时，将服务绑定到可访问的网络接口，并使用服务端地址。用完后需自行停止这个外部服务；省略 endpoint 会启动 OpenPI。
APXInf-robo 原生的 OpenPI WebSocket 服务不是 RPent RPC endpoint，请使用上述适配器。

适配器仅支持 eval 模式，模型配置如下：

- ``libero``：两个视角、五次流匹配迭代、十步动作预测；返回前五步动作，使用环境单位和 float32 类型。
- ``dual_franka``：采用本体坐标系增量 TCP rot6d 的模型，输入三个视角；返回 20 步绝对位姿动作，每步 20 维。
- ``yam``：采用关节增量模型，输入三个视角；返回 30 步绝对 qpos14 动作，YAM 工具每次执行五步。

修改 ``--embodiment`` 时，需选择匹配的 APXInf-robo 预设、模型权重和统计文件。双臂 Franka 和 YAM 仍处于实验阶段，权重导出、数值一致性和真机执行尚需验证。适配器需要 APXInf 兼容的权重，不会转换原始 RLinf ``actor/model_state_dict/full_weights.pt``；目前不支持单臂 ``franka``。

SAM3 服务
---------

在 SAM3 主机上安装 ``model-sam3``，设置本地 checkpoint 路径并启动 HTTP 服务：

.. code-block:: bash

   ./rpent-install.sh install model-sam3 --venv .venv-sam3
   source .venv-sam3/bin/activate
   export SAM3_CHECKPOINT_PATH=/path/to/sam3/sam3.pt
   python -m components.models.sam3.server \
     --cuda-device 0 \
     --transport http --host 0.0.0.0 --port SAM3_PORT

SAM3 服务只加载一次模型，可以由多个 RPent 运行复用。

Fast Perception 服务
--------------------

Fast Perception 服务组合了 FastSAM-x 区域分割与 SigLIP2 类别匹配，只加载一次模型即可供多个并发任务复用。在服务主机上安装 ``model-fast_perception``，用 ``RPENT_FASTSAM_CHECKPOINT`` 和 ``RPENT_SIGLIP2_CHECKPOINT``\ （或 ``--detector-checkpoint``、``--matcher-checkpoint``）指定本地模型权重路径，然后启动 HTTP 服务：

.. code-block:: bash

   ./rpent-install.sh install model-fast_perception --venv .venv-fast-perception
   source .venv-fast-perception/bin/activate
   export RPENT_FASTSAM_CHECKPOINT=/path/to/FastSAM-x.pt
   export RPENT_SIGLIP2_CHECKPOINT=/path/to/siglip2-base-patch16-224
   python -m components.models.fast_perception.server \
     --cuda-device 0 \
     --transport http --host 0.0.0.0 --port 8120

服务同时支持 HTTP 和 socket RPC。如需自定义候选物体类别，传入 ``--categories``\ （逗号分隔，必须包含 ``unknown``）。

.. _remote-connect-rpent:

连接 RPent
----------

在运行 RPent 的机器上，通过三个 endpoint 参数连接上述服务。suite、task、seed 和最大 episode 步数必须与环境服务的启动参数保持一致：

.. code-block:: bash

   rpent \
     --robot libero \
     --suite libero_object_swap --task 2 --seed 0 \
     --libero-type pro --max-episode-steps 10000 \
     --env-endpoint http://ENV_HOST:ENV_PORT \
     --am-endpoint http://VLA_HOST:VLA_PORT \
     --sam3-endpoint http://SAM3_HOST:SAM3_PORT \
     --planner claude_code --model claude-opus-4-8

请将各 ``*_HOST`` 替换为运行对应服务的机器地址，并确保运行 RPent 的机器能访问该地址；将各 ``*_PORT`` 替换为启动服务时选择的空闲端口。三个 endpoint 参数可以分别省略，某项未指定时，RPent 会在当前机器上启动对应服务并自动选择空闲端口。三个服务省略 protocol 时都默认使用 HTTP，也都可以通过 ``socket://HOST:PORT`` 改用 socket RPC。

自定义 RLinf 源码
-----------------

环境服务和 VLA 服务需要导入 ``rlinf``。手动启动时如果使用开发中的 RLinf 源码而非已安装的包，请先把 ``PYTHONPATH`` 指向该源码目录：

.. code-block:: bash

   export PYTHONPATH=/path/to/rlinf:$PYTHONPATH

由 RPent 自动拉起的 server 无需手动设置：RLinf 源码路径从 ``RPENT_RLINF_ROOT`` （或 ``RLINF_REPO_PATH`` ）解析，默认回退到 RPent 仓库旁边的 ``rlinf`` 目录。解析出的路径不存在也无妨：Python 会忽略无效的 ``PYTHONPATH`` 条目，server 将导入已安装的 ``rlinf`` 包。

.. _libero-parallel-eval:

并行评测
--------

以下以使用 Pi0.5 VLA 和 SAM3 的 LIBERO 评测为例说明如何进行并行评测。其他机器人或评测配置可能使用不同的服务和 endpoint。

要对同一个 LIBERO 任务并行运行多次评测，先按照上文的说明各启动一个 Pi0.5 VLA 服务和一个 SAM3 服务。等待两个服务输出 ``RPC server listening on ...`` 后，为每个并发的 ``rpent`` 进程传入相同的 endpoint： ``http://VLA_HOST:VLA_PORT`` 和 ``http://SAM3_HOST:SAM3_PORT``，其中各占位符替换为对应服务的主机地址和端口。

如果服务与 RPent 在同一台机器上，host 可以使用 ``127.0.0.1``。这样所有进程会共同访问同一组 VLA 和 SAM3 服务。省略 ``--env-endpoint``，则每个进程会单独启动自己的 ``env_server``，评测环境彼此独立； VLA 和 SAM3 模型只需加载一次，无需为每次评测重复启动。

.. code-block:: bash

   pids=()

   for i in $(seq 1 10); do
     rpent --robot libero --libero-type pro \
       --suite libero_object_swap --task 2 --seed 0 \
       --planner claude_code --model claude-opus-4-8 \
       --am-endpoint http://VLA_HOST:VLA_PORT \
       --sam3-endpoint http://SAM3_HOST:SAM3_PORT \
       --output-dir logs/parallel_object_swap_t2_s0/run_$i &
     pids+=($!)
   done

   wait "${pids[@]}"

.. note::

   通过 SSH 运行长时间评测时，请在 ``nohup`` 或 ``tmux`` / ``screen`` 会话中启动共享服务；直接使用 ``&`` 时，SSH shell 退出可能会结束服务。

远程访问 Dashboard
----------------------

在服务器上启动 Dashboard，并指定端口：

.. code-block:: bash

   rpent --robot libero --dashboard --dashboard-port 8000 \
     --planner claude_code --model claude-opus-4-8

在本机另一个终端建立端口转发，将 ``USER@HOST`` 替换为服务器登录地址：

.. code-block:: bash

   ssh -N -L 8000:127.0.0.1:8000 USER@HOST

在本机浏览器打开 ``http://127.0.0.1:8000``。保持 SSH 连接和服务器上的 RPent 进程运行；任务操作见 :doc:`dashboard`。

用 Code as Policy 模式连接远程服务
----------------------------------

Code as Policy 模式在 RPent 主机上执行 Python 代码。先在这台主机上配置 :ref:`Code as Policy 沙箱 <code-as-policy-sandbox>`\ ，再给 :ref:`remote-connect-rpent` 中的客户端命令或上文的 Dashboard 启动命令加上 ``--policy-mode code``\ （使用 ``api`` 或 ``codex`` 规划器时还可同时追加 ``--context-strategy reconstructed_history``\ ，详见 :ref:`code-as-policy-stateless`\ ）。

使用 Dashboard 时，Code as Policy 模式仍使用本地环境服务（仅 ``--am-endpoint`` 和 ``--sam3-endpoint`` 可指向远程）；需要连接远程 ``--env-endpoint`` 时请使用 CLI。

要跳过动作模型：

1. 在环境主机上运行 ``libero-download-assets --skip-existing`` 下载标准 LIBERO 仿真资源，参考 :ref:`remote-libero-environment` 一节，设置服务端环境变量 ``LIBERO_TYPE=standard``\ （对应客户端 ``--libero-type standard``\ ）并传入 ``--suite libero_object --task 0 --seed 0 --max-episode-steps 10000`` 启动环境服务。
2. 感知仍使用 SAM3：保留 ``--sam3-endpoint`` 可复用远程服务，也可在 RPent 主机上 :ref:`配置 SAM3 <libero-sam3>`\ 。
3. 客户端沿用相同的 suite、task、seed 和最大 episode 步数，传入 ``--libero-type standard --policy-mode code --no-am``\ ，并省略 ``--am-endpoint``\ 。

连接远程环境与 SAM3 服务的客户端命令示例：

.. code-block:: bash

   rpent --robot libero --libero-type standard \
     --suite libero_object --task 0 --seed 0 \
     --max-episode-steps 10000 \
     --env-endpoint http://ENV_HOST:ENV_PORT \
     --sam3-endpoint http://SAM3_HOST:SAM3_PORT \
     --planner codex --reasoning-effort low \
     --policy-mode code --no-am
