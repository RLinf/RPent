远程服务与并行运行
===========================

以下示例使用 LIBERO、Pi0.5 VLA 和 SAM3。默认情况下，RPent 随每次运行启动并关闭这些服务和环境。服务分布在不同主机或需要跨任务复用时，可配置外部 endpoint。WAM worker 的部署见 :ref:`action-model-deployment`。

三个参数分别设置对应服务的 endpoint：LIBERO 环境用 ``--env-endpoint``，所选动作模型用 ``--am-endpoint``，SAM3 用 ``--sam3-endpoint``。每个都取 ``[protocol://]HOST:PORT``，省略 protocol 时默认 HTTP，也可用 ``socket://`` 改走 socket RPC。

Dashboard 会话不支持 ``--env-endpoint``，因为每个 TaskRun 都需要使用新的环境服务；Dashboard 模式仍可使用 ``--am-endpoint`` 和 ``--sam3-endpoint``。

LIBERO 环境服务
---------------

一个环境服务固定对应一组套件、task、seed 和最大 episode 步数，这些参数必须与 RPent 客户端完全一致。在环境主机上安装 ``sim-libero`` 并启动服务：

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

准备兼容的 Pi0.5 LIBERO checkpoint、SentencePiece tokenizer 和归一化统计文件。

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

修改 ``--embodiment`` 时，需选择匹配的 APXInf-robo 预设、checkpoint 和统计文件。双臂 Franka 和 YAM 仍处于实验阶段，权重导出、数值一致性和真机执行尚需验证。适配器需要 APXInf 兼容的权重，不会转换原始 RLinf ``actor/model_state_dict/full_weights.pt``；不支持单臂 ``franka``。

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

连接 RPent
----------

在运行 RPent 的机器上，通过三个 endpoint 参数连接上述服务。套件、task、seed 和最大 episode 步数必须与环境服务的启动参数保持一致：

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

.. _action-model-deployment:

动作模型部署与任务运行
----------------------

公共动作模型参数、GPU 选择及兼容别名统一见 :doc:`cli`。独立 worker 的 ``--help`` 列出其自身不带模型前缀的参数，例如 ``--config`` 和 ``--predict-future``。RoboTwin 上的 UniWAM 部署见 :doc:`../simulators/robotwin` 中的 :ref:`uniwam-backend`。

独立部署模型服务
~~~~~~~~~~~~~~~~

反复运行任务时，先用下面的命令启动一次 worker，再在每次 RPent 运行时通过 ``--am-endpoint`` 连接。RPent 退出后模型服务继续运行，使用结束后需单独停止。也可以使用后面的单次运行示例，让 RPent 自动启动和停止 worker。

先准备官方模型环境、checkpoint 和辅助文件，并在该模型环境中安装 RPent 运行时依赖（例如 ``uv pip install -e /path/to/RPent``，外部管理环境说明见 :doc:`../get_started/installation`）。``PYTHONPATH`` 只让 Python 找到源码，不会安装依赖。仿真环境保留在 RPent 环境中。

Cosmos Policy
^^^^^^^^^^^^^

在准备好的 Cosmos 源码目录启动 worker：

.. code-block:: bash

   PYTHONPATH=/path/to/RPent /path/to/cosmos/.venv/bin/python \
     -m components.models.cosmos_policy.server \
     --checkpoint /path/to/cosmos-libero --cuda-device 0 --port 8116

checkpoint 目录需包含 ``Cosmos-Policy-LIBERO-Predict2-2B.pt``、``libero_dataset_statistics.json`` 和 ``libero_t5_embeddings.pkl``；可用 ``--dataset-stats`` 和 ``--text-embeddings`` 覆盖辅助路径。默认执行 5 步动作去噪、seed 为 1，每次预测 16 个动作，不生成未来状态与价值。加上 ``--cached-instructions-only`` 会拒绝未缓存指令，否则由官方运行时实时编码。``--predict-future`` 可开启可选输出，RPent 规划阶段暂不使用。

Fast-WAM
^^^^^^^^

使用配置好的 Fast-WAM 环境启动。LIBERO worker 依赖 RLinf ``release/v0.4`` 的 Fast-WAM 支持及其 ``requirements/install.sh`` 锁定的 Fast-WAM 版本（已验证提交 ``45d8e1458921d83f8ad6cf9ce993d371208dabd0``），建议在 RLinf 仓库直接执行 ``bash requirements/install.sh embodied --model fastwam`` 配套安装，避免其他版本的 VAE 接口不兼容。RoboTwin 因三相机与 ``qpos14`` 接口尚未在 RLinf 策略中实现，继续走官方 Fast-WAM 推理路径。

.. code-block:: bash

   CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/path/to/RPent \
     /path/to/fast-wam/venv/bin/python \
     -m components.models.fast_wam.server \
     --platform libero --checkpoint /path/to/fast-wam-libero.pt \
     --config /path/to/worker.yaml --dataset-stats /path/to/dataset_stats.json \
     --port 8117

LIBERO 使用 RLinf 原生模型 YAML：RPent 自动注入 checkpoint 和统计文件路径，模型与 processor 配置通过 ``fastwam.config_dir``、``config_name`` 和 ``overrides`` 组合，须与 checkpoint 匹配；worker 会按加载结果上报可执行动作块长度。

.. dropdown:: Fast-WAM LIBERO Worker YAML 示例

   .. code-block:: yaml

      action_horizon: 32
      num_action_chunks: 10
      num_inference_steps: 20
      binarize_gripper: true
      seed: 1
      fastwam:
        config_dir: /path/to/FastWAM/configs
        config_name: sim_libero
        overrides: []

RoboTwin 需传入 ``--platform robotwin`` 以及对应的 checkpoint 和解析好的 YAML，配置需包含：

- ``model`` 与 ``processor`` 映射（``processor`` 取自官方配置的 ``data.train.processor``）；需支持未缓存指令时，在 ``model`` 中启用文本编码器。
- ``action_horizon``、``execute_steps``\ （须为正数且不超过 ``action_horizon``）、``video_size`` 与 ``concat``。
- 可选的 ``inference_options``\ （不可覆盖编码后的观测或 ``action_horizon``）。
- 固定三相机布局、合并后的状态/动作字段，且不启用 LIBERO 夹爪二值化。

Cosmos3
^^^^^^^

准备 Diffusers 组件格式的任务训练 checkpoint，并按 RLinf 的 ``Cosmos3 SGLang Evaluation`` 指南独立部署 SGLang。在支持 Cosmos3 SGLang 评测的 RLinf 源码与配套 SGLang 环境中启动 RPC worker：

.. code-block:: bash

   PYTHONPATH=/path/to/RPent:/path/to/RLinf /path/to/sglang-env/bin/python \
     -m components.models.cosmos3.server \
     --platform libero --checkpoint nvidia/cosmos3-nano-libero10-sdg-export-S2_s43 \
     --config /path/to/cosmos3.yaml \
     --sglang-endpoint http://127.0.0.1:30000 --port 8118

``--checkpoint`` 标识 SGLang 实际加载的模型；RPC worker 不加载权重，也不要求本机存有权重，但需要配置中引用的本地动作统计文件。``cosmos3.yaml`` 使用解析好的 RLinf 配置，不执行 Hydra ``defaults`` 组合。这些设置和归一化统计必须与 checkpoint 的训练配置一致。模型进程和 GPU 分配由 SGLang 管理；停止 RPent worker 不会停止 SGLang，RPent 的 ``--am-cuda-device`` 只配置本地 RPC worker 进程，不会改变外部服务使用的 GPU。

.. dropdown:: Cosmos3 LIBERO Worker YAML 示例

   按标准 Cosmos3 配置训练的 LIBERO rot6d checkpoint 可参考以下配置：

   .. code-block:: yaml

      env:
        eval:
          env_type: libero
      rollout:
        model:
          raw_action_dim: 10
          action_dim: 7
          action_normalization: quantile_rot
          action_stats_path: /path/to/libero_native_frame_wise_relative_rot6d.json
          num_action_chunks: 16
          action_mode: policy
          action_fps: 20.0
          fps: 20
          num_inference_steps: 30
          action_view_point: ego_view
          num_frames: 17
          size: 320x192
        sglang:
          seed: 1
          http_timeout_s: 600
          server:
            batching_max_size: 1

连接已有服务运行任务
~~~~~~~~~~~~~~~~~~~~

准备好平台资产和规划器凭据后，在 RPent 仿真环境中运行下面任一示例（前置配置见 :doc:`../simulators/libero`）：

.. code-block:: bash

   # 连接已在 8116 端口运行的 Cosmos worker
   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend cosmos-policy --am-endpoint http://127.0.0.1:8116 \
     --memory-profile local --planner api --model openai:gpt-5.5

   # 连接已在 8117 端口运行的 Fast-WAM worker
   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend fast-wam --am-endpoint http://127.0.0.1:8117 \
     --memory-profile local --planner api --model openai:gpt-5.5

   # 连接已在 8118 端口运行的 Cosmos3 RPC worker
   rpent --robot libero --suite libero_10 --task 0 \
     --am-backend cosmos3 --am-endpoint http://127.0.0.1:8118 \
     --memory-profile local --planner api --model openai:gpt-5.5

之后修改任务或套件即可继续复用兼容的 worker。模型路径和推理选项在部署服务时配置，无需在每次任务命令中重复填写。规划器模型可换成你已配置的供应商支持的模型。RoboTwin 的任务命令见 :doc:`../simulators/robotwin`。

由 RPent 在每次运行时启动服务
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

下面的示例会在每次运行时启动新的 worker，并在退出时停止它。模型环境和文件与独立部署相同；RPent 不会自动下载权重或安装模型依赖。将示例路径替换为实际部署路径：

.. code-block:: bash

   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend pi05 --am-checkpoint /path/to/pi05-libero \
     --am-python /path/to/pi05-env/bin/python \
     --planner api --model openai:gpt-5.5

   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend cosmos-policy --am-checkpoint /path/to/cosmos-libero \
     --am-python /path/to/cosmos/.venv/bin/python --am-root /path/to/cosmos \
     --memory-profile local --planner api --model openai:gpt-5.5

   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend fast-wam --am-checkpoint /path/to/fast-wam-libero.pt \
     --am-python /path/to/fast-wam/venv/bin/python \
     --fast-wam-config /path/to/worker.yaml \
     --fast-wam-dataset-stats /path/to/dataset_stats.json \
     --memory-profile local --planner api --model openai:gpt-5.5

``--am-endpoint`` 与 ``--am-checkpoint`` 互斥。Cosmos 需要 ``--am-root``，也可用 ``COSMOS_POLICY_PYTHON`` 和 ``COSMOS_POLICY_ROOT`` 分别提供 Python 路径和工作目录的默认值。Fast-WAM 必须同时提供 ``--fast-wam-config`` 和 ``--fast-wam-dataset-stats``。

Cosmos3 需要 ``--cosmos3-config`` 和 ``--cosmos3-sglang-endpoint``；该方式只启动 RPC worker，连接已经运行的 SGLang 服务。

自定义 RLinf 源码
-----------------

环境服务和 VLA 服务需要导入 ``rlinf``。手动启动时如果使用开发中的 RLinf 源码而非已安装的包，请先把 ``PYTHONPATH`` 指向该源码目录：

.. code-block:: bash

   export PYTHONPATH=/path/to/rlinf:$PYTHONPATH

由 RPent 自动拉起的服务端无需手动设置：RLinf 源码路径从 ``RPENT_RLINF_ROOT``\ （或 ``RLINF_REPO_PATH``\ ）解析，默认回退到 RPent 仓库旁边的 ``rlinf`` 目录。解析出的路径不存在也无妨：Python 会忽略无效的 ``PYTHONPATH`` 条目，服务端将导入已安装的 ``rlinf`` 包。

.. _libero-parallel-eval:

并行评测
--------

以下以使用 Pi0.5 VLA 和 SAM3 的 LIBERO 评测为例说明如何并行评测。其他机器人或评测配置可能使用不同的服务和 endpoint。

要对同一个 LIBERO 任务并行运行多次评测，先按照上文的说明各启动一个 Pi0.5 VLA 服务和一个 SAM3 服务。等待两个服务输出 ``RPC server listening on ...`` 后，为每个并发的 ``rpent`` 进程传入相同的 endpoint：``http://VLA_HOST:VLA_PORT`` 和 ``http://SAM3_HOST:SAM3_PORT``，其中各占位符替换为对应服务的主机地址和端口。

如果服务与 RPent 在同一台机器上，host 可以使用 ``127.0.0.1``。这样所有进程会共同访问同一组 VLA 和 SAM3 服务。省略 ``--env-endpoint``，则每个进程会单独启动自己的 ``env_server``，评测环境彼此独立；VLA 和 SAM3 模型只加载一次，无需为每次评测重复启动。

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
