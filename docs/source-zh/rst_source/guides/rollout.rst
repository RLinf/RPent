.. _rollout-guide:

在线 Rollout 仿真环境
=====================

RPent 的\ **在线 rollout 适配**\ 面向在线强化学习（RL）训练框架。与 ``rpent --robot`` 通过内置 CLI 规划器执行单次任务不同，在线 rollout 为支持的仿真环境提供进程内回合工具接口，内置场景复用、工具执行与环境原生成功判定，既可在本地通过 OpenAI 兼容规划器直接驱动，也可装入 `RLinf <https://github.com/RLinf/RLinf>`_ ``EnvServer`` 等外部环境服务。规划器配置与上下文压缩见 :ref:`rollout-planner`，接入新仿真环境见 :ref:`add-robot-rollout`。

在本地验证 LIBERO-PRO
---------------------

接入训练框架前，先在本机跑通一次 LIBERO-PRO 回合。主机需为配备 NVIDIA GPU 的 Linux 环境，并已按 :doc:`安装指南 <../get_started/installation>` 准备好 ``uv`` 与源码；本地验证无需 VLA 权重或 SAM3 服务。

1. 安装 LIBERO 并下载资产（安装脚本会自动匹配 Python 3.10–3.12）：

   .. code-block:: bash

      ./rpent-install.sh install robot-libero --venv .venv-libero
      source .venv-libero/bin/activate
      liberopro-download-assets --skip-existing

2. 在 Python 中开启一次测试回合并读取腕部相机（预期输出 ``2 1 False``，即 2 张初始图、1 张腕部图且回合未结束）：

   .. code-block:: bash

      LIBERO_TYPE=pro .venv-libero/bin/python - <<'PY'
      from rpent.components.env.scene import SceneCache
      from rpent.robots.base import get_robot_spec

      spec = get_robot_spec("libero")
      task = {"suite": "libero_goal", "task": 0, "seed": 1}
      cache = SceneCache()
      try:
          with spec.open_episode(task, cache=cache) as kit:
              opening = kit.initial_observation()
              view = kit.execute_tool("view_env", {"camera": "wrist"})
              print(len(opening.images), len(view.images), kit.completion_result() is not None)
      finally:
          cache.close()
      PY

.. dropdown:: 场景复用、GPU 选择与常用参数

   - **场景复用与故障隔离**：每个仿真进程维护一个共享场景缓存，相邻回合直接重置场景而不重建仿真器。遇到不确定动作时异常场景会自动丢弃；若缓存进入不健康状态，重启该仿真工作进程。
   - **GPU 选择与渲染画质**：启动前通过 ``CUDA_VISIBLE_DEVICES`` 指定 GPU（多卡主机运行 RoboLab 时须设为单个数字卡号）。LIBERO、MetaWorld、RoboTwin 和 RoboLab 默认使用 ``fast`` 渲染；需要高画质时设置 ``RPENT_RENDER_QUALITY=high`` 或传入 ``render_quality="high"``。
   - **常用回合参数**：传 ``sam3_endpoint`` 启用 ``segment`` 工具，传 ``image_size`` 或 ``native_image_size=True`` 控制图像分辨率，传 ``max_episode_steps`` 限制环境步数上限。

选择仿真环境与任务
------------------

以下 6 个内置仿真环境支持在线 rollout。按对应页面准备好资产与环境后，按机器人名称加载对应仿真环境，并在开启回合时传入匹配的 ``task`` 字典。

.. list-table::
   :header-rows: 1
   :widths: 20 16 64

   * - 仿真环境
     - ``robot``
     - ``task`` 示例
   * - :doc:`../simulators/libero`
     - ``libero``
     - ``{"suite": "libero_goal", "task": 0, "seed": 1}``
   * - :doc:`../simulators/robocasa`
     - ``robocasa``
     - ``{"task_name": "OpenDrawer", "seed": 1}``
   * - :doc:`../simulators/robotwin`
     - ``robotwin``
     - ``{"task_name": "beat_block_hammer", "task_config": "demo_randomized", "seed": 100000}``
   * - :doc:`../simulators/robodojo`
     - ``robodojo``
     - ``{"task_name": "put_bottles_into_dustbin", "layout": 0, "seed": 0}``
   * - :doc:`../simulators/robolab`
     - ``robolab``
     - ``{"task_name": "BananaInBowlTask", "seed": 0}``
   * - :doc:`../simulators/metaworld`
     - ``metaworld``
     - ``{"task_name": "reach-v3", "seed": 0}``

部分仿真环境需要额外的环境变量或任务参数（资源路径、``MUJOCO_GL=egl``、``OMNI_KIT_ACCEPT_EULA=Y`` 等），启动前请查看下方说明。

.. dropdown:: 各仿真环境补充配置

   - **LIBERO**：启动时用 ``LIBERO_TYPE`` 指定 ``standard``、``pro`` 或 ``plus``\ （切换需重启）；``plus`` 使用独立的 ``robot-libero_plus`` 环境。``task`` 与 ``seed`` 均从 0 编号。
   - **RoboCasa365**：导出 ``ROBOCASA_ASSETS_PATH``\ （无头 Linux 需加 ``MUJOCO_GL=egl``）。不同 ``seed`` 对应不同厨房布局，切换种子时会重建场景。
   - **RoboTwin**：主机上导出 ``ROBOTWIN_ASSETS_PATH``。``task_config`` 默认 ``demo_randomized``，可选 ``demo_clean``。
   - **RoboDojo（Isaac Sim）**：接受 Omniverse 许可协议后导出 ``OMNI_KIT_ACCEPT_EULA=Y``\ （不能写 ``YES``）。``layout``、``seed`` 默认 ``0``，``env_cfg_type`` 默认 ``arx_x5``\ （可选 ``aloha``），``random`` 默认 ``false``\ （为 ``true`` 时 ``seed >= 10000`` 会排除前 20 个评测布局）。首次加载可能超过 120 秒，请调大客户端超时。
   - **RoboLab（Isaac Sim）**：进程内直接运行 Isaac Lab（无 ``--sim-python``）。激活 RLinf 的 RoboLab 仿真环境（勿用 ``.venv-robolab-policy``），执行 ``python -m pip install -e . scipy``，导出 ``OMNI_KIT_ACCEPT_EULA=Y``，并在多卡主机上将 ``CUDA_VISIBLE_DEVICES`` 设为单个数字卡号。``shoulder_camera`` 支持 ``over_shoulder_left_camera``\ （默认）、``over_shoulder_right_camera`` 或 ``random``；默认分辨率为 640 × 360。
   - **MetaWorld**：无头 Linux 导出 ``MUJOCO_GL=egl``\ （CPU 渲染用 ``osmesa``）。``mt1_seed``\ （默认 ``0``）选定 50 个初始状态，``seed``\ （``0``–``49``）选定其中之一；改用 ``task_index`` 时省略 ``seed``\ （两者共存时 ``seed`` 优先）。

接入训练框架
------------

激活训练进程所用的 Python 环境（Python 3.10–3.12），在仓库根目录安装轻量核心包：

.. code-block:: bash

   python -m pip install -e .

在核心包之外额外安装 ``openai`` 后，可通过 RPent 的流式 OpenAI 兼容规划器（见 :ref:`rollout-planner`）直连 vLLM、SGLang 或 RL 训练框架的 ``SessionServer``：由规划器发起流式 Chat Completions 请求、在修改仿真状态前批量校验工具调用、自动压缩长上下文以保持前缀缓存命中，并在故障时区分破坏仿真场景的错误与外部服务异常。

任务成功仅以仿真环境原生判定为准；模型只返回文本而不调用工具时，回合结束且不计为成功。完整 Python 接入示例与上下文压缩见 :ref:`rollout-planner`，接入新仿真环境见 :ref:`add-robot-rollout`。
