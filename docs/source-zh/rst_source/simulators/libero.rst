LIBERO
============

.. figure:: https://raw.githubusercontent.com/Lifelong-Robot-Learning/LIBERO/master/images/fig1.png
   :alt: LIBERO 环境概览
   :width: 90%
   :align: center

   LIBERO 基准概览。图片来源：`LIBERO 项目 <https://libero-project.github.io/>`_。

使用 RPent 在 `LIBERO <https://libero-project.github.io/>`_ 中运行桌面操作任务，并复现 LIBERO-PRO 实验。仿真器基于 MuJoCo/robosuite，RPent 支持 ``standard``、``pro`` 和 ``plus`` 三种版本，默认动作模型为 Pi0.5。

.. _libero-overview:

概览
------------

先确认所需模型、任务与运行环境，再按后续步骤安装并运行。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型

      Pi0.5；Cosmos Policy、Cosmos3 和 Fast-WAM 支持 standard/Pro 评测。

   .. grid-item-card:: 规划器

      ``api``、``claude_code``、``codex``、``gemini_cli``、``opencode``；另见 :doc:`../guides/flash`。

   .. grid-item-card:: 任务

      物体、目标、空间、LIBERO-10

   .. grid-item-card:: 硬件

      Linux、NVIDIA GPU；Python 3.12；CUDA 与 EGL。

.. _libero-pro:

.. _libero-pro-core-suites:

任务
~~~~~~~~~~~~

下表完整列出 RPent 的四个 LIBERO-PRO 核心任务族及其全部扰动套件。

.. list-table::
   :header-rows: 1
   :widths: 15 20 65

   * - 任务族
     - 基础套件
     - 扰动套件
   * - 物体
     - ``libero_object``
     - ``libero_object_task``、``libero_object_swap``、
       ``libero_object_lan``、``libero_object_object``
   * - 目标
     - ``libero_goal``
     - ``libero_goal_task``、``libero_goal_swap``、
       ``libero_goal_lan``、``libero_goal_object``
   * - 空间
     - ``libero_spatial``
     - ``libero_spatial_task``、``libero_spatial_swap``、
       ``libero_spatial_lan``、``libero_spatial_object``
   * - LIBERO-10
     - ``libero_10``
     - ``libero_10_task``、``libero_10_swap``、``libero_10_lan``、
       ``libero_10_object``

.. _libero-observation-action:

观测与动作
~~~~~~~~~~~~

下表区分规划器使用的工具、模型输入及环境的成功判定。

.. list-table::
   :header-rows: 1

   * - 项目
     - 说明
   * - 观测
     - 相机 RGB／深度图像及末端、夹爪状态。Pi0.5 使用场景图像、腕部图像和机器人状态。
   * - 动作
     - 规划器调用 Pi0.5 工具，或 ``move_to``、``set_gripper`` 等动作原语，由工具执行环境动作。
   * - 奖励与成功判定
     - 任务成功以最终状态的顶层 ``terminated`` 为准。达到步数上限或规划器调用 ``finish`` 均不代表成功。
   * - 任务指令
     - 任务指令来自所选套件、任务及当前环境。

安装与资源准备
--------------

首次使用 LIBERO-PRO，请先完成 :doc:`../get_started/quickstart` 的安装、资源下载和模型配置。本页用于选择更多任务与复现实验。

``robot-libero`` 同时安装 standard LIBERO 与 LIBERO-PRO；LIBERO-plus 需要 ``robosuite<1.5``，请安装独立环境 ``robot-libero_plus``。运行时用 ``--libero-type`` 选择版本，并下载对应资源：

.. list-table::
   :header-rows: 1

   * - ``--libero-type``
     - 安装命令
     - 资源下载
   * - ``standard``
     - ``./rpent-install.sh install robot-libero --venv .venv-libero``
     - ``libero-download-assets --skip-existing``
   * - ``pro``
     - ``./rpent-install.sh install robot-libero --venv .venv-libero``
     - ``liberopro-download-assets --skip-existing``
   * - ``plus``
     - ``./rpent-install.sh install robot-libero_plus --venv .venv-libero-plus``
     - ``liberoplus-download-assets --skip-existing``

上述环境均已包含 Pi0.5（``rpent-openpi``）、SAM3 与 RLinf 运行时（``infra-rlinf``）。模型权重需按下文单独下载。

VLA 配置
--------

下载推荐的 SFT checkpoint `RLinf-Pi05-LIBERO-130-fullshot-SFT <https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT>`_，再将 ``PI05_CHECKPOINT_PATH`` 指向本地 checkpoint 目录：

.. code-block:: bash

   hf download RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT \
     --exclude optimizer.pt \
     --local-dir /path/to/rlinf-pi05-libero-130-fullshot-sft

   export PI05_CHECKPOINT_PATH=/path/to/rlinf-pi05-libero-130-fullshot-sft

.. _libero-sam3:

SAM3 配置
---------

常规的 ``rpent --robot libero`` 流程默认启用 SAM 3.0 分割。下方的 :ref:`R1 示例 <libero-r1>` 无需分割模型。运行常规流程时，从 `Hugging Face: facebook/sam3 <https://huggingface.co/facebook/sam3>`_ 或 `ModelScope: facebook/sam3 <https://modelscope.cn/models/facebook/sam3>`_ 下载 ``sam3.pt``，再通过 ``SAM3_CHECKPOINT_PATH`` 指定本地 checkpoint：

.. code-block:: bash

   # Hugging Face（需要先在模型页面申请访问权限）
   uv pip install "huggingface_hub>=0.34,<1.0"
   hf auth login
   hf download facebook/sam3 sam3.pt --local-dir /path/to/sam3

   # ModelScope（与上面的 Hugging Face 命令二选一）
   uv pip install modelscope
   modelscope download --model facebook/sam3 sam3.pt --local_dir /path/to/sam3

   export SAM3_CHECKPOINT_PATH=/path/to/sam3/sam3.pt

任务选择
--------

运行 LIBERO 任务时，可通过以下参数选择任务：

.. list-table::
   :header-rows: 1

   * - 参数
     - 说明
   * - ``--suite``
     - 选择任务套件，见 :ref:`LIBERO-PRO 核心套件 <libero-pro-core-suites>`。
   * - ``--task``
     - 任务索引从 0 开始。环境会拒绝越界索引和没有初始状态的任务，不会将无效选择替换成另一项任务。
   * - ``--seed``
     - 环境随机种子，默认为 ``0``。
   * - ``--libero-type``
     - 已安装的 LIBERO 版本：``standard`` | ``pro`` | ``plus``。

运行一个任务
------------

完成上面的模型配置，并按 :doc:`../guides/configure_planner` 配置规划器。以下命令运行 ``libero_object_swap`` 的任务 2，seed 为 0。

.. code-block:: bash

   export PI05_CHECKPOINT_PATH=/path/to/rlinf-pi05-libero-130-fullshot-sft

   rpent --robot libero \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner claude_code --model claude-opus-4-8

如需切换 planner，请参阅 :doc:`../guides/configure_planner`。

WAM 评测
~~~~~~~~

按 :doc:`../development/add_action_model` 准备 worker，保留上面的仿真器和 SAM3 配置。WAM 不需要 Pi0.5 权重。Cosmos 在端口 8116 启动后：

.. code-block:: bash

   rpent --robot libero --suite libero_spatial --task 0 --seed 0 \
     --libero-type standard --am-backend cosmos-policy \
     --am-endpoint http://127.0.0.1:8116 --memory-profile local \
     --planner api --model <planner-model>

Fast-WAM 使用 ``--am-backend fast-wam`` 及其 worker 地址。LIBERO-Pro 需在 ``robot-libero`` 环境中选择 Pro suite 并指定 ``--libero-type pro``。WAM 不支持 LIBERO-Plus、Flash 和探索。WAM 必须启用本地记忆管理器和文件工具，默认目录按后端区分，语料允许为空；可通过 ``--memory-dir`` 指定兼容的本地语料，目前不支持 HF 记忆。``wam_act(prompt=None, max_chunks=1)`` 替换 Pi0.5 工具，每次执行 1 至 4 个 chunk，每个 chunk 前重新获取观测。每个 chunk 的动作数由 worker 的 ``chunk_size`` 元数据声明。prompt 仅覆盖本次调用，chunk 预算不指定在 chunk 内的哪一步停止。

查看结果
------------

模型服务故障、运行出错或人工取消的任务都不计入 LIBERO 成功率。打开输出目录中的 ``result.json``，只统计 ``valid=true`` 的运行。例如，10 次运行中有 8 次有效，其中 6 次的 ``environment_success`` 为 ``true``，成功率就是 6/8 = 75%。

任务成败由 LIBERO 根据环境的最终状态判定。规划器请求结束任务时，``finish_accepted`` 记录 RPent 是否接受请求，``operator_verdict`` 记录操作员的判断。

.. list-table::
   :header-rows: 1

   * - ``termination_category``
     - 常见的 ``termination_reason``
     - 能否计入成功率
   * - ``finish``
     - ``finish``、``operator_finished``
     - 有条件
   * - ``completed``
     - ``completed``、``model_output``
     - 有条件
   * - ``budget``
     - ``request_limit``、``tool_limit``、``response_truncated``
     - 有条件
   * - ``timeout``
     - ``timeout``
     - 有条件
   * - ``cancelled``
     - ``cancelled``、``interrupted``、``operator``、``task_replaced``
     - 否
   * - ``error``
     - ``error``、``planner_error``
     - 否
   * - ``unknown``
     - ``stopped``
     - 否

表中标为“有条件”的运行，只有在 LIBERO 给出明确的成败判定后才可能计入。如果规划器提供了停止详情，还要确认每个动作都有结果、工具结果都已送达、会话也已清理完毕。运行中可用 ``view_env_state(step=-1)`` 查看最近一次观测的 ``terminated``。

输出目录中的 ``episode.mp4``、``transcript_*.json`` 和 ``run.log`` 分别保存录像、对话和运行日志。各步观测文件的位置见\ :ref:`run-output-files`。运行期间可在终端或 :doc:`Dashboard <../guides/dashboard>` 查看进展。

.. _libero-r1:

用 Python 运行 R1 单局
---------------------------

准备好上面的 ``robot-libero`` 环境和仿真资源后，把示例保存为 ``grasp.py``，运行 ``python grasp.py``。脚本读取两个相机的图像，把夹爪开度设为一半，再打印 LIBERO 的任务判定。这个示例无需配置规划器、动作模型或 SAM3 权重。

.. code-block:: python

   from robots.libero.r1 import open_episode

   if __name__ == "__main__":
       task = {"suite": "libero_spatial", "task": 0, "seed": 0}
       with open_episode(task, max_episode_steps=100) as episode:
           first = episode.initial_observation()
           print(first.data["task"], first.data["state"])
           result = episode.execute_tool(
               "execute_actions",
               {"actions": [{"action": "set_gripper", "opening": 0.5}]},
           )
           print(result.data, episode.solved())

初始图像保存在 ``first.images`` 中，格式为 PNG。用 ``view_env`` 查看当前画面，用 ``back_project`` 查询画面中某个像素对应的三维坐标。如需用 ``segment`` 分割物体，开局时用 ``sam3_client`` 传入已连接的 SAM3 客户端。

R1 用厘米表示抓取点相对机械臂底座的绝对位置，用弧度表示滚转、俯仰和偏航角。``execute_actions`` 默认每次最多执行 4 个动作。继续操作前，先检查实际执行数量 ``executed_count`` 和停止原因 ``stop_reason``。如果 ``result.execution_uncertain`` 为真，结束本局。任务是否成功以 ``episode.solved()`` 为准。退出 ``with`` 代码块时会释放仿真进程。

.. _libero-r1-serve:

启动 LIBERO 单局服务
~~~~~~~~~~~~~~~~~~~~~~

如果客户端和仿真器分开运行，在 ``robot-libero`` 环境中执行以下命令。

.. code-block:: bash

   rpent-r1 serve --robot libero --port 8100

服务默认监听 ``127.0.0.1``，一次只接收一个会话。会话空闲 600 秒后自动关闭，可用 ``--session-timeout`` 调整超时时间。如需启用 ``segment``，用 ``--sam3-endpoint`` 指定已启动的 SAM3 服务地址。这个接口没有身份验证，请只在可信网络内使用。

另开一个终端运行以下脚本，查看初始状态。退出 ``async with`` 时，客户端会释放仿真器。客户端只需安装 ``rpent[r1]``。如果执行动作时断线，请丢弃这一局。重发相同指令可能让机械臂执行两次动作。

.. code-block:: python

   import asyncio

   import httpx

   from rpent.r1.client import EpisodeClient


   async def main():
       task = {"suite": "libero_spatial", "task": 0, "seed": 0}
       async with httpx.AsyncClient(timeout=120) as http:
           client = EpisodeClient(http)
           async with client.session("http://127.0.0.1:8100", task) as (info, images):
               print(info["initial_observation"], len(images))


   asyncio.run(main())

.. _libero-exploration:

任务记忆与探索模式
------------------

本节的 HF 记忆与探索流程适用于 VLA；WAM 使用上文说明的本地记忆。

评测只运行一次尝试，读取记忆但不更新。默认的 ``hf`` 模式使用 ``--memory-version auto`` 按模型选择记忆版本。显式版本、离线准备和发布来源见 :doc:`../guides/memory`。

使用 ``--explore`` 生成本地记忆，或通过 ``--memory-profile local`` 读取已有记忆。完整的 LIBERO 命令与操作步骤见 :doc:`../guides/memory`。LIBERO 以环境成功判定决定是否发布成功任务记录。

实验复现
--------

RPent 在 LIBERO-PRO Task/Swap 上的统一模型对比及对应配置见 :doc:`../leaderboard/index`。

:doc:`GPT-6 Astra 套件汇总 <../leaderboard/index>`
记录全部八个完整套件及 800 个已核验回合：741 成功、59 失败，Overall 92.63%，配置为 Codex / GPT-6 Astra / low / reasoning。

Long 结果使用 `reproduce/libero <https://github.com/RLinf/RPent/tree/reproduce/libero>`_ 分支、``gpt-5.5`` 模型和 ``xhigh`` 推理强度：

- ``libero_10_task``：70%（70/100）
- ``libero_10_swap``：55%（55/100）

结合 Spatial/Object/Goal 六项论文成绩（81%、69%、94%、91%、75%、66%）和这两项 Long 复现结果，八项评测的 **Overall 为 75.13%**。:doc:`排行榜 <../leaderboard/performance>` 使用这一汇总口径。

先使用上述复现分支，并完成本页资源配置。下面以任务 0、seed 0 为例；完整成绩需要覆盖该任务集中的全部任务和约定的 seed。示例服务端口需按 :doc:`../guides/advanced_deployment` 预先启动。

复现命令如下：

.. code-block:: bash

   rpent --robot libero \
     --suite libero_10_task --task 0 --seed 0 \
     --planner codex \
     --model gpt-5.5 --reasoning-effort xhigh \
     --max-turns 100 \
     --planner-timeout-s 5000 \
     --max-episode-steps 10000 \
     --libero-type pro \
     --am-endpoint http://127.0.0.1:8220 \
     --sam3-endpoint http://127.0.0.1:8114

进程分工
--------

LIBERO 将仿真和模型推理分别放在独立服务器中运行，工具集通过对应客户端执行规划器的请求。

- **env_server**\ （``components/sim/libero/env_server.py``）—— 负责运行 LIBERO 的 MuJoCo 环境并通过 EGL 渲染。它通过 RPC 传输（默认使用 HTTP；添加 ``--transport socket`` 后使用 pickle-framed socket）对外暴露 ``reset``、``step``、``chunk_step``、``render_camera``、``get_camera_meta`` 等接口。
- **vla_server**\ （``components/models/openpi/server.py``）—— 持有 Pi0.5 权重，通过同一套 RPC 传输（HTTP 或 socket）暴露 ``predict``。
- **sam3_server**\ （``components/models/sam3/server.py``）—— 加载 SAM 3.0，根据文字描述或目标物体上的一个像素点，分割出目标区域。如果模型给出多个候选结果，只保留评分最高的一个，并通过同一套 RPC 传输（HTTP 或 socket）返回压缩 PNG 格式的分割掩码（mask）。
- **toolkit（工具集）**\ （``robots/libero/toolkit.py``）—— 定义 LLM 能调用的工具：``pi0_pick``\ （交给 Pi0.5）、``move_to``、``rotate_wrist``、``back_project``、``view_env_state``、``finish``…

规划器可调用的工具
--------------------

LIBERO 工具分为物理动作工具和只读工具。

**物理动作工具：**

- ``pi0_pick(prompt, ...)`` —— 调用 Pi0.5 执行闭环抓取。
- ``pi0_doubled(prompt, ...)`` —— 调用 Pi0.5 执行非抓取类接触动作。
- ``move_to(xyz, ...)`` —— 将末端执行器移动到世界坐标系中的目标位置。
- ``move_pose(xyz, target_pitch=..., target_yaw=..., ...)`` —— 同时调整末端位置和姿态。
- ``rotate_wrist(target_yaw=... / delta_yaw=..., ...)`` —— 按绝对或相对 yaw 旋转腕部。
- ``rotate_pitch(target_pitch=... / delta_pitch=..., ...)`` —— 按绝对或相对 pitch 倾斜夹爪。
- ``set_gripper(gripper=..., steps=...)`` —— 保持末端姿态，并在指定步数内控制夹爪。
- ``release(...)`` —— 打开夹爪。

物理动作工具执行后会推进环境，并记录新的状态和图像。

**只读工具：**

- ``back_project(row, col, ...)`` —— 将图像像素反投影到世界坐标。
- ``segment(prompt=... / point=..., ...)`` —— 通过 SAM3 对已有图像进行文本或点提示分割。
- ``view_env_state(step=-1)`` —— 读取已记录的状态和内嵌观测图像；第 0 步为初始状态，``-1`` 表示最新状态。
- ``view_camera_meta(camera=..., step=-1)`` —— 读取指定步骤的相机元数据； ``-1`` 表示最新状态。
- ``finish(status, summary)`` —— 结束当前运行。

这些工具不会推进环境。

Dashboard
---------

实时监控、提交任务和停止会话的方法见 :doc:`../guides/dashboard`。

接入自定义 VLA
----------------

如果你有一个与 LIBERO 兼容、但并非 Pi0.5 的 VLA，可以在不修改机器人实现的情况下替换 model client：

1. 写一个新的 ``vla_server.py``，暴露相同的 ``predict`` RPC 契约（HTTP 或 socket 均可）。
2. 用 ``--am-endpoint [protocol://]host:port`` 指向它。
3. 如果可用工具需要调整（比如将 ``pi0_pick`` 改成 ``mymodel_pick``），相应更新 ``robots/libero/toolkit.py``。

完整流程见 :doc:`../development/add_primitive`。
