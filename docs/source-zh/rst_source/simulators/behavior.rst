BEHAVIOR-1K
===========

使用 RPent 和 RLinf 发布的 Pi0.5 权重，在 BEHAVIOR-1K 中运行 R1Pro 打开收音机的任务。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型

      RLinf Pi0.5 BEHAVIOR-1K PT50 CS32

   .. grid-item-card:: 规划器

      本例使用支持图像输入的 API 规划器

   .. grid-item-card:: 任务

      2026 挑战赛缓存实例中的家务操作

   .. grid-item-card:: 硬件

      Linux、NVIDIA RTX GPU、Python 3.11、Isaac Sim 5.1

任务
~~~~

.. list-table::
   :header-rows: 1

   * - 任务
     - 目标
   * - 打开收音机
     - 打开客厅的收音机。本指南使用实例 303。
   * - 其他评测任务
     - 用对应的任务 YAML 和缓存实例制作微波炉爆米花，或将易拉罐收进垃圾桶。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 项目
     - 说明
   * - 观测
     - 头部和双腕 RGB 图像、Pi0.5 使用的 61 维机器人状态，以及供规划器查询的场景状态。
   * - 动作
     - ``vla_act`` 预测并执行一段 23 维全身动作。``move_to`` 用于微调夹爪位姿，``--enable-navigate-to`` 启用底盘导航。
   * - 奖励与成功判定
     - 任务成败由环境判定。环境给出结果后，RPent 将其写入 ``result.json`` 的 ``success`` 字段。
   * - 任务指令
     - 原始任务指令由环境提供。规划器也可以通过 ``vla_act`` 传入子任务。

安装与资源准备
--------------

在同一个 Bash 终端中从 RPent 仓库根目录执行以下步骤。示例会把 RLinf 克隆到 ``$HOME/rpent-behavior`` 下。启动前预留一张独占的 RTX GPU，并查看 `Isaac Sim 5.1 硬件和驱动要求 <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_\ 。

cuRobo 安装需要 CUDA 工具链和 C++ 编译器。RPent 环境运行规划器，`锁定版本的 RLinf <https://github.com/Forging-ahead/RLinf/tree/4895b9f4aa770db516ed48f741d07e57894d9d0b>`_ 提供 OmniGibson 和 OpenPI 的 Python 运行环境。

.. include:: ../../../_behavior_first_run.rst
   :start-after: .. behavior-install
   :end-before: .. behavior-assets

下载机器人模型、场景、缓存任务实例和 `Pi0.5 权重 <https://huggingface.co/RLinf/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32>`_\ 。首次下载场景数据可能需要确认数据集许可。

.. include:: ../../../_behavior_first_run.rst
   :start-after: .. behavior-assets
   :end-before: .. behavior-config

运行一个任务
------------

用 RLinf 的 R1Pro 预设生成单环境 YAML，并指向当前任务的官方缓存实例。

.. include:: ../../../_behavior_first_run.rst
   :start-after: .. behavior-config
   :end-before: .. behavior-run

按 :doc:`../guides/configure_planner` 配置 API 凭据，将 ``RPENT_BEHAVIOR_PLANNER_MODEL`` 导出为支持图像输入、带供应商前缀的模型名。继续在 RPent 仓库根目录运行。示例使用 GPU 0，使用其他独占显卡时调整 ``CUDA_VISIBLE_DEVICES``。

.. include:: ../../../_behavior_first_run.rst
   :start-after: .. behavior-run
   :end-before: .. behavior-end

查看结果
--------

查看 ``$RPENT_BEHAVIOR_WORK/radio303/states.json``。若 ``vla_act`` 的 ``executed_actions`` 大于零，并且相机图像已保存，就可以确认模型发出了动作，仿真也完成了步进。

打开 ``result.json`` 查看任务结果。``success: true`` 表示环境判定任务成功。达到环境步数上限会记录 ``truncated: true``。如果程序在取得环境结果前退出，``success`` 为 ``null``。提前退出的原因可查阅 ``run.log``、``env_server.log`` 和 ``vla_server.log``。
