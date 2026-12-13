用单臂 Franka 将玉米放进盘子
============================================

用 RPent 的无状态代码规划器 Lento 控制机械臂夹起玉米，放入盘中，松爪后向上退开。全程保持夹爪初始朝向。本例使用 FR3 原生后端并开启异步观察。

.. figure:: ../../../_static/franka-corn.jpg
   :align: center
   :width: 95%
   :alt: 玉米起初在盘子右侧，夹爪夹住玉米，抬起移至盘子上方，最后松爪退开。

   这四帧画面截自同一次 RPent 真机运行的 Femto 录像，按从左到右、从上到下的顺序排列。原始指令中的红色盘子在画面中呈粉色。

准备场景
--------

#. 按 :doc:`../real_world_robots/franka_lento` 核对相机标定、工作空间边界和夹爪状态，并完成 :ref:`硬件安全检查 <franka-hardware-safety>`。
#. 以全局画面为准，把空盘放在中间，玉米放在盘子右侧，两侧留出夹指空间。左侧红椒是可选的干扰物，应留在原位。

运行任务
------------------------

按 :ref:`启动说明 <franka-lento-check>` 选择对应的 SSH 别名，执行一次玉米任务。示例开启 :ref:`异步观察 <franka-lento-observer>`。需要录像时添加 ``--franka-record-femto``。

核对放置结果
------------------------

现场观察或回看 ``demo_raw.mkv``，确认玉米离开桌面、搬运途中没有滑落、松爪退开后稳放在盘中。检查盘子和红椒是否留在原位。

在 GPU 服务器的 ``logs/<timestamp>_franka_custom/`` 中查看 ``code_policy/calls.jsonl``。``stateless/report.json`` 中的 ``success`` 仅表示规划器报告成功，任务是否完成以实际放置结果为准。

录像条件
------------------------

图中为一次实验，使用倒装 Femto 和 RealSense 腕部相机。规划与观察共用 ``Qwen3.8-27B-all-bench-r64-history-first-epoch5-step3230-merged``，定位使用 Molmo2-8B。该微调权重由实验室提供。未核实拍摄时的 RPent 和 RUAInfer 提交。
