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

#. 按 :ref:`FR3 原生后端部署指南 <franka-native-lento>` 完成配置和 :ref:`硬件安全检查 <franka-hardware-safety>`，核对相机标定、工作空间边界和夹爪状态。录像使用倒装 Femto（``native.femto_rotation_deg`` 设为 ``180``）和 RealSense 腕部相机。
#. 以全局画面为准，把空盘放在中间，玉米放在盘子右侧，两侧留出夹指空间。左侧红椒是可选的干扰物，应留在原位。
#. 录像中规划器和观察器均使用 ``Qwen3.8-27B-all-bench-r64-history-first-epoch5-step3230-merged``，共用端口 42693。定位服务使用 Molmo2-8B，端口为 42820。

运行任务
--------

规划器在机器人主机上时，使用 :ref:`本机启动命令 <franka-lento-rlark>`。规划器在 GPU 服务器上时，完成 :ref:`双机检查 <franka-lento-check>` 后，在 GPU 服务器执行以下命令。

.. code-block:: bash

   rpent --robot franka --robot-config "$HOME/franka-native.yaml" \
     --env-endpoint http://127.0.0.1:9700 \
     --planner stateless --policy-mode code --stateless-backend api \
     --ruainfer-url http://127.0.0.1:8080 --no-am \
     --franka-task "在桌面找到玉米，全程保持夹爪初始朝向。夹稳后竖直抬离桌面，放进红色盘子。放稳后松开夹爪，向上退开，结束任务。"

复现录像中的异步观察时，在任务命令末尾追加以下参数。选项含义见 :ref:`异步观察与动作中断 <franka-lento-observer>`。

.. code-block:: text

     --async-observer \
     --observer-mid-act-poll-interval-s 0.5 \
     --observer-mid-act-min-steps 1

核对放置结果
------------

需要录像时，在启动硬件服务时添加 ``--franka-record-femto``。规划器在机器人主机上时，录像保存在本机任务目录中。使用独立硬件服务时，在机器人主机按 Ctrl+C 结束硬件服务后打开 ``$HW_DIR/demo_raw.mkv``。确认玉米已经离开桌面，搬运途中没有滑落，夹爪张开并退离后玉米仍稳放在盘中。检查盘子和红椒是否留在原位。

在规划器主机的 ``logs/<时间戳>_franka_custom/`` 下对照录像查看 ``states.json`` 中的动作回执。示例中第 3 步闭爪，第 4 步抬起玉米，第 7 步松爪，第 8 步退开。规划器在第 5 轮报告 ``success``，结果见 ``stateless/report.json``。观察器共轮询 19 次，未中断运动。
