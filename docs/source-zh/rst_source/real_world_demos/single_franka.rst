用单臂 Franka 将玉米放进盘子
============================================

用 Lento 控制机械臂夹起玉米，放入盘中，松爪后向上退开。全程保持夹爪初始朝向。本例使用 FR3 原生后端并开启异步观察。

.. figure:: ../../../_static/franka-corn.jpg
   :align: center
   :width: 95%
   :alt: 玉米起初在盘子右侧，夹爪夹住玉米，抬起移至盘子上方，最后松爪退开。

   同一次 RPent 真机运行的 Femto 录像截图，按从左到右、从上到下的顺序排列。原始指令中的红色盘子在画面中呈粉色。

准备场景
--------

#. 按 :ref:`FR3 原生后端部署指南 <franka-native-lento>` 完成配置和 :ref:`硬件安全检查 <franka-hardware-safety>`，核对相机标定、工作空间边界和夹爪状态。录像使用倒装 Femto（``native.femto_rotation_deg`` 设为 ``180``）和 RealSense 腕部相机。
#. 以全局画面为准，把空盘放在中间，玉米放在盘子右侧，两侧留出夹指空间。左侧红椒是可选的干扰物，应留在原位。
#. 准备兼容 OpenAI 接口的视觉模型，以及支持 ``grounder.ground`` 表面选点的 Molmo 服务。录像中规划器和观察器均使用 ``Qwen3.8-27B-all-bench-r64-history-first-epoch5-step3230-merged``，定位使用 Molmo2-8B。

运行任务
--------

激活 Franka 环境后，将配置路径、服务端模型名、密钥和地址换成现场值。下方保留了实测时的任务原文。规划器的模型名带 ``openai-chat:`` 前缀，观察器直接使用服务端模型名。

.. code-block:: bash

   CONFIG="$HOME/franka-native.yaml"
   MODEL="Qwen3.8-27B-all-bench-r64-history-first-epoch5-step3230-merged"
   API_URL="http://127.0.0.1:42693/v1"
   GROUNDER_URL="http://127.0.0.1:42820"
   export OPENAI_API_KEY="<your-api-key>"
   RUN_DIR="$(mktemp -d "$HOME/franka-corn.XXXXXXXX")" && \
   rpent --robot franka --franka-native --robot-config "$CONFIG" \
     --planner stateless --policy-mode code --stateless-backend api \
     --model "openai-chat:$MODEL" --base-url "$API_URL" \
     --grounder-url "$GROUNDER_URL" --no-am --franka-record-femto \
     --async-observer --observer-model "$MODEL" --observer-base-url "$API_URL" \
     --observer-mid-act --observer-mid-act-poll-interval-s 0.5 \
     --observer-mid-act-min-steps 1 --observer-mid-act-confirm-count 2 \
     --output-dir "$RUN_DIR" \
     --franka-task '在桌面找到玉米，全程保持夹爪初始朝向。夹稳后竖直抬离桌面，放进红色盘子。放稳后松开夹爪，向上退开，结束任务。'

核对放置结果
------------

打开 ``$RUN_DIR`` 下的 ``demo_raw.mkv``。确认玉米已经离开桌面，搬运途中没有滑落，夹爪张开并退离后玉米仍稳放在盘中。检查盘子和红椒是否留在原位。

可对照录像查看 ``states.json`` 中的动作回执。示例中第 3 步闭爪，第 4 步抬起玉米，第 7 步松爪，第 8 步退开。规划器在第 5 轮报告 ``success``，结果见 ``stateless/report.json``。观察器共轮询 19 次，未中断运动。即使规划器报告成功，也要用录像确认实际结果。
