YAM
===

本页展示 YAM 的任务执行过程。:doc:`YAM 安装与使用 <../real_world_robots/yam>` 文档说明安装与运行。

.. raw:: html

   <div class="rpent-demo-list">
     <article class="rpent-demo">
       <video controls playsinline preload="metadata" aria-label="读取标签与寻找遮挡目标" poster="https://raw.githubusercontent.com/RLinf/misc/c6f629129ac1a889d764dcd93defc213a4c31ae5/rpent/demo/real-world-demo02-poster.jpg">
         <source src="https://raw.githubusercontent.com/RLinf/misc/c6f629129ac1a889d764dcd93defc213a4c31ae5/rpent/demo/real-world-demo02.mp4" type="video/mp4">
         <a href="https://raw.githubusercontent.com/RLinf/misc/c6f629129ac1a889d764dcd93defc213a4c31ae5/rpent/demo/real-world-demo02.mp4">下载视频</a>
       </video>
       <div class="rpent-demo-caption">
         <h2>读取标签与寻找遮挡目标</h2>
         <p>YAM 读取瓶身与袋子上的品牌标签，将饮料放入对应的袋子；抓取后通过小幅试抬检查稳定性，并在路径受阻时调整腕部姿态。勺子被碗遮挡时，机器人先移开碗，再抓取勺子。</p>
       </div>
     </article>
   </div>

三色积木分拣与 LENTO 打字
-------------------------

按 :doc:`YAM 安装和运行指南 <../real_world_robots/yam>` 准备工作站。ENV 和 RPent
使用相同的任务编号，运行时指定 ``--without-vla``，并通过 ``--ruainfer-url``
配置选点、分割和视觉判断服务。

* **任务 3：放积木。** 将粉、绿、蓝三块积木放在各自的同色盘外，从右腕能同时看到
  六个物体的位置开始。右臂依次抓取、投放，放完三块后回到观察位。最后只取一张新图
  进行视觉终检，逐色记录在盘内、在盘外或看不清，由现场操作者确认整轮结果。
* **任务 4：按 LENTO。** 将专用键盘接到 YAMBox，在本站 YAML 的
  ``demo_keyboard_device`` 中填入键盘输入设备路径。固定键盘并确定安全下压深度后，
  右臂依次按 L、E、N、T、O。按键验收检查完整的实体键码序列，包含连发和额外键。
