YAM
===

Watch task execution on YAM. :doc:`YAM Installation and Usage <../real_world_robots/yam>` guide describes setup and operation.

.. raw:: html

   <div class="rpent-demo-list">
     <article class="rpent-demo">
       <video controls playsinline preload="metadata" aria-label="Reading Labels and Revealing a Target" poster="https://raw.githubusercontent.com/RLinf/misc/c6f629129ac1a889d764dcd93defc213a4c31ae5/rpent/demo/real-world-demo02-poster.jpg">
         <source src="https://raw.githubusercontent.com/RLinf/misc/c6f629129ac1a889d764dcd93defc213a4c31ae5/rpent/demo/real-world-demo02.mp4" type="video/mp4">
         <a href="https://raw.githubusercontent.com/RLinf/misc/c6f629129ac1a889d764dcd93defc213a4c31ae5/rpent/demo/real-world-demo02.mp4">Download the video</a>
       </video>
       <div class="rpent-demo-caption">
         <h2>Reading Labels and Revealing a Target</h2>
         <p>YAM reads bottle and bag labels to match drinks to bags, checks a grasp with a small test lift, and adjusts its wrist when the path is obstructed. To grasp a spoon hidden beneath bowls, it moves the bowls first.</p>
       </div>
     </article>
   </div>

Three-color sorting and LENTO typing
-----------------------------------

Follow the :doc:`YAM setup and run guide <../real_world_robots/yam>`. Use the same
task ID for ENV and RPent. Run with ``--without-vla`` and configure the grounder,
segmenter and visual observer through ``--ruainfer-url``.

* **Task 3 — sort blocks.** Place the pink, green and blue blocks outside their
  matching plates. From a wrist observation pose showing all six objects, the
  right arm picks and releases each block. After all three releases, return to
  the observation pose. One final image inspection reports IN, OUT or UNKNOWN
  for each color. The operator confirms the episode verdict.
* **Task 4 — type LENTO.** Connect the dedicated keyboard to YAMBox and set
  ``demo_keyboard_device`` in the local site YAML to its Linux input device.
  With the keyboard fixed and its safe press depth established, the right arm
  presses L, E, N, T and O. The task checks the complete sequence of physical
  key events, including repeats and extra keys.
