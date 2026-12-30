# Evaluate eight or nine benchmarks

Start with the [four-benchmark setup](README.md#four-benchmark-evaluation) on a dedicated node with eight 80 GB H100s. Keep the same shell, `RPENT_ROOT`, `model` and `tag`. The runner stops matching services and clears Isaac Sim shared memory. It reuses finished episodes under the same tag. Run only the command for the suite you want.

## Add RoboUniverse, Meta-World, ManiSkill and RoboDojo

Install the extra runtimes once. Skip any simulator already installed for training. This suite has 2,434 valid episodes out of 2,435.

**RoboUniverse** uses the [RoboLab interpreter](configs/simpool_robouniverse.yaml), the catalog and materializer from [RLinf #1935](https://github.com/RLinf/RLinf/pull/1935), and the [RoboUniverse-10K dataset](https://huggingface.co/datasets/Einsia/RoboUniverse-10K). Fetch the adapter in a separate directory to keep the training checkout intact. Download only the 200 archives named by the evaluation manifest. The simulator may fetch shared assets on first use.

```bash
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/install_sim.sh metaworld maniskill robodojo
bash robots/rl/eval/scripts/prepare_robouniverse.sh
envs=(libero liberopro metaworld maniskill robotwin robolab robodojo robouniverse)
```

To evaluate eight benchmarks, run the following command. For all nine, continue to the next section.

```bash
bash robots/rl/eval/run_eval.sh --model-tag "$tag" --model-path "$model" --envs "${envs[@]}"
```

## Add ArkPaint for all nine benchmarks

Complete the setup above, including the `envs` array. The nine benchmarks have 2,464 valid episodes out of 2,465. Install the player and scoring service with `bash robots/rl/deploy/install_sim.sh robopaint` if they are missing.

**RoboPaint** requires the separate `robopaint-test-ood-30-v1` image bundle under `$RPENT_ROOT/assets/robopaint/`. The [30 evaluation prompts](benchmarks/tier1/robopaint_30.jsonl) are included. Supply the OOD images and masks separately. The training generator covers only the training split. The [scoring template](configs/simpool_robopaint.yaml) expects the same two model revisions as training, in revision-specific directories. Link the downloaded weights once.

```bash
models="$RPENT_ROOT/assets/robopaint/models"
mkdir -p "$models/facebook/dinov2-base" "$models/google/siglip-so400m-patch14-384"
ln -s "$models/dinov2-base" "$models/facebook/dinov2-base/f9e44c814b77203eaa57a6bdbbd535f21ede1415"
ln -s "$models/siglip-so400m-patch14-384" \
  "$models/google/siglip-so400m-patch14-384/9fdffc58afc957d1a03a25b10dba0329ab15c2a3"
```

**ArkPaint limits.** The [30 tasks](benchmarks/tier1/robopaint_30.jsonl) each set `max_steps_per_attempt=32`. Appendix C describes a 96-step cap. Setting `paint_k=16` matches the per-call limit in Table 10 and leaves the 32-step task limit unchanged.

Check that display `:103` is free. Start Xorg for this run and release it afterwards with `bash robots/rl/deploy/start_headless_xorg.sh stop "3" 100`.

Use `paint_k=4` below for Stage 2 or Base. For Stage 1, change the first line to `paint_k=16`.

```bash
paint_k=4
bash robots/rl/deploy/start_headless_xorg.sh start "3" 100
bash robots/rl/eval/run_eval.sh --model-tag "$tag" --model-path "$model" \
  --envs "${envs[@]}" robopaint --robopaint-max-actions-per-call "$paint_k"
```

[Check the results](README.md#check-the-results) · [Scoring by benchmark](PROTOCOL.md#benchmark-coverage)
