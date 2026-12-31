# Evaluate eight or nine benchmarks

Use the [evaluation node setup](README.md#set-up-the-node) and [four-benchmark dependencies](README.md#four-benchmark-evaluation). Keep `RPENT_ROOT`, `model` and `tag` set in your shell. Reusing a tag skips completed episodes.

## Add RoboUniverse, Meta-World, ManiSkill and RoboDojo

Install the extra runtimes once. Skip any simulator already installed for training. This suite has 2,434 valid episodes out of 2,435.

**RoboUniverse** uses the [RoboLab interpreter](configs/simpool_robouniverse.yaml), the catalog and materializer from [RLinf #1935](https://github.com/RLinf/RLinf/pull/1935), and the [RoboUniverse-10K dataset](https://huggingface.co/datasets/Einsia/RoboUniverse-10K). Fetch the adapter in a separate directory to keep the training checkout intact. Download only the 200 archives named by the evaluation manifest. The simulator may fetch shared assets on first use.

```bash
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/install_sim.sh metaworld maniskill robodojo
bash robots/rl/eval/scripts/prepare_robouniverse.sh
envs=(libero liberopro metaworld maniskill robotwin robolab robodojo robouniverse)
```

Run the command below for eight benchmarks. For all nine, skip to [ArkPaint](#add-arkpaint-for-all-nine-benchmarks). It requires the separate `robopaint-test-ood-30-v1` image and mask bundle.

```bash
bash robots/rl/eval/run_eval.sh --model-tag "$tag" --model-path "$model" --envs "${envs[@]}"
```

## Add ArkPaint for all nine benchmarks

Complete the setup above, including the `envs` array. The nine benchmarks have 2,464 valid episodes out of 2,465. Install the player and scoring service with `bash robots/rl/deploy/install_sim.sh robopaint` if they are missing.

Place `robopaint-test-ood-30-v1` under `$RPENT_ROOT/assets/robopaint/`. RPent includes the [30 prompts](benchmarks/tier1/robopaint_30.jsonl). The training generator only produces training images. The [scoring template](configs/simpool_robopaint.yaml) uses the same two model revisions as training. Link the weights into the revision directories.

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
