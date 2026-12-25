# ARX5 真机评测快速上手（`real_arx`）

本指南介绍如何在单台工控机上部署并评测双臂 ARX5 X5 2023 工位上的 **RUA-R1** checkpoint，默认遵循统一的 128K 评测配置（`temperature=0.6`、`top_p=0.90`、`top_k=20`、`max_tokens=8192`、`context_window=131072`、`compaction_max_tokens=115000`、`keep=10/4/4`、`max_parallel_read_calls=1`，单臂与双臂默认上限均为 `100` 轮）。即使只测单臂，也需要同时启动双臂 SocketCAN 服务与三台 RealSense 相机服务；双臂动作按顺序执行，不包含双臂避碰规划。

[English](README.md) · 首次建站、外参核对以及抓取/运动异常排查请参考 [ARX5 标定与排障参考](../../REAL_ARX_GUIDE.md)。

## 1. 安装运行环境

需要 Ubuntu 24.04 x86_64、`uv`、Python 3.11（评测端）和 Python 3.12（硬件服务与厂商 SDK，SDK 二进制扩展依赖 CPython 3.12）。以下命令均在 **`RPent:reproduce/rua-r1`** 源码根目录下执行：

```bash
export RIG="$HOME/arx5-station"
mkdir -p "$RIG/locks"

# 获取配套的 RLinf 仓库与 ARX5 厂商 SDK
git clone --branch reproduce/rua-r1 https://github.com/RLinf/RLinf.git "$RIG/RLinf"
git clone https://github.com/ARXroboticsX/ARX5_beta.git "$RIG/ARX5_beta"
git -C "$RIG/ARX5_beta" checkout --detach 6768e886935c7a8a368e4dc29adfe10a8b7ca473

# 评测端环境（Python 3.11）
uv venv --python 3.11 "$RIG/eval"
uv pip install --python "$RIG/eval/bin/python" -e '.[test]'

# 硬件服务端环境（Python 3.12）
uv venv --python 3.12 "$RIG/edge"
uv pip install --python "$RIG/edge/bin/python" -r robots/rl/real_robot/real_arx/edge-requirements.txt
uv pip install --python "$RIG/edge/bin/python" --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
uv pip check --python "$RIG/edge/bin/python"

cp -n robots/arx5/config/example.yaml "$RIG/station.yaml"
cp -n robots/rl/configs/real_arx.example.yaml "$RIG/eval.yaml"
```

## 2. 配置工位与只读采图验收

编辑 `$RIG/station.yaml` 和 `$RIG/eval.yaml`：
- 在 `station.yaml` 中将 `camera_endpoint` 设为本机空闲回环端口（例如 `http://127.0.0.1:59296`），并填写双臂基座到桌面的 4×4 刚体变换（单位：米）、各臂 6 个回零关节角（单位：弧度）、相机序列号（需加引号）及分辨率（顶相机光学系到桌面，腕相机光学系到各自 J6）。
- 在 `eval.yaml` 中核对 CAN 通道映射、夹爪闭合轴及 J6 到抓取点的偏移；若需启用空爪桌面避障（`motion.open_fingers`），请先按 [指尖尺寸测量说明](../../REAL_ARX_GUIDE.md#calibration) 实测后再填写。

先执行离线校验（不连接机械臂）：

```bash
"$RIG/eval/bin/python" -m robots.rl.real_robot.run_real_arx --config "$RIG/eval.yaml" --check
"$RIG/eval/bin/python" -m pytest -q tests/unit_tests/robots/arx5
```

> **上电前安全确认**：启动硬件服务会连接 SDK 并可能改变电机状态。请先确认工位无人占用、CAN 接口已拉起、急停按钮触手可及且全程有人值守。

在每个终端中进入 `RPent` 根目录并定义辅助命令：

```bash
export RIG="$HOME/arx5-station"
arx_edge() {
  PYTHONPATH="$PWD:$RIG/RLinf:$RIG/ARX5_beta" "$RIG/edge/bin/python" -m "$@"
}
arx_eval() {
  RPENT_RUNS_DIR="$RIG/runs" "$RIG/eval/bin/python" -m robots.rl.real_robot.run_real_arx --config "$RIG/eval.yaml" "$@"
}
```

按顺序在四个终端分别启动只读服务并采一组观测图像（无需模型和 SAM3）：

```bash
arx_edge robots.arx5.env_server --arm left --can-port can1 --port 55283 --lock-dir "$RIG/locks"
arx_edge robots.arx5.env_server --arm right --can-port can3 --port 59295 --lock-dir "$RIG/locks"
arx_edge robots.arx5.camera_server --station-config "$RIG/station.yaml"
arx_eval --arm dual --capture-only
```

查看 `$RIG/runs` 下保存的图像和 `observation.json`，对照桌面已知标志点确认 3D 反投影、桌面高度、夹爪朝向和回零位是否准确。

## 3. 运行真机评测

按 [Franka 快速上手指南](../real_franka/README.md) 启动 SGLang（`--context-length 131072`）与 SAM3，随后在 `$RIG/eval.yaml` 中配置 `arm`、`task`、`inference.model_url`、`inference.model_name`（需与 `/v1/models` 返回的模型 ID 一致）和 `inference.sam3_endpoint`。

```bash
# 1. 离线配置打印与只读规划演练（在执行首个动作前自动停止）
arx_eval --check
arx_eval --observe-only
```

检查 `experiment.json` 确认生效参数无误后，给参与实验的手臂服务加上 `--enable-motion` 重启（可选 `--path-speed-m-s` 限制速度，范围 `0.046–0.080 m/s`，默认 `0.046`；需要回零时同时加 `--enable-joint-home`）。回零前务必先预览路径：

```bash
arx_edge robots.arx5.reset --config "$RIG/station.yaml" --arm right
# 核实路径安全后再加 --execute（会先张开夹爪再回零）
```

开始实机评测：

```bash
# 逐步确认模式（每次动作前按回车执行，输入 n 中止；回合末输入 s/f 记录成功或失败）
arx_eval --confirm

# 自主连续执行模式
arx_eval --no-confirm
```

如需并行维护多组实验配置，可将 `eval.yaml` 复制为 `$RIG/eval-b.yaml` 并传入 `--config`（`station` 相对路径以所选配置文件所在目录为准，命令行参数优先级高于 YAML）。每轮结束后检查 `$RIG/runs` 下的 `outcome.json` 与 `conversation.json`；若遇到 IK 拒绝、接触异常或超时，请参考 [ARX5 标定与排障参考](../../REAL_ARX_GUIDE.md)。
