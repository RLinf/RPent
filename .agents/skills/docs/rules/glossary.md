# Glossary

One term per concept across English and Chinese documentation. Code identifiers, CLI flags, filenames, and robot IDs (`--planner`, `robocasa`, `_recipe.jsonl`, `terminated`) are never translated.

| English term | Chinese term | Note |
|---|---|---|
| planner | 规划器 | keep `--planner` unchanged |
| memory | 记忆 | use “任务经验” when describing its contents |
| global / task-family / task-specific memory | global / task-family / task-specific memory | keep memory layer names in English |
| exploration | 探索模式 | |
| evaluation | 评测 | avoid “评估” |
| replay | 回放 | consistent across Flash and real-world docs; avoid “重放” |
| recipe | 动作序列 | keep `_recipe.jsonl` unchanged |
| audit | 运行记录 | avoid “审计”; keep filename `audit` unchanged |
| checkpoint | 模型权重 / checkpoint | use “模型权重” generally, `checkpoint` for a specific file or path; do not mix on the same page |
| rollout / episode | 一次任务运行 / 一次尝试 | when describing an evaluation run |
| success criterion | 成功判定 | distinguish native `terminated` from planner `finish` |
| primitive | 原语 | avoid English `primitive`/`primitives` in prose (class/file names excluded) |
| prompt | 提示词 | keep `prompt` for CLI flags, parameters, and directory names |
| provider | 供应商 | avoid “提供方”, “提供商”, or English `provider` |
| reset | 复位 / 重置 | use “复位” for environment/robot reset, “重置” only for internal state or counters |
| client / server | 客户端 / 服务端 | use “服务端” for software process, “服务器” for physical host; avoid English `client`/`server` in prose |
| session | 会话 | use “会话” in prose |
| chunk | 动作块 | avoid English `chunk` in prose |
| suite | 套件 | avoid “任务集” or English `suite` in prose |
| runtime | 运行时 | avoid English `runtime` in prose |
| component | 组件 | avoid English `component`/`components` in prose |
| adapter | 适配器 | avoid English `adapter` in prose |
| agent | 智能体 | except proper nouns (`Claude Agent SDK`, `Agent Harness`, `Recursive Physical Agent`) |
| long-horizon | 长程 | avoid “长时序” |
| Action Models | 动作模型 | simulator overview card title |
| Planners | 规划器 | simulator overview card title |
| Tasks | 任务 | simulator overview card title |
| Hardware | 硬件 | simulator overview card title |
| Guides | 使用指南 | sidebar group name |
| toolkit / Toolkits | 工具包 | sidebar group name and prose; avoid “工具集” or English `toolkit` |
| Simulators | 仿真环境 | sidebar group name and prose; avoid “仿真器” or “模拟器” |
| Real-World Robots | 真实机器人 | sidebar group name |
| Real-World Demos | 真实世界演示 | sidebar group name |
| Leaderboard | 排行榜 | sidebar group name |
| Concepts & Development | 原理与开发 | sidebar group name |
| Resources | 项目资源 | sidebar group name |
| Data Flywheel | 数据飞轮 | |
| Flash Mode | Flash Mode | avoid “Flash 模式” |
| Dashboard | Dashboard | |
| endpoint, worker, seed | endpoint, worker, seed | keep familiar English technical terms; avoid “端点”, “服务端点”, “种子” |
| GPU memory | 显存 | never "video memory" in English |
| LIBERO-PRO | LIBERO-PRO | all-caps across EN/ZH docs; never `LIBERO-Pro` |
| RoboCasa365 | RoboCasa365 | documented simulator name; keep CLI identifier `robocasa` |
| SAM3 | SAM3 | no space across EN/ZH docs; never `SAM 3.0` |
| OpenPI | OpenPI | capitalized in prose; keep lowercase `openpi` for repo/package names |
| Dual Franka | 双臂 Franka | use “双臂 Franka” in Chinese docs |
| RPent Introduction | RPent 简介 | introduction page title |
