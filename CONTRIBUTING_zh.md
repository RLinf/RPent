# 为 RPent 做贡献

[English](CONTRIBUTING.md)

感谢你关注 RPent！

RPent 欢迎社区贡献。无论是提交 bug、修复问题、完善测试和文档、优化性能，还是新增
planner、robot 或 tool 集成，都能帮助项目持续发展。

集成新功能时，可以先阅读现有的[自定义 planner](docs/source-zh/rst_source/development/add_planner.rst)、
[添加 robot](docs/source-zh/rst_source/development/add_robot.rst)、
[添加动作模型](docs/source-zh/rst_source/development/add_action_model.rst)和
[添加 primitive](docs/source-zh/rst_source/development/add_primitive.rst) 指南。

## 1. 贡献流程

### 第 1 步：Fork 仓库并创建分支

1. 在 GitHub 上 fork [RLinf/RPent](https://github.com/RLinf/RPent)。
2. clone 自己的 fork，并将主仓库添加为 `upstream`：

   ```bash
   git clone https://github.com/<your-username>/RPent.git
   cd RPent
   git remote add upstream https://github.com/RLinf/RPent.git
   ```

3. 从最新的 `main` 创建主题分支：

   ```bash
   git fetch upstream
   git checkout -b feat/<short-description> upstream/main
   ```

分支名应体现改动类型，例如 `feat/new-planner`、`fix/tool-cancellation`、
`test/cli-contract` 或 `docs/robotwin-setup`。

### 第 2 步：搭建开发环境

```bash
# 创建并启用开发环境。
./rpent-install.sh install infra-dev --venv .venv-dev
source .venv-dev/bin/activate

# 安装并启用仓库 hooks。
uv pip install pre-commit==4.6.2
pre-commit install

# 开发 robot 时，把该机器人和测试工具装进它自己的虚拟环境（按需取消注释一条）。
# 依赖约束不同的组件不能共用同一个虚拟环境。
# ./rpent-install.sh install robot-libero infra-dev --venv .venv-libero-dev   # LIBERO
# ./rpent-install.sh install robot-robocasa infra-dev --venv .venv-robocasa-dev
# ./rpent-install.sh install robot-robotwin infra-dev --venv .venv-robotwin-dev
```

以上三条机器人安装命令按需任选其一，只安装当前改动涉及的机器人。运行该机器人的代码或测试前，先用 `source .venv-<robot>-dev/bin/activate` 激活对应环境，它会替代 `.venv-dev`。`-dev` 后缀把它与安装指南中同名机器人的环境区分开：两者包含的组件不同，`rpent-install` 不会把其中一套装进另一套的目录。各环境的具体配置见[安装指南](docs/source-zh/rst_source/get_started/installation.rst)。

### 第 3 步：开发

开发时请遵守以下约定：

- **保持改动聚焦。** 新功能、无关重构和全仓库清理通常应该拆成不同的 Pull
  Request。
- **按模块职责放置代码。** 优先复用现有实现。具体机器人的接入代码放在 `robots/<name>/`，仿真器与模型服务分别放在 `components/sim/<name>/` 和 `components/models/<name>/`。通用能力放在职责相符的公共模块中。只安装依赖包的基础设施组件放在 `components/infra/<name>/`，目录里只有 `component.toml`。已有机器人或仿真器的纯依赖变体（如 `robots/libero_plus/` 和 `components/sim/libero_plus/`）也可以只包含 `component.toml`。
- **修改共享模块、类和方法时检查职责与影响。** 确认改动符合原有职责，优先使用合适的现有扩展点，避免将环境专用逻辑或上层依赖放入底层公共组件。检查受影响的调用方、子类和后端，包括不使用新功能的实现；即使接口签名不变，也要核对行为、状态和生命周期是否改变。是否修改公共层应根据共享需求判断，不能只看功能大小。
- **可选依赖只在使用处导入。** 例如，只在实际使用 RoboCasa 的代码中导入 `robosuite`，不要在模块加载时导入。这样即使没有安装所有仿真环境，`import rpent`、robot 发现和 CLI help 仍然可用。集成专用依赖应写进该组件自己的 `dependencies`。
- **保持已有接口和行为兼容。** 修改 API、命令行参数、配置或保存数据的格式时，检查已有调用和数据是否仍可使用。即使参数名称和类型不变，也要检查其含义、默认值和执行行为是否改变。确需改变现有用法时，说明影响和调整方式，并更新相关调用、测试和文档。
- **改动应配套测试。** 新行为和 bug 修复应包含测试。refactor 应保持已有测试通过；如果行为发生变化，请同步更新测试并说明原因。单测必须能在普通 CPU 机器上离线跑通；需要模型或服务输出时使用 fake。安装器单测放在 `tests/unit_tests/rpent/install/`，使用临时测试清单；针对仓库内 `component.toml` 及组件依赖的跨文件契约放在 `tests/unit_tests/installs/`。仓库结构与导入边界检查放在 `tests/tooling/`，对应单测放在 `tests/unit_tests/tooling/`。
- **遵循项目代码风格。** pre-commit 负责 Ruff 格式化和 lint。公共 Python API 应有
  类型标注和 Google 风格 docstring，运行时信息应使用项目 logger，而不是 `print`。

### 第 4 步：运行检查并更新文档

如何配置测试环境、运行 GPU 测试，见[测试与 CI](docs/source-zh/rst_source/development/testing.rst)。创建 Pull Request 前，请运行与 CI 相同的必需检查：

```bash
# 格式化并检查整个仓库。
pre-commit run --all-files

# 检查仓库布局、导入边界与组件清单。
./tests/tooling/run.sh layout
./rpent-install.sh check --all

# 在 infra-unit_cpu 环境中运行全部单元测试。
./rpent-install.sh install infra-unit_cpu --venv .venv-unit-cpu
.venv-unit-cpu/bin/python -m pytest tests/unit_tests -v

# 检查全部文档页面，并将警告视为错误构建中英文 Sphinx 文档。
find docs/source-en docs/source-zh -name '*.rst' -exec python3 .agents/skills/docs/check.py --all-lines {} +
python3 .agents/skills/docs/check.py --no-build

# 开发时运行单个文件中的相关测试。
pytest tests/unit_tests/rpent/cli/test_main_contracts.py -k xxx -x
```

如果检查失败或修改了文件，请检查这些变化并重新运行。

用户可见行为发生变化时，请同步更新文档：

- 遵循[文档风格指南](docs/STYLE_GUIDE.md)；
- 中英文文档都覆盖该功能时，保持 `docs/source-en/` 和 `docs/source-zh/` 一致；
- 公共 API 发生变化时，更新 docstring 和示例；
- 安装、快速开始或对外展示的功能发生变化时，更新 README。

### 第 5 步：提交并创建 Pull Request

Commit message 遵循
[Conventional Commits](https://www.conventionalcommits.org/)：

```text
<type>(<optional-scope>): <description>
```

常用 type 包括：

- `feat`：用户可见的新功能；
- `fix`：bug 修复；
- `docs`：仅文档改动；
- `test`：仅测试改动；
- `ci`：CI 或 workflow 改动；
- `refactor`：不改变行为的代码重构；
- `perf`：性能优化；
- `style`：不改变语义的格式调整；
- `build`：打包或构建改动；
- `chore`：维护工作。

示例：

```text
feat(planner): add an example provider adapter
fix(toolkit): retain the original handler error
test(cli): cover an offline planner run
docs(robotwin): clarify runtime setup
```

Pull Request 标题由 CI（`.github/workflows/pr-title.yml`）自动检查，须满足以下规则：

- 使用 `<type>(<optional-scope>): <description>`，破坏性改动可在 `:` 前加 `!`；
- scope 全部小写，涉及多个组件时用英文逗号分隔（如 `tools,utils`）；
- `: ` 后的描述仅用纯 ASCII 字符，长度不超过 72 个字符；
- 描述以小写字母（`a-z`）开头，使用祈使语气（如 `add`，不用 `added` 或 `adds`），末尾不加句号。

将分支推送到自己的 fork，然后向 `RLinf/RPent:main` 创建 Pull Request。建议在
Pull Request 描述中包含：

- 问题及为什么需要该改动；
- 实现方案的简要总结；
- 存在相关 issue 时添加链接（`Fixes #123` 或 `Refs #123`）；
- 兼容性变化、迁移方式、新依赖和运行时影响；
- 实际运行的自动化检查；
- 手动完成的 GPU、模拟器、服务或真实机器人验证。

标记为可供 review 前，请先自行检查完整 diff。

## 2. 项目红线

- 不要仅仅为了让 CI 通过而弱化或删除失败的测试。
- 不要提交凭据、日志、checkpoint、下载资产或生成结果。
- 不要让必需 CI 依赖网络、模型服务、模拟器或真机。

## 3. 负责任地使用 AI

欢迎使用 AI 编码工具，但贡献者本人仍是改动的作者，并对提交的所有内容负责。

- 发布前逐行阅读并理解完整 diff。
- 亲自运行代码和相关测试。
- 删除不适合项目的生成代码、注释和抽象。
- 保持 AI 辅助的 Pull Request 聚焦、可评审，不要提交未经检查的大规模改动。
- 能够在 review 中解释设计和实现。

AI 辅助代码与其他贡献遵守相同的兼容性、文档、测试和质量要求。

## 4. 获取帮助

需要协助或有问题，可以：

- 在 [Issues](https://github.com/RLinf/RPent/issues) 中报告 bug；
- 通过微信群联系维护者，入口见 [README](README.zh-CN.md)。

感谢你帮助 RPent 变得更加可靠、实用。
