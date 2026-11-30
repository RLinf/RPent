测试与 CI
=========

RPent 的测试体系分为离线 CPU 单元测试、仓库布局检查和声明式 GPU 端到端套件三层。离线单元测试与布局检查可在普通 CPU 开发机上直接运行；GPU 端到端套件需要具备独立 NVIDIA GPU、EGL 及对应资产的主机。

本地运行测试
------------

本地运行离线测试
~~~~~~~~~~~~~~~~

安装 ``infra-unit_cpu``\ （包含模型服务单元测试所需的 CPU 版 PyTorch），再运行 pytest：

.. code-block:: bash

   ./rpent-install.sh install infra-unit_cpu --venv .venv-unit-cpu
   .venv-unit-cpu/bin/python -m pytest tests/unit_tests -v
   # 将 <name> 替换为 robots/ 下的机器人目录名（例如 libero、robocasa）。
   .venv-unit-cpu/bin/python -m pytest tests/unit_tests/robots/<name> -v

仓库结构检查无需激活虚拟环境，直接执行：

.. code-block:: bash

   ./tests/tooling/run.sh layout

本地运行 GPU 套件
~~~~~~~~~~~~~~~~~

在具备独立 NVIDIA GPU、EGL 以及对应资产和权重的机器上，传入两个不存在的输出目录与虚拟环境目录运行套件。其中 ``<target>`` 为 ``tests/e2e_tests/suites/*.toml`` 的文件名（不含后缀，如 ``libero``、``libero-pro``、``robocasa``、``robotwin``）或 ``all``。单卡套件只需指定一个 GPU 编号（如 ``0``）；运行 ``robodojo`` 或 ``all`` 时需提供两张物理 GPU（如 ``0,1``）：

.. code-block:: bash

   export CUDA_VISIBLE_DEVICES=0  # 运行 robodojo 或 all 时改为两张卡，例如 0,1
   export MUJOCO_GL=egl
   export PYOPENGL_PLATFORM=egl

   bash tests/e2e_tests/run_gpu_suite.sh \
     <target> \
     /path/to/new-output-dir \
     /path/to/new-venv-root

套件失败时，可在 ``/path/to/new-output-dir`` 下查看各套件的 JUnit XML 报告、每个用例目录内的 ``env_server.log`` / 模型服务日志，以及 ``*-daemon-cleanup.txt`` 进程清理记录。

若需直接调试单个套件或用例，可先在同一个虚拟环境中同时安装目标机器人与 ``infra-dev``\ （例如 ``./rpent-install.sh install robot-libero infra-dev --venv .venv-libero-dev``）。随后设置 GPU 与 EGL 环境变量（资源不在默认 ``/mnt/public/rpent_shared`` 时另设 ``RPENT_SHARED_ROOT``），并通过 ``pytest -k`` 过滤表达式（如 ``pi05``、``rldx``）运行：

.. code-block:: bash

   CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
     RPENT_E2E_SUITE=<target> pytest tests/e2e_tests/test_suites.py -v -k <expression>

单元测试编写规范
----------------

RPent 的离线 CPU 单元测试遵循两项核心原则：

- **按依赖分层**：纯 CPU 单元测试只覆盖核心逻辑与共享契约，不依赖外部重栈（如 ``rlinf``、``harbor``、真实仿真器或模型权重），也不在默认 CI 中静默跳过测试。
- **只在外部边界使用替身**：只在最外层 IO、模型或硬件边界替换为轻量替身（如 ``FunctionModel`` / ``TestModel``、本地 loopback 服务或实现公开协议的 Fake），中间状态机、参数校验与调度逻辑全部执行真实代码。

测试分层与归属
~~~~~~~~~~~~~~

不同验证职责应归入对应层级，不混入 ``tests/unit_tests/``：

.. list-table::
   :header-rows: 1
   :widths: 24 28 48

   * - 层级
     - 位置 / 入口
     - 职责范围
   * - **静态门禁**
     - ``static`` CI 任务 / ``pre-commit``
     - 目录布局（``./tests/tooling/run.sh layout``）、组件清单校验（``./rpent-install.sh check --all``）、导入边界、代码格式与文档检查。不在 pytest 中重复扫描真实仓库。
   * - **产品单元测试**
     - ``tests/unit_tests/{rpent,robots,components,installs}/``
     - 离线 CPU 可运行的产品逻辑：公开 API、CLI/配置解析、协议序列化、状态机、坐标与数据变换、本地 loopback RPC/MCP 通信与子进程生命周期。
   * - **端到端与重依赖套件**
     - ``tests/e2e_tests/``
     - 依赖真实 ``rlinf``、``harbor``、仿真器、模型权重或 GPU 的集成与契约测试。

非产品辅助脚本（``.agents/skills/`` 脚本、linter 脚本与 CI 胶水逻辑）不编写 ``tests/unit_tests/`` 单元测试。``tests/unit_tests/tooling/`` 仅保留涉及 OS 并发等非平凡不变量的测试（如宿主机 GPU 槽位锁）。

六条编写规则
~~~~~~~~~~~~

1. **禁止 CI 静默跳过**：

   - ``tests/unit_tests/`` 中禁止对 ``infra-unit_cpu`` 未安装的外部包（如 ``rlinf``、``harbor``、``i2rt``）使用 ``pytest.importorskip``。需要这些外部包的测试应归入 ``tests/e2e_tests/`` 或显式独立环境任务。
   - 禁止在参数化测试函数内写条件 ``pytest.skip(...)``；应精确限定参数范围或拆分测试函数。

2. **禁止通过 ``sys.modules`` 伪造上游契约**：

   - 禁止在测试中手抄上游库（如 ``rlinf``）的字段表拼成假 dataclass 再校验 RPent 配置；上游变更时此类测试不会失败，只增加重复维护负担。
   - 若生产模块因继承外部重基类而无法在 CPU 下导入，应抽离纯逻辑或改用组合/依赖注入，而不是在测试中劫持 ``sys.modules``。

3. **测公开边界，不测私有实现**：

   - 优先使用真实对象、``tmp_path``、本地 loopback 传输、``TestModel`` / ``FunctionModel`` 以及实现公开协议的显式 Fake。
   - 禁止用 ``cls.__new__(cls)`` 绕过构造函数并手动挂载私有属性或方法（``._*``）。
   - 禁止通过 ``monkeypatch`` 截断内部步骤并抛自定义控制流异常来验证内部调用顺序。

4. **断言可观测行为与不变量**：

   - 禁止把源码常量集合或默认超时字典原样抄进测试做全量 ``==``；应验证其可观测行为（缺省生效、显式传参可覆盖）。
   - 对包含时间戳、随机 ID、临时路径等动态字段的输出，只断言契约字段，避免冗长的全量字典对比与 ``pop(...)`` 拼接。

5. **Prompt 只测结构，不锁措辞**：

   - Prompt 单元测试只验证模板渲染无未解析占位符，以及能力开关正确控制对应工具名或能力段的出现/消失；禁止对自然语言句子做批量子串断言。

6. **跨机器人契约只写一份，控制单文件复杂度**：

   - 所有机器人共享的契约（注册发现、``--help``、tool schema、基础配置校验）统一放在 ``tests/unit_tests/robots/`` 下参数化覆盖；``tests/unit_tests/robots/<name>/`` 只测该机器人专有逻辑。
   - 单个测试文件建议控制在 **300–400 行以内**；单个测试函数中出现超过 **3 处** ``monkeypatch.setattr`` 时，应优先改善生产代码的依赖注入边界。

新增机器人或模型所需测试
------------------------

接入新机器人或仿真环境
~~~~~~~~~~~~~~~~~~~~~~

在 ``robots/<name>/`` 下新增机器人（或同时在 ``components/sim/<name>/`` 下新增仿真环境）时，需补充以下两部分：

1. **离线 CPU 单元测试**\ （位于 ``tests/unit_tests/robots/<name>/``）：

   - 验证机器人注册、CLI 参数、配置解析、Prompt 组装与工具定义。
   - 使用轻量级本地测试服务替代真实仿真环境与模型，验证 CLI 执行、本地 RPC 通信与子进程正常退出。
   - 运行 ``./tests/tooling/run.sh layout`` 与 ``tests/unit_tests/installs/``，确认 ``component.toml`` 与导入边界通过校验。

2. **GPU 端到端套件**\ （新增 ``tests/e2e_tests/suites/<name>.toml``，参考同目录的 ``robocasa.toml`` 或 ``libero.toml``）：

   CI 会自动发现 ``suites/*.toml``，无需修改脚本或工作流：

   - 填写 ``component`` 指定安装组件，并在 ``[[cases]]`` 中为每个动作模型后端写一条用例（共用参数和环境变量放 ``base_args`` / ``env``）。
   - 资产、权重和解释器直接写 ``assets/...``、``models/...``、``venvs/...`` 相对路径，卡号用 ``{gpu}`` 占位；路径缺失时自动跳过该用例。
   - 可选填 ``action_tool`` 与 ``action_count_field`` 验证动作真正执行；有特殊安装收尾或独立服务需求时，再按需补充 ``[setup]`` 或 ``[cases.sidecar]``。

完整的机器人接入步骤见 :doc:`add_robot`。

接入新模型
~~~~~~~~~~

在 ``components/models/<name>/`` 下新增动作模型或感知模型时，需补充以下两部分：

1. **离线 CPU 单元测试**\ （位于 ``tests/unit_tests/components/models/``，特定机器人的适配逻辑位于 ``tests/unit_tests/robots/<robot>/``）：

   - 验证配置校验、启动参数检查，以及 RPent 物理量与模型输入输出之间的格式转换。
   - 使用轻量级测试后端验证本地 HTTP/socket 通信，包括多会话隔离、reset、错误处理与 worker 正常退出。

2. **GPU 端到端用例**\ （加入对应机器人的 ``tests/e2e_tests/suites/<robot>.toml``）：

   - 新增一条 ``[[cases]]``，填写该后端的 CLI 参数与共享目录下的资源相对路径。
   - 缺少权重、解释器或 endpoint 时会自动跳过对应用例，不影响同套件内其他用例。

完整的动作模型接入步骤见 :doc:`add_action_model`。

参考细节
--------

.. dropdown:: 校验组件清单（``list``、``check``、``--resolve``）

   在安装前列出源码目录中的全部组件，并校验组件清单配置：

   .. code-block:: bash

      ./rpent-install.sh list
      ./rpent-install.sh check --all

   ``check`` 不下载依赖，仅根据清单计算组件依赖集合，检查 Python 版本范围、固定版本冲突及互斥规则。同时指定多个组件名可检查它们能否共用同一环境。

   添加 ``--resolve`` 会调用 ``uv pip compile`` 验证 Linux ``x86_64`` 依赖能否正常解析，并在检查后清理临时文件。目标平台默认为 ``manylinux_2_31``；若包含 ``sim-robodojo`` 等需要更高 glibc 版本的组件，则自动升至 ``manylinux_2_35``。检查包含 ``nvidia-curobo`` 的环境时，需在已设置 ``CUDA_HOME`` 的 Linux 主机上运行。

.. dropdown:: 测试目录结构与命名约定

   ``tests/`` 包含三个顶层目录：

   .. list-table::
      :header-rows: 1
      :widths: 26 74

      * - 目录
        - 职责
      * - ``tests/unit_tests/``
        - 离线 CPU 单元测试，无需 GPU、仿真环境或模型权重。不启动真实服务，使用轻量级内存模拟对象验证接口、配置解析、数据格式转换与进程清理。
      * - ``tests/tooling/``
        - 独立检查脚本，无需安装 Python 环境即可运行，用于校验目录结构、``component.toml`` 依赖清单与模块导入边界。
      * - ``tests/e2e_tests/``
        - 声明式 GPU 端到端测试套件（``suites/*.toml``）与通用运行脚本（``run_gpu_suite.sh``），通过公开 CLI 依次覆盖当前环境暴露的全部工具。

   单元测试目录与源码目录保持对应：

   .. list-table::
      :header-rows: 1
      :widths: 36 64

      * - 源码目录
        - 单元测试目录
      * - ``rpent/<module>``
        - ``tests/unit_tests/rpent/<module>/``
      * - ``robots/<name>/``
        - ``tests/unit_tests/robots/<name>/``
      * - ``components/models/<name>/``
        - ``tests/unit_tests/components/models/``
      * - ``components/tools/<name>/``
        - ``tests/unit_tests/components/tools/``
      * - ``tests/tooling/``
        - ``tests/unit_tests/tooling/``\ （仅保留 OS/并发类核心逻辑测试如 ``gpu_slots.py``；不为 linter 或 CI 胶水脚本写单测）
      * - ``component.toml`` 依赖清单
        - 由 ``./tests/tooling/run.sh layout``、``./rpent-install.sh check --all`` 以及 ``tests/unit_tests/installs/`` 冲突检查共同校验

   编写测试时遵循以下约定：

   - 仅单个测试文件用到的辅助类与准备逻辑保留在当前测试文件内；多个测试文件共用的初始化逻辑再移至 ``conftest.py``。
   - 测试文件按被测模块或行为命名：默认使用 ``test_<module>.py``，本地端口或 HTTP 通信用 ``*_loopback.py``，服务启停与清理用 ``*_lifecycle.py``；避免按 PR 历史命名（如 ``test_review_regressions.py``）。
   - ``tests/unit_tests/rpent/install/`` 使用临时目录验证安装器自身逻辑；针对仓库内 ``component.toml`` 的组件冲突校验放在 ``tests/unit_tests/installs/``。

.. dropdown:: Simulator CI 选择与调度机制

   GitHub 在每次推送和 PR 时自动运行 CPU 单元测试，并在日志中输出代码行覆盖率。**Simulator CI** 按以下规则验证安装流程与 GPU 套件：

   - **触发与门禁**：在提交合入 ``main`` 或非草稿 PR 贴上 ``run-ci`` 标签时运行。未贴标签或仍为草稿的 PR 会在选择阶段拦截；fork PR 推送新提交后需重新贴上 ``run-ci`` 标签。
   - **安装与评测拆分**：任务拆分为组件级 ``install``\ （不占 GPU 槽位，通过 ``gpu_slots.py --kind install`` 控制安装并发）与用例级 ``eval``\ （``<suite>:<case>``）。GPU 槽位由 ``tests/tooling/gpu_slots.py`` 的本机 ``flock`` 槽位池按需分配（1 张或多张）。
   - **缓存环境复用**：改动涉及安装器、打包或 ``component.toml`` 依赖清单时，先执行干净环境的 ``install``。纯运行时代码改动会跳过 ``install``，直接复用按依赖哈希缓存的虚拟环境执行 ``eval``。
   - **按路径精准筛选**：贴上 ``run-ci`` 后，修改 RLDX 运行时代码只触发 ``robocasa:rldx``，修改共享运行时代码触发全部 ``eval`` 用例，只改文档则跳过 GPU 测试并直接通过。

   每个 GPU 套件执行的都是有限步数的工具覆盖检查，不等同于环境原生 ``terminated`` 或评估器判定任务成功。套件通过公开 CLI 依次调用当前环境暴露的全部工具，并最终调用 ``finish``。
