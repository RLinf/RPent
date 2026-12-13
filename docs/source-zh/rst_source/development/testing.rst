测试与 CI
=========

RPent 的测试体系分为静态检查、离线 CPU 单元测试和端到端与重依赖测试三层。静态检查可在普通开发机上离线运行，完整离线 CPU 单元测试可在 Linux 上无 GPU 运行（单机器人子集不依赖 ``nono``），端到端与重依赖测试则需要对应外部依赖，或具备独立 NVIDIA GPU、EGL 及资产的主机。

本地运行测试
------------

本地运行离线测试
~~~~~~~~~~~~~~~~

运行全部离线测试前，先配置 :ref:`PyRUA 沙箱 <pyrua-sandbox>`\ ；PyRUA 相关单元测试需要 Linux 与 ``nono``\ ，缺少 ``nono`` 时会失败。仅运行单机器人离线测试子集（如 ``tests/unit_tests/robots/<name>``\ ）无需安装 ``nono``\ 。

安装 ``infra-unit_cpu``\ （包含模型服务单元测试所需的 CPU 版 PyTorch），再运行 pytest：

.. code-block:: bash

   ./rpent-install.sh install infra-unit_cpu --venv .venv-unit-cpu
   .venv-unit-cpu/bin/python -m pytest tests/unit_tests -v
   # 将 <name> 替换为 robots/ 下的机器人目录名（例如 libero、robocasa）。
   .venv-unit-cpu/bin/python -m pytest tests/unit_tests/robots/<name> -v

仓库布局检查与组件清单校验无需激活虚拟环境，直接执行：

.. code-block:: bash

   ./tests/tooling/run.sh layout
   ./rpent-install.sh check --all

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

测试分层与归属
--------------

RPent 按运行依赖划分三层验证，各类检查分别归入对应目录与入口，避免全部堆进 ``tests/unit_tests/``：

.. list-table::
   :header-rows: 1
   :widths: 24 28 48

   * - 层级
     - 位置 / 入口
     - 职责范围
   * - **静态检查**
     - ``static`` CI 任务 / ``pre-commit``
     - 全仓库扫描：仓库布局检查（``./tests/tooling/run.sh layout``）、组件清单校验（``./rpent-install.sh check --all``）、导入边界、代码格式与文档检查，不在 pytest 中重复扫描整个仓库。
   * - **CPU 单元测试**
     - ``tests/unit_tests/{rpent,robots,components,tooling}/``
     - 覆盖可离线在 CPU 上运行的逻辑，包括公开 API、CLI 与配置解析、协议序列化、状态机、坐标与数据变换、本地 RPC/MCP 通信、子进程启停与清理，以及 ``tests/tooling/`` 内部工具逻辑（在临时夹具上验证布局规则、CI 目标选择与 ``gpu_slots.py`` 文件锁；全仓库扫描由 ``static`` 任务执行）。不得在 CI 中静默跳过测试，仅在最外层 I/O、模型或硬件接口处使用轻量 Mock / Fake 或本地回环服务。
   * - **端到端与重依赖测试**
     - ``tests/e2e_tests/``
     - 依赖真实 ``rlinf``、``harbor``、仿真环境、模型权重或 GPU 的集成测试。声明式 GPU 套件放在 ``suites/*.toml``\ （通过 ``run_gpu_suite.sh`` 运行）；不依赖 GPU 的重依赖独立 pytest 模块（如 ``tests/e2e_tests/efe/test_harbor.py``）在安装目标组件与 ``infra-dev`` 的虚拟环境中直接用 ``pytest`` 运行。

``.agents/skills/`` 下的 agent 技能脚本由 ``.agents/skills/tests/`` 独立测试（在 ``static`` CI 任务中运行），不纳入 ``tests/unit_tests/``。

.. dropdown:: 单元测试编写规则与常见反例

   1. **禁止 CI 静默跳过**：

      - ``tests/unit_tests/`` 中不要对 ``infra-unit_cpu`` 未安装的外部包（如 ``rlinf``、``harbor``、``i2rt``）使用 ``pytest.importorskip``；需要这些包的测试放到 ``tests/e2e_tests/`` 或安装对应依赖的专用 CI 工作流中。
      - 不要在参数化测试函数内部写条件 ``pytest.skip(...)``；应收窄参数范围或拆分测试函数。

   2. **不要拼造假上游模块**：

      - 不要在测试中手抄上游库（如 ``rlinf``）的字段表拼成假 dataclass 再校验 RPent 配置；上游字段变化时这类测试依然通过，只会增加维护成本。
      - 若生产模块继承了含重依赖的外部基类、无法在 CPU 环境导入，应抽离纯逻辑或改用依赖注入，避免新增 ``sys.modules`` 临时占位模块。现有仿真子类中保留的最小基类占位属于历史过渡代码。

   3. **测公开接口，不测私有实现**：

      - 优先使用真实对象、``tmp_path``、本地回环服务、``TestModel`` / ``FunctionModel`` 以及实现公开接口的 Fake。
      - 通过公开构造函数或工厂方法创建对象，避免用 ``cls.__new__(cls)`` 绕过 ``__init__`` 并手动写入私有属性（如 ``._*``）。尚未解耦构造函数的存量测试暂不适用本条。
      - 不要用 ``monkeypatch`` 拦截内部步骤并抛出自定义异常来检查内部调用顺序。
      - 单个测试函数中若出现超过 **3 处** ``monkeypatch.setattr``，通常说明测试与内部实现耦合过紧，应优先改善生产代码的依赖注入边界。

   4. **验证实际行为，不抄写常量**：

      - 不要把源码中的常量集合或默认超时字典原样抄进测试做 ``==`` 比较，应验证默认值生效且显式传参能覆盖默认值。
      - 对包含时间戳、随机 ID、临时路径等动态字段的输出，只断言关心的关键字段，避免先逐项 ``pop(...)`` 再做整段字典对比。

   5. **Prompt 只测结构，不锁文案**：

      - Prompt 单元测试只验证模板渲染后没有未解析占位符，以及配置开关正确控制对应工具名或提示词片段的出现与隐藏；不要对自然语言句子逐句做子串断言。

   6. **公共测试只写一份，控制单文件体积**：

      - 所有机器人共用的检查（注册发现、``--help``、工具定义、基础配置校验）统一放在 ``tests/unit_tests/robots/`` 下参数化覆盖；``tests/unit_tests/robots/<name>/`` 只测该机器人专有逻辑。
      - 单个测试文件建议控制在 **400 行以内**。

新增机器人或模型所需测试
------------------------

接入新机器人或仿真环境
~~~~~~~~~~~~~~~~~~~~~~

在 ``robots/<name>/`` 下新增机器人（或同时在 ``components/sim/<name>/`` 下新增仿真环境）时，需补充以下两部分：

1. **离线 CPU 单元测试**\ （位于 ``tests/unit_tests/robots/<name>/``）：

   - 验证机器人注册、CLI 参数、配置解析、Prompt 组装与工具定义。
   - 使用轻量级本地测试服务替代真实仿真环境与模型，验证 CLI 执行、本地 RPC 通信与子进程正常退出。
   - 运行 ``./tests/tooling/run.sh layout``、``./rpent-install.sh check --all`` 与 ``pytest tests/unit_tests/rpent/install/test_catalog.py``，确认导入边界、``component.toml`` 组件清单及依赖冲突检查均通过。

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
      * - ``components/sim/<name>/``
        - ``tests/unit_tests/components/sim/<name>/``\ （仅服务于单个机器人的适配测试也可放在 ``tests/unit_tests/robots/<name>/``）
      * - ``components/tools/<name>/``
        - ``tests/unit_tests/components/tools/<name>/``
      * - ``tests/tooling/``
        - ``tests/unit_tests/tooling/``
      * - ``component.toml`` 依赖清单
        - 由 ``./tests/tooling/run.sh layout``、``./rpent-install.sh check --all`` 以及 ``tests/unit_tests/rpent/install/test_catalog.py`` 冲突检查共同校验

   编写测试时遵循以下约定：

   - 仅单个测试文件用到的辅助类与准备逻辑保留在当前测试文件内；多个测试文件共用的初始化逻辑再移至 ``conftest.py``。
   - 测试文件按被测模块或行为命名：默认使用 ``test_<module>.py``，本地 socket 或 HTTP 通信用 ``*_loopback.py``，服务启停与清理用 ``*_lifecycle.py``；避免按 PR 历史命名（如 ``test_review_regressions.py``）。
   - 安装器逻辑与仓库内 ``component.toml`` 的组件冲突校验统一放在 ``tests/unit_tests/rpent/install/``。

.. dropdown:: Simulator CI 选择与调度机制

   GitHub 在每次推送和 PR 时自动运行 CPU 单元测试，并在日志中输出代码行覆盖率。**Simulator CI** 按以下规则验证安装流程与 GPU 套件：

   - **触发与审批**：CI 会先根据改动文件筛选受影响的安装和 GPU 评测任务（PR 使用目标分支的 ``tests/tooling/ci_targets.py``），再按以下规则处理：

     - 改动不涉及安装或 GPU 评测时，PR 无需贴上 ``run-ci`` 标签即可直接通过（CPU 单元测试照常运行）。
     - 推送到 ``main`` 的提交直接运行。
     - 同仓库 PR 及仓库协作者（``OWNER``、``MEMBER`` 或 ``COLLABORATOR``）从 fork 提交的 PR，需取消草稿状态并贴上 ``run-ci`` 标签；贴上后，该作者的后续推送会自动重跑。
     - 外部贡献者从 fork 提交的 PR 需先取消草稿状态，由维护者贴上 ``run-ci`` 标签后立即运行；后续推送会停在 ``gpu-ci-approval`` 环境，等待维护者在 Actions 页面批准，PR 上的 ``run-ci`` 标签保持不变，无需重新贴上。
   - **安装与评测拆分**：任务拆分为组件级 ``install``\ （不占 GPU 槽位，通过 ``gpu_slots.py --kind install`` 控制安装并发）与用例级 ``eval``\ （``<suite>:<case>``）。GPU 槽位由 ``tests/tooling/gpu_slots.py`` 的本机 ``flock`` 槽位池按需分配（1 张或多张）。
   - **缓存环境复用**：改动涉及安装器、打包或 ``component.toml`` 依赖清单时，先执行干净环境的 ``install``。纯运行时代码改动会跳过 ``install``，直接复用按依赖哈希缓存的虚拟环境执行 ``eval``。
   - **按路径筛选**：修改 RLDX 运行时代码只触发 ``robocasa:rldx``，修改共享运行时代码触发全部 ``eval`` 用例，只改文档或单元测试不触发安装或 GPU 评测。

   每个 GPU 套件执行的都是有限步数的工具覆盖检查，不等同于环境原生 ``terminated`` 或评估器判定任务成功。套件通过公开 CLI 依次调用当前环境暴露的全部工具，并最终调用 ``finish``。
