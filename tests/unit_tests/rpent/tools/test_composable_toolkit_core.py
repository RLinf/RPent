# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Contract tests for PR 1A: composable Toolkit, 3-axis ToolSpec, lock-group scheduling, MCP fidelity, and CodePolicyTools."""

from __future__ import annotations

import asyncio
import importlib.util
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.planner.utils.http_mcp_server import build_mcp_server
from rpent.tools import (
    BaseToolProvider,
    CameraMetadata,
    Toolkit,
    ToolResult,
    ToolSpec,
    current_tool_operation,
    tool,
)
from rpent.tools.execution import ToolCancelled, ToolScheduler
from rpent.tools.mcp_tools import McpToolProvider, _registered_tool
from rpent.utils.mcp_servers import McpServerSpec


def test_core_tools_import_purity_in_clean_subprocess() -> None:
    """Importing rpent.tools core modules must not pull heavy optional packages, and observation.py shim is gone."""
    assert importlib.util.find_spec("rpent.tools.observation") is None
    code = (
        "import sys\n"
        "import rpent.tools\n"
        "import rpent.tools.base\n"
        "import rpent.tools.execution\n"
        "import rpent.tools.media\n"
        "import rpent.tools.protocol\n"
        "import rpent.tools.toolkit\n"
        "import rpent.tools.mcp_tools\n"
        "forbidden = ('PIL', 'scipy', 'pydantic_ai', 'torch', 'components', 'robots')\n"
        "loaded = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]\n"
        "assert not loaded, f'Forbidden imports pulled by rpent.tools: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_tool_spec_invariants_and_wrap_preserves_defaults_and_args_schema() -> None:
    # Valid live sensor capture: readonly=True, exclusive=True, lock_group="robot", observation_mode="full"
    @tool(
        readonly=True,
        exclusive=True,
        lock_group="robot",
        observation_mode="full",
    )
    def live_observe() -> ToolResult:
        """Capture a live robot observation."""
        return ToolResult(data={"ok": True})

    assert live_observe.readonly is True
    assert live_observe.exclusive is True
    assert live_observe.lock_group == "robot"
    assert live_observe.observation_mode == "full"
    assert live_observe.may_have_side_effects_on_error is False
    assert live_observe.mcp_annotations() == {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    }

    # may_have_side_effects_on_error defaults to True ONLY for non-readonly lock_group="robot".
    @tool(readonly=False, lock_group="robot")
    def robot_write() -> ToolResult:
        return ToolResult(data={})

    @tool(readonly=False, lock_group="workspace")
    def workspace_write() -> ToolResult:
        return ToolResult(data={})

    @tool(readonly=False, lock_group=None)
    def digital_write() -> ToolResult:
        return ToolResult(data={})

    assert robot_write.may_have_side_effects_on_error is True
    assert workspace_write.may_have_side_effects_on_error is False
    assert digital_write.may_have_side_effects_on_error is False
    assert digital_write.exclusive is False
    assert digital_write.observation_mode == "none"

    # Reject empty ToolSpec name, non-bool annotation flags, and contradictory readonly + destructive.
    with pytest.raises(ValueError, match="non-empty"):
        ToolSpec(
            name="   ",
            description="",
            _input_schema={"type": "object", "properties": {}},
        )
    with pytest.raises(ValueError, match="bool or None"):
        ToolSpec(
            name="bad_flag",
            description="",
            _input_schema={"type": "object", "properties": {}},
            destructive=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="destructive=True"):

        @tool(
            readonly=True,
            lock_group="workspace",
            observation_mode="none",
            destructive=True,
        )
        def bad_ro_destructive() -> ToolResult:
            return ToolResult(data={})

    # wrap() keeps args_schema when combined with description (no elif bug).
    class _AltArgs(BaseModel):
        value: int

    wrapped_both = robot_write.wrap(description="Updated", args_schema=_AltArgs)
    assert wrapped_both.description == "Updated"
    assert wrapped_both.args_schema is _AltArgs

    # wrap(lock_group="workspace") on default @tool re-derives observation_mode="none" cleanly.
    moved_ws = robot_write.wrap(lock_group="workspace")
    assert moved_ws.lock_group == "workspace"
    assert moved_ws.exclusive is True
    assert moved_ws.observation_mode == "none"
    assert moved_ws.may_have_side_effects_on_error is False

    # Chained wrap(preserve_result=True).wrap(readonly=True, parallel_batchable=True) works.
    chained = robot_write.wrap(preserve_result=True).wrap(
        readonly=True, parallel_batchable=True
    )
    assert chained.readonly is True
    assert chained.exclusive is False
    assert chained.observation_mode == "none"
    assert chained.parallel_batchable is True

    # wrap(readonly=True) on a destructive MCP tool clears inherited destructive=True cleanly.
    remote_del = _registered_tool(
        McpServerSpec(name="db", url="http://127.0.0.1:9999/mcp"),
        SimpleNamespace(
            name="del",
            description="Delete",
            inputSchema={"type": "object", "properties": {}},
            annotations={"destructiveHint": True},
        ),
        published_name="db__del",
        sync_with_robot=False,
    )
    assert remote_del.mcp_annotations()["destructiveHint"] is True
    ro_wrapped = remote_del.wrap(readonly=True)
    assert ro_wrapped.readonly is True
    assert ro_wrapped.mcp_annotations()["destructiveHint"] is False

    # Explicit exclusive=True still rejects lock_group=None until overridden.
    @tool(readonly=False, exclusive=True, lock_group="robot", observation_mode="auto")
    def explicit_act() -> ToolResult:
        return ToolResult(data={})

    with pytest.raises(ValueError, match="exclusive=True"):
        explicit_act.wrap(lock_group=None)
    unlocked = explicit_act.wrap(
        lock_group=None, exclusive=False, observation_mode="none"
    )
    assert unlocked.exclusive is False
    assert unlocked.observation_mode == "none"

    # Reject unknown/blank lock_group, exclusive=True with lock_group=None, and non-robot observation capture.
    for bad_lock in ("robto", "   "):
        with pytest.raises(ValueError, match="lock_group"):
            ToolSpec(
                name="bad_lock",
                description="",
                _input_schema={"type": "object", "properties": {}},
                lock_group=bad_lock,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="lock_group"):
        ToolScheduler().acquire(readonly=False, lock_group="robto")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exclusive=True"):
        ToolSpec(
            name="bad_unlocked_exclusive",
            description="",
            _input_schema={"type": "object", "properties": {}},
            exclusive=True,
            lock_group=None,
        )
    with pytest.raises(ValueError, match="exclusive=True"):
        ToolScheduler().acquire(exclusive=True, lock_group=None)
    with pytest.raises(ValueError, match="lock_group='robot'"):
        ToolSpec(
            name="bad_workspace_capture",
            description="",
            _input_schema={"type": "object", "properties": {}},
            readonly=False,
            lock_group="workspace",
            observation_mode="full",
        )
    with pytest.raises(ValueError, match="lock_group='robot'"):
        ToolSpec(
            name="bad_parallel_capture",
            description="",
            _input_schema={"type": "object", "properties": {}},
            readonly=True,
            exclusive=False,
            lock_group="robot",
            observation_mode="full",
        )


def test_execute_readonly_batch_lock_groups_and_positional_budget_order() -> None:
    """Workspace batches sync with workspace writes, unlocked batches skip robot lock, and budgets stay positional."""
    robot_entered = threading.Event()
    release_robot = threading.Event()
    ws_write_entered = threading.Event()
    release_ws_write = threading.Event()
    ws_read_entered = threading.Event()

    @tool(readonly=False, lock_group="robot", observation_mode="none")
    def robot_move() -> ToolResult:
        robot_entered.set()
        assert release_robot.wait(5)
        return ToolResult(data={"ok": True})

    @tool(readonly=False, lock_group="workspace", observation_mode="none")
    def ws_write() -> ToolResult:
        ws_write_entered.set()
        assert release_ws_write.wait(5)
        return ToolResult(data={"written": True})

    @tool(
        readonly=True,
        lock_group="workspace",
        observation_mode="none",
        parallel_batchable=True,
    )
    def ws_read(tag: str) -> ToolResult:
        ws_read_entered.set()
        return ToolResult(data={"tag": tag})

    @tool(
        readonly=True,
        lock_group="robot",
        observation_mode="none",
        parallel_batchable=True,
    )
    def robot_read(tag: str) -> ToolResult:
        return ToolResult(data={"robot": tag})

    @tool(
        readonly=True,
        lock_group=None,
        observation_mode="none",
        parallel_batchable=True,
    )
    def digital_read(tag: str) -> ToolResult:
        return ToolResult(data={"digital": tag})

    tk = Toolkit(memory=None)
    tk.add_tools((robot_move, ws_write, ws_read, robot_read, digital_read))
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            move_fut = pool.submit(tk.execute_tool, "robot_move", {})
            assert robot_entered.wait(3)

            digital_res = pool.submit(
                tk.execute_readonly_batch,
                [("digital_read", {"tag": "a"}), ("digital_read", {"tag": "b"})],
            ).result(timeout=3)
            assert [r.data for r in digital_res] == [{"digital": "a"}, {"digital": "b"}]

            ws_write_fut = pool.submit(tk.execute_tool, "ws_write", {})
            assert ws_write_entered.wait(3)
            ws_batch_fut = pool.submit(
                tk.execute_readonly_batch,
                [("ws_read", {"tag": "x"})],
            )
            assert not ws_read_entered.wait(0.15)
            release_ws_write.set()
            assert ws_write_fut.result(timeout=3).data == {"written": True}
            assert ws_batch_fut.result(timeout=3)[0].data == {"tag": "x"}

            release_robot.set()
            assert move_fut.result(timeout=3).data == {"ok": True}

        # Alternating lock groups obey positional budget order (indices 0 & 1 admitted, index 2 rejected).
        tk.set_tool_budget(2)
        ordered = tk.execute_readonly_batch(
            [
                ("ws_read", {"tag": "first"}),
                ("robot_read", {"tag": "second"}),
                ("ws_read", {"tag": "third"}),
            ]
        )
        assert ordered[0].data == {"tag": "first"}
        assert ordered[1].data == {"robot": "second"}
        assert ordered[2].is_error and ordered[2].data["code"] == "tool_limit"
    finally:
        release_robot.set()
        release_ws_write.set()
        tk.close()


def test_mount_validation_casefold_freeze_and_concurrent_close() -> None:
    """Uniform casefold checks, mount validation, freeze(), and concurrent close() waiting for provider teardown."""
    closed: list[str] = []
    close_started = threading.Event()
    release_close = threading.Event()
    entered = threading.Event()
    release = threading.Event()

    class _Provider(BaseToolProvider):
        def __init__(
            self, name: str, *, fail_close: bool = False, slow_close: bool = False
        ) -> None:
            super().__init__(name)
            self._fail = fail_close
            self._slow_close = slow_close

        @tool(readonly=True, lock_group=None, observation_mode="none")
        def alpha(self) -> ToolResult:
            return ToolResult(data={"v": "alpha"})

        @tool(readonly=False, lock_group="robot", observation_mode="none")
        def slow(self) -> ToolResult:
            entered.set()
            assert release.wait(5)
            return ToolResult(data={"v": "slow"})

        def close(self) -> None:
            if self._slow_close:
                close_started.set()
                assert release_close.wait(5)
            closed.append(self.name)
            if self._fail:
                raise RuntimeError("boom")

    tk = Toolkit(memory=None, action_model_available=False, include_common_tools=False)
    p1 = _Provider("first", slow_close=True)
    p2 = _Provider("second", fail_close=True)
    assert tk.mount(p1) == ("alpha", "slow")
    assert tk.mount(p2, prefix="aux", include=("alpha",)) == ("aux_alpha",)

    # Reject bare str in include/exclude, non-str sep, unknown exclude, bool budget, and casefold collision.
    with pytest.raises(TypeError, match="collection of tool names"):
        tk.mount(_Provider("bad"), include="alpha")
    with pytest.raises(TypeError, match="sep"):
        tk.mount(_Provider("bad"), prefix="x", sep=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alhpa"):
        tk.mount(_Provider("bad"), exclude=["alhpa"])
    with pytest.raises(ValueError, match="max_turns"):
        tk.set_tool_budget(True)

    @tool(readonly=True, lock_group=None, name="ALPHA")
    def upper_alpha() -> ToolResult:
        return ToolResult(data={})

    with pytest.raises(ValueError, match="already registered"):
        tk.add_tool(upper_alpha)

    @tool(readonly=False, requires_action_model=True)
    def am_only() -> ToolResult:
        return ToolResult(data={})

    with pytest.raises(ValueError, match="requires an active action model"):
        tk.replace_tool("alpha", am_only)
    assert tk.get_tool("alpha") is not None

    # freeze() locks manifest against subsequent mutations.
    tk_frozen = Toolkit(memory=None, include_common_tools=False)
    tk_frozen.mount(_Provider("p"))
    manifest = tk_frozen.freeze()
    assert tk_frozen.is_frozen is True
    assert [t.name for t in manifest] == ["alpha", "slow"]
    with pytest.raises(RuntimeError, match="frozen"):
        tk_frozen.mount(_Provider("late"), prefix="late")
    with pytest.raises(RuntimeError, match="frozen"):
        tk_frozen.remove_tool("alpha")
    tk_frozen.close()
    assert closed == ["p"]
    closed.clear()

    # Concurrent close() must wait for BOTH active calls AND slow provider.close() teardown.
    with ThreadPoolExecutor(max_workers=3) as pool:
        slow_fut = pool.submit(tk.execute_tool, "slow", {})
        assert entered.wait(3)
        close1 = pool.submit(tk.close)
        with tk._scheduler.condition:
            assert tk._scheduler.condition.wait_for(
                lambda: tk._scheduler.closed, timeout=3
            )
        with pytest.raises(RuntimeError, match="closed"):
            tk.mount(_Provider("leaked"), prefix="leaked")
        release.set()
        slow_fut.result(timeout=3)
        assert close_started.wait(3)
        close2 = pool.submit(tk.close)
        assert not close2.done()
        release_close.set()
        close1.result(timeout=3)
        close2.result(timeout=3)

    assert closed == ["second", "first"]


def test_direct_mount_mcp_provider_decoupled_tracking_and_safe_defaults(
    monkeypatch,
) -> None:
    """MCP server deduplication respects include filters, uses safe robot-uncertainty defaults, and clears cache on close."""
    discovered_servers: list[str] = []

    def fake_list(spec: McpServerSpec) -> list[Any]:
        discovered_servers.append(spec.name)
        return [
            SimpleNamespace(
                name="Lookup",
                description="Query DB",
                inputSchema={
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                },
                annotations=SimpleNamespace(readOnlyHint=True),
            )
        ]

    monkeypatch.setattr("rpent.tools.mcp_tools.list_remote_tools", fake_list)
    spec_a = McpServerSpec(name="lims", url="http://127.0.0.1:9999/mcp")
    spec_b = McpServerSpec(name="inventory", url="http://127.0.0.1:9998/mcp")

    tk = Toolkit(memory=None)
    try:
        provider = McpToolProvider([spec_a, spec_b])
        # Mount only spec_a's tool; spec_b must NOT be poisoned as already registered.
        assert tk.mount(provider, include=("lims__Lookup",)) == ("lims__Lookup",)
        assert discovered_servers == ["lims", "inventory"]
        lookup_decl = tk.get_tool("lims__Lookup")
        assert lookup_decl is not None
        # readOnlyHint=True with omitted idempotentHint defaults idempotentHint to True.
        assert lookup_decl.mcp_annotations()["idempotentHint"] is True
        assert lookup_decl.may_have_side_effects_on_error is False

        # Auto-attaching [spec_a, spec_b] skips spec_a and attaches spec_b cleanly.
        assert tk.add_mcp_servers([spec_a, spec_b]) == ("inventory__Lookup",)
        assert discovered_servers == ["lims", "inventory", "inventory"]

        # Unannotated sync_with_robot=False MCP tool never marks robot episode state uncertain.
        unannotated = _registered_tool(
            spec_a,
            SimpleNamespace(
                name="read_meter",
                description="Read meter",
                inputSchema={"type": "object", "properties": {}},
                annotations=None,
            ),
            published_name="lims__read_meter",
            sync_with_robot=False,
        )
        assert unannotated.lock_group is None
        assert unannotated.exclusive is False
        assert unannotated.may_have_side_effects_on_error is False
        assert unannotated.mcp_annotations()["destructiveHint"] is True
    finally:
        tk.close()
    assert provider._cached_tools is None


def test_code_policy_isolation_passthrough_batch_lock_and_close() -> None:
    """CodePolicyTools validates before freezing, preserves lock groups on batch passthrough, keeps MCP images, and closes own providers."""
    robot_entered = threading.Event()
    release_robot = threading.Event()
    robot_batch_entered = threading.Event()
    png_a = b"\x89PNG\r\n\x1a\n" + b"a" * 20
    png_b = b"\x89PNG\r\n\x1a\n" + b"b" * 20

    @tool(readonly=False, lock_group="robot", observation_mode="none")
    def move(x: float) -> ToolResult:
        robot_entered.set()
        assert release_robot.wait(5)
        return ToolResult.from_images(
            data={"x": x, "images": ["head", "wrist"]},
            images=[
                (
                    png_a,
                    CameraMetadata(
                        camera="head", step=0, image_shape=(4, 4), is_primary=True
                    ),
                ),
                (
                    png_b,
                    CameraMetadata(
                        camera="wrist", step=0, image_shape=(4, 4), is_primary=False
                    ),
                ),
            ],
        )

    @tool(
        readonly=True,
        lock_group="robot",
        observation_mode="none",
        parallel_batchable=True,
    )
    def robot_probe() -> ToolResult:
        robot_batch_entered.set()
        return ToolResult(data={"probed": True})

    @tool(
        readonly=False,
        lock_group=None,
        observation_mode="none",
    )
    def ext__meter() -> ToolResult:
        return ToolResult(data={"watts": 42})

    @tool(
        readonly=True,
        lock_group=None,
        observation_mode="none",
        parallel_batchable=True,
    )
    def lims__query(sample: str) -> ToolResult:
        return ToolResult(data={"sample": sample, "ok": True})

    # Invalid CodePolicyTools args must NOT freeze the caller's inner toolkit.
    unfrozen = Toolkit(memory=None)
    unfrozen.add_tools((move, ext__meter, lims__query))
    with pytest.raises(ValueError, match="Unknown passthrough"):
        CodePolicyTools(unfrozen, output_dir=None, passthrough_tools=("typo",))
    assert unfrozen.is_frozen is False
    with pytest.raises(ValueError, match="include_images=False"):
        CodePolicyTools(
            unfrozen, output_dir=None, include_images=False, image_delivery="all"
        )
    assert unfrozen.is_frozen is False

    # Calling an unannotated lock_group=None MCP tool after move() does NOT wipe camera images,
    # and diskless execution sets source_file=None.
    cp_default = CodePolicyTools(
        unfrozen, output_dir=None, image_delivery="primary_only"
    )
    try:
        assert unfrozen.is_frozen is True
        release_robot.set()
        cell_out = cp_default.execute_tool(
            "python",
            {
                "code": "robo.move(x=0.5)\nres = robo.ext__meter()\nassert res['watts'] == 42"
            },
        )
        assert not cell_out.is_error
        assert cell_out.data["source_file"] is None
        assert len(cell_out.images) == 1
        assert [meta.camera for _, meta in cell_out.iter_images()] == ["head"]
    finally:
        cp_default.close()
        unfrozen.close()

    # Passthrough batch respects lock_group="robot" vs active python cell, honors latch_finish,
    # and CodePolicyTools.close() closes its own mounted providers.
    release_robot.clear()
    robot_entered.clear()
    inner = Toolkit(memory=None)
    inner.add_tools((move, robot_probe, lims__query))
    inner.freeze()

    own_closed: list[str] = []

    class _OwnProvider(BaseToolProvider):
        def __init__(self) -> None:
            super().__init__("own")

        @tool(
            readonly=True,
            lock_group=None,
            observation_mode="none",
            parallel_batchable=True,
        )
        def local_info(self) -> ToolResult:
            return ToolResult(data={"local": True})

        def close(self) -> None:
            own_closed.append(self.name)

    cp = CodePolicyTools(
        inner,
        output_dir=None,
        passthrough_tools=("lims__query", "robot_probe"),
        latch_finish=True,
    )
    cp.mount(_OwnProvider())
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            cell_fut = pool.submit(
                cp.execute_tool, "python", {"code": "robo.move(x=0.2)"}
            )
            assert robot_entered.wait(3)
            # Unlocked passthrough tool runs concurrently while python holds robot lock.
            assert pool.submit(
                cp.execute_tool, "lims__query", {"sample": "tube-1"}
            ).result(timeout=3).data == {"sample": "tube-1", "ok": True}
            # Robot-locked passthrough batch MUST wait until python releases robot lock.
            robot_batch_fut = pool.submit(
                cp.execute_readonly_batch, [("robot_probe", {})]
            )
            assert not robot_batch_entered.wait(0.15)
            release_robot.set()
            assert not cell_fut.result(timeout=3).is_error
            assert robot_batch_fut.result(timeout=3)[0].data == {"probed": True}

        # Mixed local + passthrough readonly batch executes cleanly.
        mixed = cp.execute_readonly_batch(
            [("local_info", {}), ("lims__query", {"sample": "s2"})]
        )
        assert [r.data for r in mixed] == [
            {"local": True},
            {"sample": "s2", "ok": True},
        ]

        # latch_finish blocks both single and batched passthrough calls with already_finished.
        cp.execute_tool(
            "python", {"code": "robo.finish(status='success', summary='done')"}
        )
        assert (
            cp.execute_tool("lims__query", {"sample": "late"}).data["code"]
            == "already_finished"
        )
        batch_after = cp.execute_readonly_batch([("lims__query", {"sample": "late"})])
        assert batch_after[0].data["code"] == "already_finished"
    finally:
        release_robot.set()
        cp.close()
        inner.close()
    assert own_closed == ["own"]


def test_image_delivery_cancel_in_get_env_state_and_observation_readers(
    tmp_path,
) -> None:
    """Verify 4-value image delivery, ToolCancelled during get_env_state, combined image reconciliation, and read_observation."""
    from rpent.memory import MemoryManager
    from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
    from rpent.utils.logging import scoped_output_dir

    png_a = b"\x89PNG\r\n\x1a\n" + b"a" * 20
    png_b = b"\x89PNG\r\n\x1a\n" + b"b" * 20
    png_overlay = b"\x89PNG\r\n\x1a\n" + b"o" * 20

    # Workspace write_text_file has may_have_side_effects_on_error=False and is rejected by execute_host_tool.
    with scoped_output_dir(tmp_path):
        mem = MemoryManager(tmp_path / "mem", memory_access="inbox_write")
        tk_mem = Toolkit(memory=mem)
        write_decl = tk_mem.get_tool("write_text_file")
        assert write_decl is not None
        assert write_decl.readonly is False
        assert write_decl.lock_group == "workspace"
        assert write_decl.may_have_side_effects_on_error is True
        cp_mem = CodePolicyTools(tk_mem, output_dir=None)
        with pytest.raises(ValueError, match="readonly"):
            cp_mem.execute_host_tool(
                "write_text_file", {"path": "x.txt", "content": "hi"}
            )
        cp_mem.close()
        tk_mem.close()

    # Combined native tool_image + observed images reconcile cleanly, and ToolCancelled inside get_env_state is preserved.
    class _ObsToolkit(Toolkit):
        def __init__(self, delivery: str = "primary_only") -> None:
            self.cancel_on_capture = False
            self.saw_operation = False
            super().__init__(
                memory=None,
                include_common_tools=False,
                image_delivery=delivery,  # type: ignore[arg-type]
            )

        def get_env_state(
            self,
            *,
            command: dict[str, Any],
            result: dict[str, Any],
            elapsed_s: float,
        ) -> ToolResult:
            del command, result, elapsed_s
            self.saw_operation = current_tool_operation() is not None
            if self.cancel_on_capture:
                raise ToolCancelled("cancelled in capture")
            return ToolResult.from_images(
                data={
                    "step": 1,
                    "images": ["head", "wrist"],
                    "camera_images": {"head": "h.png", "wrist": "w.png"},
                },
                images=[
                    (
                        png_a,
                        CameraMetadata(
                            camera="head",
                            step=1,
                            image_shape=(4, 4),
                            is_primary=True,
                            kind="observation_image",
                        ),
                    ),
                    (
                        png_b,
                        CameraMetadata(
                            camera="wrist",
                            step=1,
                            image_shape=(4, 4),
                            is_primary=False,
                            kind="observation_image",
                        ),
                    ),
                ],
            )

        @tool(readonly=False, lock_group="robot", observation_mode="auto")
        def move_with_overlay(self) -> ToolResult:
            return ToolResult.from_images(
                data={"ok": True},
                images=[
                    (
                        png_overlay,
                        CameraMetadata(
                            camera="wrist",
                            step=1,
                            image_shape=(4, 4),
                            role="overlay",
                            kind="tool_image",
                        ),
                    )
                ],
            )

        @tool(readonly=True, lock_group="robot", observation_mode="none")
        def observe(self) -> ToolResult:
            return ToolResult.from_images(
                data={
                    "images": ["head", "wrist"],
                    "camera_images": {"head": "h.png", "wrist": "w.png"},
                },
                images=[
                    (
                        png_a,
                        CameraMetadata(
                            camera="head",
                            step=1,
                            image_shape=(4, 4),
                            is_primary=True,
                            kind="observation_image",
                        ),
                    ),
                    (
                        png_b,
                        CameraMetadata(
                            camera="wrist",
                            step=1,
                            image_shape=(4, 4),
                            is_primary=False,
                            kind="observation_image",
                        ),
                    ),
                ],
            )

    tk_primary = _ObsToolkit("primary_only")
    tk_primary.add_tools((tk_primary.move_with_overlay, tk_primary.observe))
    res = tk_primary.execute_tool("move_with_overlay", {})
    assert tk_primary.saw_operation is True
    # Keeps native tool_image + primary observation image; reconciles observed metadata without wrist poisoning.
    assert [meta.kind for _, meta in res.iter_images()] == [
        "tool_image",
        "observation_image",
    ]
    assert res.data["images"] == ["head"]
    assert res.data["camera_images"] == {"head": "h.png"}

    # read_observation preserves ALL images for "observe" under primary_only (no double filtering),
    # and max_images=0 reconciles metadata cleanly.
    obs_all = tk_primary.read_observation()
    assert obs_all is not None and len(obs_all[1].images) == 2
    obs_zero = tk_primary.read_observation(max_images=0)
    assert obs_zero is not None and obs_zero[1].images == []
    assert obs_zero[1].data["images"] == []
    assert obs_zero[1].data["camera_images"] == {}

    # refresh_observation honors image_delivery.
    refreshed = tk_primary.refresh_observation()
    assert len(refreshed.images) == 1
    assert refreshed.data["images"] == ["head"]

    # ToolCancelled inside get_env_state preserves tool_cancelled/interrupted and filters native images.
    tk_none = _ObsToolkit("none")
    tk_none.add_tool(tk_none.move_with_overlay)
    tk_none.cancel_on_capture = True
    cancelled = tk_none.execute_tool("move_with_overlay", {})
    assert cancelled.data["code"] == "tool_cancelled"
    assert cancelled.data["interrupted"] is True
    assert cancelled.images == []

    # tool_only drops observation images while keeping tool_image.
    tk_tool_only = _ObsToolkit("tool_only")
    tk_tool_only.add_tool(tk_tool_only.move_with_overlay)
    tool_only_res = tk_tool_only.execute_tool("move_with_overlay", {})
    assert [meta.kind for _, meta in tool_only_res.iter_images()] == ["tool_image"]
    assert tool_only_res.data["images"] == []
    assert tool_only_res.data["camera_images"] == {}

    tk_primary.close()
    tk_none.close()
    tk_tool_only.close()

    # StatelessCodePolicyTools never exposes unlocked tools outside python.
    @tool(readonly=True, lock_group=None, observation_mode="none")
    def ext__ping() -> ToolResult:
        return ToolResult(data={"pong": True})

    tk_stateless = Toolkit(memory=None)
    tk_stateless.add_tool(ext__ping)
    scp = StatelessCodePolicyTools(tk_stateless, output_dir=tmp_path / "stateless")
    assert [t.name for t in scp.list_tools()] == ["python"]
    scp.close()
    tk_stateless.close()


@pytest.mark.timeout(5)
def test_finish_scheduling_annotations_and_http_mcp_server_bridge() -> None:
    """CommonTools.finish waits on robot writes, advertises readOnlyHint=False, and HttpMcpServer/CodexBridge publish accurate annotations."""
    from mcp.types import ListToolsRequest

    from rpent.planner.stateless.model_backends._codex_runtime import _BridgeToolkit

    tk = Toolkit(memory=None, include_common_tools=True)
    finish_decl = tk.get_tool("finish")
    assert finish_decl is not None
    assert finish_decl.mcp_annotations() == {
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": False,
    }

    started = threading.Event()
    release = threading.Event()
    order: list[str] = []

    @tool(readonly=False, lock_group="robot", observation_mode="none")
    def act() -> ToolResult:
        started.set()
        order.append("act_start")
        assert release.wait(2)
        order.append("act_end")
        return ToolResult(data={"ok": True})

    tk.add_tool(act)
    finish_done = threading.Event()
    act_thread = threading.Thread(
        target=lambda: tk.execute_tool("act", {}), daemon=True
    )
    act_thread.start()
    assert started.wait(2)
    fin_thread = threading.Thread(
        target=lambda: (
            tk.execute_tool("finish", {"status": "success", "summary": "done"}),
            order.append("finish_done"),
            finish_done.set(),
        ),
        daemon=True,
    )
    fin_thread.start()
    assert not finish_done.wait(0.15)
    release.set()
    act_thread.join(2)
    fin_thread.join(2)
    assert order == ["act_start", "act_end", "finish_done"]

    # HttpMcpServer publishes accurate ToolAnnotations for Toolkit and _BridgeToolkit.
    mcp_app = build_mcp_server(tk)
    listed = asyncio.run(mcp_app.request_handlers[ListToolsRequest](ListToolsRequest()))
    by_name = {t.name: t for t in listed.root.tools}
    assert by_name["finish"].annotations is not None
    assert by_name["finish"].annotations.readOnlyHint is False
    assert by_name["finish"].annotations.destructiveHint is False
    assert by_name["act"].annotations is not None
    assert by_name["act"].annotations.destructiveHint is True
    tk.close()

    bridge = _BridgeToolkit()
    bridge_mcp = build_mcp_server(bridge)
    bridge_listed = asyncio.run(
        bridge_mcp.request_handlers[ListToolsRequest](ListToolsRequest())
    )
    python_tool = bridge_listed.root.tools[0]
    assert python_tool.name == "python"
    assert python_tool.annotations is not None
    assert python_tool.annotations.readOnlyHint is False
    bridge.close()
