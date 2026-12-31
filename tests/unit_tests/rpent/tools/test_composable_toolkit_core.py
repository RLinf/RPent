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
import logging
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
    Tool,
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


def test_toolkit_close_invokes_subclass_cancel_active_and_wait_and_code_policy_regressions(
    monkeypatch,
) -> None:
    """F2/F4/F5/F7/F11 regressions: YAM close hook, CodePolicyTools budget/delivery/hooks, MCP dedup, _leaf_error."""
    import sys
    from contextlib import contextmanager
    from types import SimpleNamespace

    import rpent.tools as tools_pkg
    import rpent.tools.media as media_mod
    from rpent.code_policy.toolkit import CodePolicyTools
    from rpent.tools import CameraMetadata, EpisodeHooks
    from rpent.tools.mcp_tools import McpToolProvider, _leaf_error
    from rpent.utils.mcp_servers import McpServerSpec

    assert not hasattr(media_mod, "reconcile_delivered_image_data")
    assert not hasattr(tools_pkg, "reconcile_delivered_image_data")

    # F2: Toolkit.close() must call subclass cancel_active_and_wait() (e.g. hardware stop) before wait/close.
    events: list[str] = []
    started = threading.Event()
    stop_requested = threading.Event()

    class _Provider(BaseToolProvider):
        def __init__(self) -> None:
            super().__init__("p")

        def tools(self):
            return ()

        def close(self) -> None:
            events.append("provider_close")

    class _HardwareToolkit(Toolkit):
        _capture_observations = False

        def __init__(self) -> None:
            super().__init__(memory=None, include_common_tools=False)
            self.add_tool(self.long_move)

        def cancel_active_and_wait(self) -> None:
            events.append("request_stop")
            stop_requested.set()
            super().cancel_active_and_wait()

        @tool(readonly=False, lock_group="robot", observation_mode="none")
        def long_move(self) -> ToolResult:
            started.set()
            assert stop_requested.wait(2.0), "cancel_active_and_wait was bypassed"
            events.append("move_unblocked")
            return ToolResult(data={"ok": True})

    hw = _HardwareToolkit()
    hw.mount(_Provider())
    worker = threading.Thread(target=lambda: hw.execute_tool("long_move", {}))
    worker.start()
    assert started.wait(2.0)
    hw.close()
    worker.join(2.0)
    assert events == ["request_stop", "move_unblocked", "provider_close"]

    # F4: CodePolicyTools host reads don't burn underlying budget; image_delivery overrides don't double-filter;
    # local BatchScopeProvider runs; EpisodeHooks delegate; mounted stateful tool doesn't crash on get_env_state.
    png_a = b"\x89PNG\r\n\x1a\n" + b"a" * 16
    png_b = b"\x89PNG\r\n\x1a\n" + b"b" * 16

    class _TwoCamHooks:
        def capture(self, *, command, result, elapsed_s) -> ToolResult:
            del command, result, elapsed_s
            return ToolResult.from_images(
                data={"cameras": ["head", "wrist"]},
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

        def initial_observation(self) -> ToolResult | None:
            return self.capture(command={}, result={}, elapsed_s=0.0)

        def episode_status(self) -> dict[str, Any]:
            return {
                "done": False,
                "terminated": False,
                "truncated": False,
                "success": True,
            }

        def solved(self) -> bool:
            return True

    assert isinstance(_TwoCamHooks(), EpisodeHooks)
    base_tk = Toolkit(
        memory=None,
        include_common_tools=False,
        image_delivery="primary_only",
        hooks=_TwoCamHooks(),
    )

    @tool(
        readonly=True,
        lock_group="robot",
        observation_mode="none",
        parallel_batchable=True,
    )
    def view_both() -> ToolResult:
        return ToolResult.from_images(
            data={"cameras": ["head", "wrist"]},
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

    base_tk.add_tool(view_both)
    base_tk.set_tool_budget(1)
    cp = CodePolicyTools(
        base_tk,
        image_delivery="all",
        passthrough_tools=("view_both",),
    )

    # Host read must not exhaust base_tk's budget and must deliver both cameras under image_delivery="all".
    host_res = cp.execute_host_tool("view_both", {})
    assert not host_res.is_error
    assert len(host_res.images) == 2
    assert base_tk.tool_calls_used == 0

    # Passthrough batch honors CodePolicyTools(image_delivery="all") over base_tk("primary_only").
    batch_pt = cp.execute_readonly_batch([("view_both", {})])
    assert len(batch_pt[0].images) == 2

    # EpisodeHooks delegate cleanly, applying CodePolicyTools's image_delivery="all".
    init_obs = cp.initial_observation()
    assert init_obs is not None and len(init_obs.images) == 2
    assert cp.episode_status()["success"] is True
    assert cp.solved() is True

    # Local BatchScopeProvider mounted on CodePolicyTools executes inside execute_readonly_batch.
    batch_seen: list[list[str]] = []

    class _LocalBatch(BaseToolProvider):
        def __init__(self) -> None:
            super().__init__("local_batch")

        @contextmanager
        def readonly_batch_scope(self, calls):
            batch_seen.append([name for name, _ in calls])
            yield

        @tool(readonly=True, lock_group=None, parallel_batchable=True)
        def ping(self, tag: str) -> ToolResult:
            return ToolResult(data={"tag": tag})

    cp.mount(_LocalBatch())
    local_out = cp.execute_readonly_batch(
        [("ping", {"tag": "a"}), ("ping", {"tag": "b"})]
    )
    assert [r.data["tag"] for r in local_out] == ["a", "b"]
    assert batch_seen == [["ping", "ping"]]
    cp.close()
    base_tk.close()

    # F5: McpToolProvider dedup survives replace_tool / prefix / remove_tool.
    fake_remote_tools = [
        SimpleNamespace(
            name="search",
            description="Search",
            inputSchema={"type": "object", "properties": {}},
            annotations=None,
        ),
        SimpleNamespace(
            name="extra",
            description="Extra",
            inputSchema={"type": "object", "properties": {}},
            annotations=None,
        ),
    ]
    discover_calls = 0

    def _fake_list_remote(spec: McpServerSpec):
        nonlocal discover_calls
        discover_calls += 1
        return fake_remote_tools

    monkeypatch.setattr("rpent.tools.mcp_tools.list_remote_tools", _fake_list_remote)
    spec = McpServerSpec(name="srv", url="http://127.0.0.1:9999/mcp")
    mcp_tk = Toolkit(memory=None, include_common_tools=False)
    mcp_tk.add_mcp_tools([spec], tools={"srv": ["search"]})
    search_decl = mcp_tk.get_tool("srv__search")
    assert search_decl is not None
    mcp_tk.replace_tool("srv__search", search_decl.wrap(description="Custom search"))
    # Subsequent add_mcp_servers must see "srv" as already attached and not re-discover/conflict.
    assert mcp_tk.add_mcp_servers([spec]) == ()
    assert discover_calls == 1
    mcp_tk.close()

    prefixed_tk = Toolkit(memory=None, include_common_tools=False)
    prefixed_tk.mount(McpToolProvider([spec]), prefix="lab")
    assert prefixed_tk.add_mcp_servers([spec]) == ()
    prefixed_tk.close()

    # F7: _leaf_error unwraps nested ExceptionGroups and preserves fatal BaseExceptions.
    if sys.version_info >= (3, 11):
        nested = ExceptionGroup(
            "outer",
            [ExceptionGroup("inner", [ValueError("deep")]), RuntimeError("second")],
        )
        leaf = _leaf_error(nested)
        assert isinstance(leaf, ValueError) and str(leaf) == "deep"

        fatal_group = BaseExceptionGroup(
            "fatal",
            [RuntimeError("minor"), KeyboardInterrupt("ctrl-c")],
        )
        assert isinstance(_leaf_error(fatal_group), KeyboardInterrupt)


def test_tool_wrap_args_schema_without_input_schema_refreshes_json_schema() -> None:
    """Replacing args_schema via wrap() without input_schema keeps schema and validation synced."""
    from pydantic import BaseModel, ConfigDict

    from rpent.tools.base import ToolValidationError

    @tool(readonly=True, json_schema_extra={"additionalProperties": False})
    def orig(a: int) -> ToolResult:
        return ToolResult(data={"a": a})

    class _AltModel(BaseModel):
        model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
        value: int

    wrapped = orig.wrap(args_schema=_AltModel)
    assert set(wrapped.input_schema["properties"]) == {"value"}
    assert wrapped.validated_kwargs({"value": 7}) == {"value": 7}
    with pytest.raises(ToolValidationError):
        wrapped.validated_kwargs({"a": 7})

    raw_schema_only = orig.wrap(args_schema=None)
    assert raw_schema_only.args_schema is None
    assert raw_schema_only.validated_kwargs({"a": 3}) == {"a": 3}
    with pytest.raises(ToolValidationError):
        raw_schema_only.validated_kwargs({"a": 3, "extra": 1})

    with pytest.raises(TypeError, match="BaseModel"):
        orig.wrap(args_schema="not_a_model")


def test_code_policy_delegation_image_reconciliation_host_locks_and_contracts() -> None:
    """CodePolicyTools preserves overrides, split image reconciliation, host lock domains, and contracts."""
    from contextlib import contextmanager

    import numpy as np

    from rpent.code_policy.toolkit import CodePolicyTools
    from rpent.tools.media import CameraMetadata
    from rpent.utils.image import encode_png_bytes

    png_a = encode_png_bytes(np.zeros((4, 4, 3), dtype=np.uint8))
    png_b = encode_png_bytes(np.full((4, 4, 3), 255, dtype=np.uint8))
    in_robot_call = threading.Event()
    release_robot_call = threading.Event()

    class _SubclassToolkit(Toolkit):
        def __init__(self) -> None:
            self.exec_calls: list[str] = []
            self.batch_calls: list[list[str]] = []
            self.refuse_all = False
            super().__init__(memory=None, include_common_tools=False)
            self.add_tool(self.act_with_overlay)
            self.add_tool(self.fast_query)
            self.add_tool(self.unlocked_host_read)
            self.add_tool(self.block_robot)
            self.add_tool(self.request_scene_reset)

        def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
            self.exec_calls.append(name)
            if self.refuse_all:
                return ToolResult(
                    data={"error": "verdict locked", "motion_refused": True}
                )
            return super().execute_tool(name, input_dict)

        def execute_readonly_batch(self, calls):
            self.batch_calls.append([name for name, _ in calls])
            return super().execute_readonly_batch(calls)

        @tool(
            readonly=False,
            lock_group="robot",
            observation_mode="auto",
            preserve_result=True,
            action_contract="rpent.act.v1",
        )
        def act_with_overlay(self) -> ToolResult:
            return ToolResult.from_images(
                {"ok": True},
                [
                    (
                        png_a,
                        CameraMetadata(
                            camera=None,
                            step=0,
                            image_shape=(4, 4),
                            kind="tool_image",
                        ),
                    )
                ],
            )

        @tool(
            readonly=True,
            lock_group="robot",
            observation_mode="none",
            parallel_batchable=True,
            action_contract="rpent.query.v1",
        )
        def fast_query(self, x: int) -> ToolResult:
            return ToolResult(data={"x": x})

        @tool(readonly=True, lock_group=None, observation_mode="none")
        def unlocked_host_read(self) -> ToolResult:
            return ToolResult(data={"host": "ok"})

        @tool(readonly=False, lock_group="robot", observation_mode="none")
        def block_robot(self) -> ToolResult:
            in_robot_call.set()
            assert release_robot_call.wait(timeout=5.0)
            return ToolResult(data={"done": True})

        @tool(readonly=False, lock_group="robot", observation_mode="none")
        def request_scene_reset(self, reason: str) -> ToolResult:
            return ToolResult(data={"reset": reason})

        def get_env_state(self, *, command, result, elapsed_s) -> ToolResult:
            del command, result, elapsed_s
            return ToolResult.from_images(
                {
                    "cameras": ["cam_a", "cam_b"],
                    "images": [{"camera": "cam_a"}, {"camera": "cam_b"}],
                    "image_block_order": ["cam_a", "cam_b"],
                },
                [
                    (
                        png_a,
                        CameraMetadata(
                            camera="cam_a",
                            step=0,
                            image_shape=(4, 4),
                            is_primary=True,
                            kind="observation_image",
                        ),
                    ),
                    (
                        png_b,
                        CameraMetadata(
                            camera="cam_b",
                            step=0,
                            image_shape=(4, 4),
                            is_primary=False,
                            kind="observation_image",
                        ),
                    ),
                ],
            )

        def solved(self) -> bool:
            return False

    # M1: subclass execute_tool / execute_readonly_batch overrides run for operator & passthrough tools.
    sub = _SubclassToolkit()
    cp = CodePolicyTools(
        sub,
        image_delivery="none",
        passthrough_tools=("act_with_overlay", "fast_query"),
    )
    res_pass_none = cp.execute_tool("act_with_overlay", {})
    assert "act_with_overlay" in sub.exec_calls
    # M2: image_delivery="none" reconciles images/cameras/image_block_order even with native + observed images.
    assert res_pass_none.images == []
    assert res_pass_none.data["images"] == []
    assert res_pass_none.data["cameras"] == []
    assert res_pass_none.data["image_block_order"] == []

    res_py_none = cp.execute_tool(
        "python",
        {
            "code": (
                "obs = robo.act_with_overlay()\n"
                "assert obs['cameras'] == ['cam_a', 'cam_b'], obs\n"
                "assert len(obs['images']) == 2, obs\n"
            )
        },
    )
    assert res_py_none.data["outcome"] == "completed", res_py_none.data
    assert res_py_none.images == []
    assert res_py_none.data["last_tool_result"]["images"] == []
    assert res_py_none.data["last_tool_result"]["cameras"] == []
    assert res_py_none.data["last_tool_result"]["image_block_order"] == []

    batch_res = cp.execute_readonly_batch([("fast_query", {"x": 1})])
    assert batch_res[0].data["x"] == 1
    assert sub.batch_calls == [["fast_query"]]

    sub.refuse_all = True
    op_refused = cp.execute_tool("request_scene_reset", {"reason": "done"})
    assert op_refused.data["motion_refused"] is True
    pass_refused = cp.execute_tool("fast_query", {"x": 2})
    assert pass_refused.data["motion_refused"] is True
    sub.refuse_all = False

    # m1: execute_host_tool forwards lock_group=None so unlocked reads do not block behind a running cell.
    cell_out: list[ToolResult] = []
    worker = threading.Thread(
        target=lambda: cell_out.append(
            cp.execute_tool("python", {"code": "robo.block_robot()"})
        )
    )
    worker.start()
    assert in_robot_call.wait(timeout=5.0)
    try:
        host_res = cp.execute_host_tool("unlocked_host_read", {})
        assert host_res.data == {"host": "ok"}
    finally:
        release_robot_call.set()
        worker.join(timeout=5.0)
    assert cell_out and not cell_out[0].is_error

    # m5c: action_contract stamped on CodePolicyTools validation, budget, batch-scope, and cancel errors.
    val_pass = cp.execute_tool("fast_query", {"x": "bad"})
    assert val_pass.is_error and val_pass.data["action_contract"] == "rpent.query.v1"

    class _FailingLocalBatch(BaseToolProvider):
        def __init__(self) -> None:
            super().__init__("failing_batch")

        @contextmanager
        def readonly_batch_scope(self, calls):
            del calls
            raise RuntimeError("boom")
            yield  # pragma: no cover

        @tool(
            readonly=True,
            lock_group=None,
            observation_mode="none",
            parallel_batchable=True,
            action_contract="rpent.local.v1",
        )
        def local_q(self, k: int) -> ToolResult:
            return ToolResult(data={"k": k})

    cp.mount(_FailingLocalBatch())
    batch_err = cp.execute_readonly_batch(
        [("local_q", {"k": "bad"}), ("local_q", {"k": 1})]
    )
    assert batch_err[0].data["action_contract"] == "rpent.local.v1"
    assert batch_err[1].data["action_contract"] == "rpent.local.v1"

    cp.set_tool_budget(1)
    assert not cp.execute_tool("fast_query", {"x": 1}).is_error
    lim_pass = cp.execute_tool("fast_query", {"x": 2})
    assert lim_pass.data["code"] == "tool_limit"
    assert lim_pass.data["action_contract"] == "rpent.query.v1"
    lim_batch = cp.execute_readonly_batch([("fast_query", {"x": 3})])
    assert lim_batch[0].data["code"] == "tool_limit"
    assert lim_batch[0].data["action_contract"] == "rpent.query.v1"

    cp.cancel_active_and_wait()
    cancel_pass = cp.execute_tool("fast_query", {"x": 4})
    assert cancel_pass.data["code"] == "tool_cancelled"
    assert cancel_pass.data["action_contract"] == "rpent.query.v1"
    cancel_batch = cp.execute_readonly_batch([("fast_query", {"x": 5})])
    assert cancel_batch[0].data["code"] == "tool_cancelled"
    assert cancel_batch[0].data["action_contract"] == "rpent.query.v1"
    cp.close()
    sub.close()

    # M2 under primary_only and tool_only policies.
    for policy, expected_imgs, expected_cams in (
        ("primary_only", 2, ["cam_a"]),
        ("tool_only", 1, []),
    ):
        tk_p = _SubclassToolkit()
        cp_p = CodePolicyTools(
            tk_p, image_delivery=policy, passthrough_tools=("act_with_overlay",)
        )
        out_p = cp_p.execute_tool("act_with_overlay", {})
        assert len(out_p.images) == expected_imgs
        assert out_p.data["cameras"] == expected_cams
        assert [item["camera"] for item in out_p.data["images"]] == expected_cams
        assert out_p.data["image_block_order"] == expected_cams
        # F1: Python cell receives unstripped camera list while model-facing last_tool_result is filtered.
        py_p = cp_p.execute_tool(
            "python",
            {
                "code": "obs = robo.act_with_overlay(); assert obs['cameras'] == ['cam_a', 'cam_b']"
            },
        )
        assert py_p.data["outcome"] == "completed", py_p.data
        assert len(py_p.images) == expected_imgs
        assert py_p.data["last_tool_result"]["cameras"] == expected_cams
        assert [
            item["camera"] for item in py_p.data["last_tool_result"]["images"]
        ] == expected_cams
        assert py_p.data["last_tool_result"]["image_block_order"] == expected_cams
        cp_p.close()
        tk_p.close()


def test_tool_refused_skips_state_capture_and_non_finite_checks_nested_models() -> None:
    """F2 & F5: ToolRefusedError skips get_env_state(), and _find_non_finite inspects BaseModel args."""
    from pydantic import BaseModel

    from rpent.tools.base import ToolRefusedError, ToolSpec, ToolValidationError

    # F2: ToolRefusedError on observation_mode="auto" skips post-action state capture.
    capture_calls = 0

    class _RefuseToolkit(Toolkit):
        def __init__(self) -> None:
            super().__init__(memory=None, include_common_tools=False)
            self.add_tool(self.refused_move)

        @tool(
            readonly=False,
            lock_group="robot",
            observation_mode="auto",
            action_contract="rpent.refuse.v1",
        )
        def refused_move(self) -> ToolResult:
            raise ToolRefusedError("rejected before side effects")

        def get_env_state(self, *, command, result, elapsed_s) -> ToolResult:
            nonlocal capture_calls
            del command, result, elapsed_s
            capture_calls += 1
            return ToolResult(data={"step": capture_calls})

        def solved(self) -> bool:
            return False

    rtk = _RefuseToolkit()
    refused = rtk.execute_tool("refused_move", {})
    assert refused.is_error
    assert "rejected before side effects" in refused.data["error"]
    assert refused.data["action_contract"] == "rpent.refuse.v1"
    assert refused.execution_uncertain is False
    assert capture_calls == 0
    rtk.close()

    # F5: JSON-Schema-only validation rejects NaN/Inf nested inside Pydantic BaseModel values.
    class _NestedFloat(BaseModel):
        x: float

    schema_only = ToolSpec(
        name="json_only",
        description="JSON schema only",
        _input_schema={
            "type": "object",
            "properties": {
                "m": {
                    "type": "object",
                    "properties": {"x": {"type": "number"}},
                    "required": ["x"],
                }
            },
            "required": ["m"],
        },
        args_schema=None,
        readonly=True,
    )
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ToolValidationError) as exc_info:
            schema_only.validate({"m": _NestedFloat(x=bad_val)})
        assert exc_info.value.errors[0]["type"] == "finite_number"
        assert exc_info.value.errors[0]["loc"] == ("m", "x")
    validated = schema_only.validate({"m": _NestedFloat(x=1.5)})
    assert isinstance(validated["m"], _NestedFloat) and validated["m"].x == 1.5


def test_close_providers_handles_single_and_double_keyboard_interrupt() -> None:
    """Single KeyboardInterrupt still closes remaining providers; second aborts immediately."""
    closed: list[str] = []

    class _InterruptProvider(BaseToolProvider):
        def __init__(self, name: str, *, exc: BaseException | None = None) -> None:
            super().__init__(name)
            self._exc = exc

        def tools(self) -> tuple[Tool, ...]:
            return ()

        def close(self) -> None:
            closed.append(self.name)
            if self._exc is not None:
                raise self._exc

    tk1 = Toolkit(memory=None, include_common_tools=False)
    ki1 = KeyboardInterrupt("first")
    tk1.mount(_InterruptProvider("p1"))
    tk1.mount(_InterruptProvider("p2", exc=ki1))
    tk1.mount(_InterruptProvider("p3"))

    with pytest.raises(KeyboardInterrupt) as exc_info:
        tk1.close()
    assert exc_info.value is ki1
    assert closed == ["p3", "p2", "p1"]
    assert tk1.providers == ()
    tk1.close()
    assert closed == ["p3", "p2", "p1"]

    closed.clear()
    tk2 = Toolkit(memory=None, include_common_tools=False)
    ki_a = KeyboardInterrupt("a")
    ki_b = KeyboardInterrupt("b")
    tk2.mount(_InterruptProvider("p1"))
    tk2.mount(_InterruptProvider("p2", exc=ki_b))
    tk2.mount(_InterruptProvider("p3", exc=ki_a))

    with pytest.raises(KeyboardInterrupt) as exc_info2:
        tk2.close()
    assert exc_info2.value is ki_a
    # p3 and p2 both interrupted -> break before closing p1.
    assert closed == ["p3", "p2"]
    assert [p.name for p in tk2.providers] == ["p1"]
    # Subsequent close finishes draining p1.
    tk2.close()
    assert closed == ["p3", "p2", "p1"]
    assert tk2.providers == ()


def test_register_mcp_closes_internal_provider_when_mount_raises(monkeypatch) -> None:
    """register_mcp_servers and register_mcp_tools close the fresh provider if mount() fails."""
    from rpent.tools import mcp_tools
    from rpent.tools.mcp_tools import register_mcp_servers, register_mcp_tools

    closed_count = 0
    orig_close = McpToolProvider.close

    def _tracking_close(self: McpToolProvider) -> None:
        nonlocal closed_count
        closed_count += 1
        orig_close(self)

    monkeypatch.setattr(McpToolProvider, "close", _tracking_close)
    spec = McpServerSpec(name="srv", url="http://127.0.0.1:9999/mcp")

    frozen_tk = Toolkit(memory=None, include_common_tools=False)
    frozen_tk.freeze()
    try:
        with pytest.raises(RuntimeError, match="frozen"):
            register_mcp_servers(frozen_tk, [spec])
        assert closed_count == 1

        with pytest.raises(RuntimeError, match="frozen"):
            register_mcp_tools(frozen_tk, [spec], tools={"srv": ["tool_a"]})
        assert closed_count == 2
    finally:
        frozen_tk.close()

    # Even if provider.close() raises, the primary mount exception is preserved.
    def _failing_close(self: McpToolProvider) -> None:
        nonlocal closed_count
        closed_count += 1
        raise RuntimeError("close failure")

    monkeypatch.setattr(mcp_tools.McpToolProvider, "close", _failing_close)
    frozen_tk2 = Toolkit(memory=None, include_common_tools=False)
    frozen_tk2.freeze()
    try:
        with pytest.raises(RuntimeError, match="frozen"):
            register_mcp_servers(frozen_tk2, [spec])
        assert closed_count == 3
    finally:
        frozen_tk2.close()


def test_close_providers_same_thread_reentrant_close_no_deadlock() -> None:
    """A provider whose close() re-entrantly calls tk.close() completes without deadlocking."""
    closed: list[str] = []

    class _SimpleProvider(BaseToolProvider):
        def tools(self) -> tuple[Tool, ...]:
            return ()

        def close(self) -> None:
            closed.append(self.name)

    tk = Toolkit(memory=None, include_common_tools=False)

    class _ReentrantProvider(BaseToolProvider):
        def tools(self) -> tuple[Tool, ...]:
            return ()

        def close(self) -> None:
            closed.append(self.name)
            tk.close()

    tk.mount(_SimpleProvider("p1"))
    tk.mount(_ReentrantProvider("p2"))
    tk.mount(_SimpleProvider("p3"))

    errors: list[BaseException] = []

    def _run_close() -> None:
        try:
            tk.close()
        except BaseException as exc:  # pragma: no cover - surfaced by assert below
            errors.append(exc)

    thread = threading.Thread(target=_run_close, daemon=True)
    thread.start()
    thread.join(timeout=5.0)
    assert not thread.is_alive(), "re-entrant tk.close() deadlocked"
    assert errors == []
    assert closed == ["p3", "p2", "p1"]
    assert tk.providers == ()


def test_toolkit_context_manager_and_assemble_lifecycle() -> None:
    """``__enter__``/``__exit__`` closes providers; ``assemble`` keeps open on success and rolls back on failure."""
    closed: list[str] = []

    class _TrackingProvider(BaseToolProvider):
        def tools(self) -> tuple[Tool, ...]:
            return ()

        def close(self) -> None:
            closed.append(self.name)

    with Toolkit(memory=None, include_common_tools=False) as tk:
        tk.mount(_TrackingProvider("cm"))
        assert closed == []
    assert closed == ["cm"]

    # assemble() leaves toolkit open on normal exit, closes it on exception.
    closed.clear()
    with Toolkit.assemble(memory=None, include_common_tools=False) as assembled:
        assembled.mount(_TrackingProvider("kept"))
    assert closed == []
    assembled.close()
    assert closed == ["kept"]

    closed.clear()
    with pytest.raises(ValueError, match="init body failed"):
        with Toolkit.assemble(memory=None, include_common_tools=False) as failing:
            failing.mount(_TrackingProvider("rolled_back"))
            raise ValueError("init body failed")
    assert closed == ["rolled_back"]


def test_toolkit_mount_close_on_error_contract() -> None:
    """mount() keeps caller-owned providers open on failure unless close_on_error=True."""
    closed: list[str] = []

    class _Provider(BaseToolProvider):
        def tools(self) -> tuple[Tool, ...]:
            return ()

        def close(self) -> None:
            closed.append(self.name)

    tk = Toolkit(memory=None, include_common_tools=False)
    tk.freeze()
    try:
        # Default close_on_error=False must NOT close caller-supplied provider.
        with pytest.raises(RuntimeError, match="frozen"):
            tk.mount(_Provider("caller_owned"))
        assert closed == []

        with pytest.raises(RuntimeError, match="frozen"):
            tk.mount(_Provider("owned_by_mount"), close_on_error=True)
        assert closed == ["owned_by_mount"]
    finally:
        tk.close()


def test_toolkit_on_close_runs_with_providers_and_preserves_first_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """_on_close runs after providers; the first provider error wins and later hook errors are logged."""
    events: list[str] = []

    class _Provider(BaseToolProvider):
        def __init__(self, name: str, exc: BaseException | None = None) -> None:
            super().__init__(name)
            self._exc = exc

        def tools(self) -> tuple[Tool, ...]:
            return ()

        def close(self) -> None:
            events.append(f"provider:{self.name}")
            if self._exc is not None:
                raise self._exc

    class _HookToolkit(Toolkit):
        def __init__(self, exc: BaseException | None = None) -> None:
            super().__init__(memory=None, include_common_tools=False)
            self._hook_exc = exc

        def _on_close(self) -> None:
            events.append("on_close")
            self.close()  # re-entrant call must be a no-op
            if self._hook_exc is not None:
                raise self._hook_exc

    tk_ok = _HookToolkit()
    tk_ok.mount(_Provider("p1"))
    tk_ok.close()
    tk_ok.close()
    assert events == ["provider:p1", "on_close"]

    events.clear()
    hook_err = RuntimeError("hook boom")
    tk_hook_err = _HookToolkit(exc=hook_err)
    tk_hook_err.mount(_Provider("p2"))
    with pytest.raises(RuntimeError, match="hook boom"):
        tk_hook_err.close()
    assert events == ["provider:p2", "on_close"]

    events.clear()
    provider_ki = KeyboardInterrupt("provider stop")
    tk_both = _HookToolkit(exc=RuntimeError("secondary hook error"))
    tk_both.mount(_Provider("p3", exc=provider_ki))
    with caplog.at_level("WARNING"):
        with pytest.raises(KeyboardInterrupt) as exc_info:
            tk_both.close()
    assert exc_info.value is provider_ki
    assert events == ["provider:p3", "on_close"]
    warning_records = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warning_records) == 2
    assert "_on_close" in warning_records[-1].getMessage()
