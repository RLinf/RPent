# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the VPP2 model server layout, CLI options, and CPU offload."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from components.models.vpp2 import server


def _touch_vpp2_resources(root: Path) -> None:
    for rel in (
        "policy/src/vpp2/policy.py",
        "checkpoints/joint2b_s100000/action.pt",
        "checkpoints/joint2b_s100000/video.pt",
        "checkpoints/joint2b_s100000/dataset_stats.json",
    ):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (root / "checkpoints/Wan2.1-I2V-14B-480P").mkdir(parents=True, exist_ok=True)


def test_vpp2_model_resource_layout(tmp_path: Path) -> None:
    _touch_vpp2_resources(tmp_path)
    assert (
        server.model_paths(tmp_path)["checkpoint_path"]
        == tmp_path / "checkpoints/joint2b_s100000/action.pt"
    )


@pytest.mark.parametrize(
    ("mode", "cuda_available", "vram_gib", "expected"),
    [
        ("auto", True, 24, True),
        ("auto", True, 48, True),
        ("auto", True, 80, False),
        ("auto", False, 0, False),
        ("cpu", True, 80, True),
        ("cpu", False, 0, False),
        ("none", True, 24, False),
    ],
)
def test_vpp2_offload_decision(
    mode: str, cuda_available: bool, vram_gib: int, expected: bool
) -> None:
    assert (
        server._should_cpu_offload(
            mode,
            cuda_available=cuda_available,
            total_vram_bytes=vram_gib * 1024**3,
        )
        is expected
    )


def test_vpp2_offload_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="Unsupported VPP2 offload mode"):
        server._should_cpu_offload(
            "disk", cuda_available=True, total_vram_bytes=24 * 1024**3
        )


@pytest.mark.parametrize(
    ("environment", "flags", "expected"),
    [(None, [], "auto"), ("cpu", [], "cpu"), ("cpu", ["--offload", "none"], "none")],
)
def test_vpp2_offload_server_option(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    environment: str | None,
    flags: list[str],
    expected: str,
) -> None:
    _touch_vpp2_resources(tmp_path)
    if environment is None:
        monkeypatch.delenv("RPENT_VPP2_OFFLOAD", raising=False)
    else:
        monkeypatch.setenv("RPENT_VPP2_OFFLOAD", environment)
    monkeypatch.setattr(
        sys, "argv", ["server", "--model-path", str(tmp_path), "--port", "1", *flags]
    )
    load = Mock()
    monkeypatch.setattr(server, "_load_policy", load)
    monkeypatch.setattr(server, "VPP2Facade", Mock())
    orig_path = sys.path.copy()
    try:
        server.main()
    finally:
        sys.path[:] = orig_path
    expected_paths = {
        key: value
        for key, value in server.model_paths(tmp_path).items()
        if key != "policy_dir"
    }
    load.assert_called_once_with(expected_paths, offload=expected)


def test_vpp2_offload_releases_block_after_prefill_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    hook = Mock()
    hooks = SimpleNamespace(
        AlignDevicesHook=lambda **kwargs: hook, add_hook_to_module=Mock()
    )
    monkeypatch.setitem(sys.modules, "accelerate.hooks", hooks)
    block = Mock()
    video = SimpleNamespace(
        blocks=[block], named_children=lambda: [], named_buffers=lambda **kw: []
    )
    mot = SimpleNamespace(
        _build_expert_attention_io=Mock(), _apply_post_with_optional_checkpoint=Mock()
    )
    model = SimpleNamespace(
        vae=Mock(),
        proprio_encoder=None,
        action_expert=SimpleNamespace(to=Mock()),
        video_expert=video,
        text_encoder=None,
        clip_encoder=None,
        mot=mot,
        torch_dtype=torch.float16,
    )

    def prefill(fail: bool) -> None:
        mot._build_expert_attention_io(video, block)
        if fail:
            raise RuntimeError("attention failed")
        mot._apply_post_with_optional_checkpoint(block)

    mot.prefill_video_cache = prefill
    server._configure_cpu_offload(model, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="attention failed"):
        mot.prefill_video_cache(True)
    hook.pre_forward.assert_called_once_with(block)
    hook.post_forward.assert_called_once_with(block, None)

    hook.reset_mock()
    mot.prefill_video_cache(False)
    hook.pre_forward.assert_called_once_with(block)
    hook.post_forward.assert_called_once_with(block, None)


@pytest.mark.parametrize(
    ("mode", "vram_gib", "hooks_available", "offloads"),
    [
        ("auto", 24, False, True),
        ("auto", 24, True, True),
        ("auto", 80, False, False),
        ("none", 24, False, False),
    ],
)
def test_load_policy_selects_loader_before_loading_weights(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
    vram_gib: int,
    hooks_available: bool,
    offloads: bool,
) -> None:
    monkeypatch.setattr(
        torch,
        "cuda",
        SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda _: SimpleNamespace(
                total_memory=vram_gib * 1024**3
            ),
        ),
    )
    monkeypatch.setitem(sys.modules, "accelerate", ModuleType("accelerate"))
    monkeypatch.setitem(
        sys.modules,
        "accelerate.hooks",
        ModuleType("accelerate.hooks") if hooks_available else None,
    )
    loader = MagicMock()
    configure = Mock()
    monkeypatch.setattr(server, "_meta_init_vpp2_loader", loader)
    monkeypatch.setattr(server, "_configure_cpu_offload", configure)
    policy = Mock()

    def load(args: dict[str, str]):
        assert args == (
            {"path": str(tmp_path), "device": "cpu"}
            if offloads
            else {"path": str(tmp_path)}
        )
        if offloads:
            loader.return_value.__enter__.assert_called_once()
            loader.return_value.__exit__.assert_not_called()
        return policy

    get_model = Mock(side_effect=load)
    monkeypatch.setitem(
        sys.modules, "vpp2.policy", SimpleNamespace(get_model=get_model)
    )
    if offloads and not hooks_available:
        with pytest.raises(RuntimeError, match="requires 'accelerate'"):
            server._load_policy({"path": tmp_path}, mode)
        get_model.assert_not_called()
        loader.assert_not_called()
        configure.assert_not_called()
        return

    assert server._load_policy({"path": tmp_path}, mode) is policy
    get_model.assert_called_once()
    if offloads:
        loader.return_value.__exit__.assert_called_once()
        configure.assert_called_once_with(policy.model, torch.device("cuda:0"))
    else:
        loader.assert_not_called()
        configure.assert_not_called()
