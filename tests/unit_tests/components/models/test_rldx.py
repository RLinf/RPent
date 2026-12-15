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

"""Unit tests for RLDX VLA server processor geometry normalization."""

from __future__ import annotations

from types import SimpleNamespace

from components.models.rldx.server import _normalize_legacy_processor_geometry


def test_legacy_rldx_processor_null_geometry_uses_release_defaults(monkeypatch) -> None:
    processor = SimpleNamespace(
        image_max_area=None,
        image_resize_m=None,
        random_crop_fraction=None,
        random_rotation_angle=None,
        color_jitter_params=None,
    )
    calls = []

    def fake_build(candidate):
        calls.append((candidate.image_max_area, candidate.image_resize_m))
        return "train-transform", "eval-transform"

    monkeypatch.setattr(
        "components.models.rldx.server._build_processor_image_transforms",
        fake_build,
    )

    assert _normalize_legacy_processor_geometry(processor) is True
    assert processor.image_max_area == 65536
    assert processor.image_resize_m == 32
    assert processor.train_image_transform == "train-transform"
    assert processor.eval_image_transform == "eval-transform"
    assert calls == [(65536, 32)]


def test_current_rldx_processor_geometry_is_not_rebuilt(monkeypatch) -> None:
    processor = SimpleNamespace(image_max_area=131072, image_resize_m=64)

    def unexpected_build(candidate):
        raise AssertionError(f"unexpected transform rebuild for {candidate!r}")

    monkeypatch.setattr(
        "components.models.rldx.server._build_processor_image_transforms",
        unexpected_build,
    )

    assert _normalize_legacy_processor_geometry(processor) is False
    assert processor.image_max_area == 131072
    assert processor.image_resize_m == 64


def test_server_cli_needs_no_revision(monkeypatch) -> None:
    import sys
    import types

    from components.models.rldx import server as vla_server

    captured = {}

    class Facade:
        def __init__(self, model_path, **kwargs):
            captured["model_path"] = model_path
            captured.update(kwargs)

        def serve(self, **kwargs):
            captured["serve"] = kwargs

    monkeypatch.setattr(sys, "argv", ["vla_server.py", "--model-path", "checkpoint"])
    monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))
    monkeypatch.setattr(vla_server, "RoboCasaVLAFacade", Facade)
    vla_server.main()
    assert captured["model_path"] == "checkpoint"
    assert "backbone_revision" not in captured
    assert captured["serve"]["transport"] == "http"


def test_facade_automatically_uses_setup_snapshot(monkeypatch) -> None:
    import sys
    import types

    from components.models.rldx import server as vla_server

    calls = []
    processor = SimpleNamespace(image_max_area=65536, image_resize_m=32)
    policy = SimpleNamespace(
        policy=SimpleNamespace(processor=processor),
        get_modality_config=lambda: {"video": SimpleNamespace(delta_indices=[-2, 0])},
    )

    def factory(*args, **kwargs):
        calls.append((args, kwargs))
        return policy

    for name in ("rldx", "rldx.data", "rldx.eval"):
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    tags = types.ModuleType("rldx.data.embodiment_tags")
    tags.EmbodimentTag = SimpleNamespace(GENERAL_EMBODIMENT="general")
    rollout = types.ModuleType("rldx.eval.rollout_policy")
    rollout.create_rldx_sim_policy = factory
    monkeypatch.setitem(sys.modules, tags.__name__, tags)
    monkeypatch.setitem(sys.modules, rollout.__name__, rollout)
    facade = vla_server.RoboCasaVLAFacade("checkpoint")
    assert calls == [
        (
            ("checkpoint", "general", "", None),
            {"backbone_revision": vla_server.RLDX_BACKBONE_REVISION},
        )
    ]
    assert facade.get_modality_config()["video_delta_indices"] == [-2, 0]
