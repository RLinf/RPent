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

"""Check the registered scoring boundaries with deterministic encoder outputs."""

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from robots.robopaint.reward import robopaint_scorer as v3
from robots.robopaint.reward.robopaint_v41 import CandidateConfig, CandidateScorer


def encoded(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def scorer(monkeypatch):
    result = CandidateScorer.__new__(CandidateScorer)
    result.config = CandidateConfig()
    monkeypatch.setattr(
        result,
        "_image_similarity",
        lambda pair: (np.ones(v3.DINO_GRID, dtype=np.float32), 1.0),
    )
    return result


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_normalized_identity_and_paper(stage, scorer):
    picture = Image.new("RGB", v3.CANVAS_SIZE, v3.PAPER_RGB)
    mask = Image.new("L", v3.CANVAS_SIZE, 0)
    for im, ink in [(picture, (125, 28, 155)), (mask, 255)]:
        brush = ImageDraw.Draw(im)
        brush.line([(210, 210), (600, 540), (700, 170)], width=20, fill=ink)
    ref = encoded(picture)
    support = encoded(mask) if stage == 2 else None
    record = scorer.score(ref, ref, support, stage=stage)
    assert record["reward"] == pytest.approx(1.0, abs=1e-5)
    parts = record["reward_components"]
    assert sum(v for k, v in parts.items() if k.startswith("weight_")) == pytest.approx(
        1
    )
    if stage != 3:
        assert parts["weight_subject_soft_f1"] >= (0.45 if stage == 1 else 0.35)
        assert parts["area_ratio"] == parts["area_penalty"] == 1
    for color in (v3.PAPER_RGB, (255, 255, 255)):
        assert (
            scorer.score(
                encoded(Image.new("RGB", v3.CANVAS_SIZE, color)),
                ref,
                support,
                stage=stage,
            )["reward"]
            == 0.0
        )


@pytest.mark.parametrize("weight", [-0.1, 0.26, 0.8, float("nan")])
def test_reject_unregistered_structure_weight(weight):
    with pytest.raises(ValueError, match="registered grid"):
        CandidateConfig(structure_weight=weight)


def test_stage3_uniform_color_is_zero_gated(scorer):
    picture = Image.new("RGB", v3.CANVAS_SIZE, (120, 175, 225))
    ImageDraw.Draw(picture).rectangle((0, 400, 1023, 724), fill=(72, 128, 72))
    ImageDraw.Draw(picture).ellipse((350, 180, 680, 490), fill=(215, 70, 35))
    ref = encoded(picture)
    uniform = encoded(Image.new("RGB", v3.CANVAS_SIZE, (220, 75, 30)))
    result = scorer.score(uniform, ref, stage=3)
    assert result["reward"] == 0.0
    assert result["reward_components"]["spatial_gate"] == 0.0


def test_reward_server_main_uses_frozen_v41_scorer(monkeypatch):
    import sys

    import uvicorn

    from robots.robopaint.reward import robopaint_config, server

    captured = {}

    class StubScorer:
        def __init__(
            self, device, *, dino_model, siglip_model, local_files_only, config
        ):
            captured["args"] = (
                device,
                dino_model,
                siglip_model,
                local_files_only,
                config,
            )
            self.scorer_version = config.version

    monkeypatch.setattr(
        robopaint_config,
        "resolve_production_models",
        lambda dino, siglip, *, local_files_only: ("/models/dino", "/models/siglip"),
    )
    monkeypatch.setattr(
        "robots.robopaint.reward.robopaint_v41.CandidateScorer", StubScorer
    )
    monkeypatch.setattr(
        uvicorn,
        "run",
        lambda app, *, host, port, log_level: captured.update(
            host=host, port=port, title=app.title
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["server", "--port", "28569", "--device", "cpu", "--local-files-only"],
    )
    server.main()
    assert captured["args"] == (
        "cpu",
        "/models/dino",
        "/models/siglip",
        True,
        robopaint_config.SCORER_CONFIG,
    )
    assert robopaint_config.SCORER_CONFIG.version == "robopaint-v4.1-3bdd828bb21b"
    assert captured["port"] == 28569
