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

"""Check the paper threshold, color-aware score and encoder spatial contract."""

import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from components.models.robopaint.contract import CANVAS_SIZE, PAPER_RGB, RoboPaintError
from components.models.robopaint.scorer import (
    DINO_GRID,
    DINO_SIZE,
    LAB_SIZE,
    RoboPaintScorer,
    lab_foreground,
    low_frequency_lab,
    non_blank_ratio,
)


def _png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def _blank(color=PAPER_RGB):
    return Image.new("RGB", CANVAS_SIZE, color)


@pytest.fixture
def scorer(monkeypatch):
    instance = RoboPaintScorer.__new__(RoboPaintScorer)
    calls = []

    def similarities(pair):
        calls.append(len(pair))
        return np.full(DINO_GRID, 0.85, dtype=np.float32), 0.8

    monkeypatch.setattr(instance, "_image_similarity", similarities)
    return instance, calls


@pytest.mark.parametrize(
    ("count", "difference", "thresholded", "rgb_white"),
    [
        (7423, 9, True, False),
        (7424, 9, False, False),
        (12345, 8, True, False),
        (0, 0, True, False),
        (0, 0, False, True),
    ],
)
def test_true_paper_and_signed_threshold(
    scorer, count, difference, thresholded, rgb_white
):
    instance, calls = scorer
    background = (255, 255, 255) if rgb_white else PAPER_RGB
    image = np.asarray(_blank(background)).copy()
    image.reshape(-1, 3)[:count, 0] = PAPER_RGB[0] - difference
    result = instance.score(_png(Image.fromarray(image)), _png(_blank()))
    expected = 1.0 if rgb_white else count / (1024 * 725) if difference > 8 else 0.0
    assert result["reward_components"]["non_blank_ratio"] == expected
    assert result["reward_components"]["white_paper_gate"] == float(thresholded)
    if thresholded:
        assert result["reward"] == 0.0 and not calls
    else:
        assert calls == [2]
    assert non_blank_ratio(image) == expected


def test_reference_foreground_measured_on_lab_grid():
    image = _blank()
    ImageDraw.Draw(image).rectangle((111, 22, 333, 288), fill=(180, 88, 54))
    lab = low_frequency_lab(image)
    assert lab.shape == (LAB_SIZE[1], LAB_SIZE[0], 3)
    mask = lab_foreground(lab)
    assert mask.mean() >= 0.01
    assert not lab_foreground(low_frequency_lab(_blank())).any()


def test_subject_recovered_beats_exact_background_without_subject(scorer):
    instance, _ = scorer
    background = _blank((120, 180, 225))
    ImageDraw.Draw(background).rectangle((0, 420, 1023, 724), fill=(94, 155, 110))
    subject = (392, 125, 680, 564)
    color = (174, 45, 33)
    target = background.copy()
    ImageDraw.Draw(target).rectangle(subject, fill=color)
    rough = _blank()
    rough_draw = ImageDraw.Draw(rough)
    rough_draw.rectangle((0, 390, 1023, 724), fill=(83, 137, 98))
    rough_draw.rectangle(subject, fill=color)
    mask = Image.new("L", CANVAS_SIZE)
    ImageDraw.Draw(mask).rectangle(subject, fill=255)
    args = (_png(target), _png(mask))
    missed = instance.score(_png(background), *args, stage=2)
    recovered = instance.score(_png(rough), *args, stage=2)
    assert recovered["reward"] - missed["reward"] >= 0.20
    good = recovered["reward_components"]
    bad = missed["reward_components"]
    assert good["subject_soft_f1"] > 3 * bad["subject_soft_f1"]
    with pytest.raises(RoboPaintError, match="requires a subject mask"):
        instance.score(_png(rough), _png(target), stage=2)


def test_shape_alignment_scores_spatial_offsets_and_color(scorer):
    instance, _ = scorer
    ink = (162, 36, 66)

    def stroke(offset=0, color=ink):
        image = _blank()
        draw = ImageDraw.Draw(image)
        draw.rectangle((175 + offset, 281, 254 + offset, 618), fill=color)
        draw.rectangle((212 + offset, 278, 515 + offset, 344), fill=color)
        draw.ellipse((663 + offset, 94, 765 + offset, 181), fill=color)
        return _png(image)

    target = stroke()
    rows = [
        instance.score(stroke(round(1024 * offset / 48)), target, stage=1)
        for offset in (0, 1, 2, 4)
    ]
    shifted = [entry["reward"] for entry in rows]
    assert shifted[0] > shifted[1] > shifted[2] > shifted[3] > 0
    swapped = instance.score(stroke(color=(45, 83, 155)), target, stage=1)
    assert (
        swapped["reward_components"]["subject_soft_f1"]
        < rows[1]["reward_components"]["subject_soft_f1"]
    )
    assert swapped["reward"] < shifted[1]
    global_only = instance.score(stroke(), target, stage=3)
    assert "subject_ratio" not in global_only["reward_components"]
    sigmoid = (0.8 - 0.18) / (1 - 0.18)
    assert global_only["reward"] == pytest.approx(0.85**0.375 * sigmoid**0.25)


def test_encoder_keeps_dino_non_square_patch_layout():
    torch = pytest.importorskip("torch")
    instance = RoboPaintScorer.__new__(RoboPaintScorer)
    instance._torch = torch
    instance._device = torch.device("cpu")
    instance._dtype = torch.float32

    class DinoProcessor:
        def __call__(self, *, images, return_tensors, do_resize, do_center_crop):
            assert return_tensors == "pt"
            assert do_resize is do_center_crop is False
            assert [im.size for im in images] == [DINO_SIZE, DINO_SIZE]
            data = np.stack([np.asarray(im) for im in images])
            return SimpleNamespace(
                pixel_values=torch.tensor(data).permute(0, 3, 1, 2) / 255
            )

    class DINO:
        def __call__(self, *, pixel_values):
            assert tuple(pixel_values.shape) == (2, 3, 280, 392)
            feature = torch.nn.functional.avg_pool2d(pixel_values, 14)
            feature = feature.permute(0, 2, 3, 1).reshape(2, 560, 3)
            cls = torch.zeros((2, 1, 3))
            return SimpleNamespace(last_hidden_state=torch.cat((cls, feature), dim=1))

    class SiglipProcessor:
        image_mean = (0.5, 0.5, 0.5)

        def __call__(self, *, images, return_tensors, do_resize):
            assert do_resize is True
            assert len(images) == 2 and return_tensors == "pt"
            return SimpleNamespace(pixel_values=torch.zeros((2, 3, 384, 384)))

    instance._dino_processor = DinoProcessor()
    instance._dino = DINO()
    instance._siglip_processor = SiglipProcessor()
    instance._siglip = lambda **kwargs: SimpleNamespace(
        pooler_output=torch.ones((2, 3))
    )

    native = _blank((178, 0, 0))
    changed = native.copy()
    ImageDraw.Draw(changed).rectangle((768, 0, 1023, 180), fill=(0, 190, 0))
    patch_scores, global_score = instance._image_similarity([native, changed])
    assert patch_scores.shape == (20, 28)
    assert patch_scores[1, 24] == pytest.approx(0)
    assert patch_scores[19, 27] == pytest.approx(1)
    assert patch_scores[0, 0] == pytest.approx(1)
    assert global_score == pytest.approx(1)


@pytest.mark.parametrize(
    "altered", ("config.json", "preprocessor_config.json", "model.safetensors")
)
def test_frozen_production_authenticates_config_processor_and_weights(
    tmp_path, monkeypatch, altered
):
    import hashlib

    from components.models.robopaint import config

    def create(folder, values):
        folder.mkdir()
        for name, content in values.items():
            (folder / name).write_bytes(content)
        return {name: hashlib.sha256(raw).hexdigest() for name, raw in values.items()}

    files = {
        "config.json": b"config",
        "preprocessor_config.json": b"preprocessor",
        "model.safetensors": b"weights",
    }
    dino, siglip = tmp_path / "dino", tmp_path / "siglip"
    monkeypatch.setattr(config, "_DINO_HASHES", create(dino, files))
    monkeypatch.setattr(config, "_SIGLIP_HASHES", create(siglip, files))
    assert config.resolve_production_models(
        str(dino), str(siglip), local_files_only=True
    ) == (
        str(dino.resolve()),
        str(siglip.resolve()),
    )
    (siglip / altered).write_bytes(b"replacement")
    with pytest.raises(ValueError, match=f"Frozen checkpoint mismatch.*{altered}"):
        config.resolve_production_models(str(dino), str(siglip), local_files_only=True)


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_normalized_identity_and_paper(stage, scorer, monkeypatch):
    scorer, _ = scorer
    monkeypatch.setattr(
        scorer,
        "_image_similarity",
        lambda pair: (np.ones(DINO_GRID, dtype=np.float32), 1.0),
    )

    picture = Image.new("RGB", CANVAS_SIZE, PAPER_RGB)
    mask = Image.new("L", CANVAS_SIZE, 0)
    for im, ink in [(picture, (125, 28, 155)), (mask, 255)]:
        brush = ImageDraw.Draw(im)
        brush.line([(210, 210), (600, 540), (700, 170)], width=20, fill=ink)
    ref = _png(picture)
    support = _png(mask) if stage == 2 else None
    record = scorer.score(ref, ref, support, stage=stage)
    assert record["reward"] == pytest.approx(1.0, abs=1e-5)
    parts = record["reward_components"]
    assert sum(v for k, v in parts.items() if k.startswith("weight_")) == pytest.approx(
        1
    )
    if stage != 3:
        assert parts["weight_subject_soft_f1"] >= (0.45 if stage == 1 else 0.35)
        assert parts["area_ratio"] == parts["area_penalty"] == 1
    for color in (PAPER_RGB, (255, 255, 255)):
        assert (
            scorer.score(
                _png(Image.new("RGB", CANVAS_SIZE, color)),
                ref,
                support,
                stage=stage,
            )["reward"]
            == 0.0
        )


def test_stage3_uniform_color_is_zero_gated(scorer):
    scorer, _ = scorer
    picture = Image.new("RGB", CANVAS_SIZE, (120, 175, 225))
    ImageDraw.Draw(picture).rectangle((0, 400, 1023, 724), fill=(72, 128, 72))
    ImageDraw.Draw(picture).ellipse((350, 180, 680, 490), fill=(215, 70, 35))
    ref = _png(picture)
    uniform = _png(Image.new("RGB", CANVAS_SIZE, (220, 75, 30)))
    result = scorer.score(uniform, ref, stage=3)
    assert result["reward"] == 0.0
    assert result["reward_components"]["spatial_gate"] == 0.0


def test_reward_server_main_uses_frozen_v41_scorer(monkeypatch):
    import sys

    import uvicorn

    from components.models.robopaint import config, server

    captured = {}

    class StubScorer:
        def __init__(self, device, *, dino_model, siglip_model):
            captured["args"] = (
                device,
                dino_model,
                siglip_model,
            )
            self.scorer_version = config.SCORER_VERSION

    monkeypatch.setattr(
        config,
        "resolve_production_models",
        lambda dino, siglip, *, local_files_only: ("/models/dino", "/models/siglip"),
    )
    monkeypatch.setattr(
        "components.models.robopaint.scorer.RoboPaintScorer", StubScorer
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
    )
    assert config.SCORER_CONFIG.version == "robopaint-v4.1-3bdd828bb21b"
    assert captured["port"] == 28569


@pytest.mark.parametrize(
    "stage, expected",
    [(1, 0.24702280898537102), (2, 0.2870110883666398), (3, 0.8313210358105598)],
)
def test_frozen_v41_score_for_displaced_stroke(scorer, monkeypatch, stage, expected):
    """The production calibration scores the same displacement differently at each stage."""
    instance, _ = scorer
    monkeypatch.setattr(
        instance,
        "_image_similarity",
        lambda pair: (np.full(DINO_GRID, 0.8, dtype=np.float32), 0.8),
    )

    def stroke(shift, mask=False):
        image = Image.new("L", CANVAS_SIZE, 0) if mask else _blank()
        ImageDraw.Draw(image).line(
            [(210 + shift, 210), (600 + shift, 540), (700 + shift, 170)],
            width=20,
            fill=255 if mask else (125, 28, 155),
        )
        return _png(image)

    record = instance.score(
        stroke(45), stroke(0), stroke(0, True) if stage == 2 else None, stage=stage
    )
    assert record["reward"] == pytest.approx(expected, abs=1e-6)
    assert record["scorer_version"] == "robopaint-v4.1-3bdd828bb21b"
