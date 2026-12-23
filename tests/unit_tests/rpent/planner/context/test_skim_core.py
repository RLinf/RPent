# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Offline contracts for Skim configuration, scoring and feature extraction."""

import io
import json

import numpy as np
import pytest
from PIL import Image

from rpent.planner.context.skim.config import SkimConfig
from rpent.planner.context.skim.features import Features
from rpent.planner.context.skim.selection import (
    difference,
    orientation_difference,
    physical_change,
    select_by_score_mass,
)


@pytest.mark.parametrize(
    "value", [0, -1, 1.01, float("nan"), float("inf"), True, "0.1"]
)
def test_threshold_validation(value):
    with pytest.raises(ValueError, match="thresholds"):
        SkimConfig(rho_image=value, rho_text=0.1, rho_action=0.1)
    with pytest.raises(ValueError, match="thresholds"):
        SkimConfig(1, 1, 1, rho_memory=value)


@pytest.mark.parametrize("missing", ["rho_image", "rho_text", "rho_action"])
def test_active_skim_requires_each_threshold(tmp_path, missing):
    settings = {"rho_image": 0.2, "rho_text": 0.3, "rho_action": 0.4}
    del settings[missing]
    path = tmp_path / "skim.json"
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match=missing):
        SkimConfig.from_file(path)


def test_config_defaults_and_local_encoder(tmp_path):
    path = tmp_path / "skim.json"
    path.write_text('{"enabled":false}')
    assert not SkimConfig.from_file(path).selects_history
    settings = {"rho_image": 1, "rho_text": 1, "rho_action": 1, "encoder": "./weights"}
    path.write_text(json.dumps(settings))
    config = SkimConfig.from_file(path)
    assert not config.selects_history
    assert config.encoder == str(tmp_path.resolve() / "weights")
    path.write_text(json.dumps({**settings, "rho_memory": 0.5}))
    assert SkimConfig.from_file(path).selects_history
    path.write_text(json.dumps({**settings, "rho_typo": 0.1}))
    with pytest.raises(ValueError, match="rho_typo"):
        SkimConfig.from_file(path)


def test_cumulative_score_and_ties():
    assert select_by_score_mass({"old": 1, "new": 1, "zero": 0}, 0.5) == {"new"}
    assert select_by_score_mass({"a": 0, "b": 0}, 0.01) == {"a", "b"}
    assert select_by_score_mass({"a": 0.2, "b": 0.8}, 0.81) == {"a", "b"}
    assert select_by_score_mass({"a": 1, "b": 0}, 1) == {"a", "b"}


@pytest.mark.parametrize("score", [-1, float("nan"), float("inf")])
def test_invalid_scores(score):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        select_by_score_mass({"item": score}, 0.1)


@pytest.mark.parametrize("bounds", [(1, 1), (2, 0), (0, float("inf"))])
def test_invalid_physical_ranges(bounds):
    with pytest.raises(ValueError, match="range for x"):
        difference({"x": 1}, {"x": 0}, {"x": bounds})


def test_physical_scales_and_rotation():
    assert difference({"x": 1}, {"x": 0}, {}) is None
    assert difference({"x": 1}, {"x": 0}, {"x": (-1, 1)}) == 0.5
    assert (
        orientation_difference(
            {"quat": [0, 0, 0, 1]}, {"quat": [0, 0, 0, -1]}, fields=("quat",)
        )
        == 0
    )
    assert physical_change(
        {"pos": [1], "quat": [0, 0, 1, 0]},
        {"pos": [0], "quat": [0, 0, 0, 1]},
        {"pos.0": (-1, 1)},
        quaternion_fields=("quat",),
    ) == pytest.approx(0.75)


def test_similarity_reuses_vectors(monkeypatch):
    encoded = []

    def encode(text):
        encoded.append(text)
        return np.array([1.0, 0.0]) if text == "cup" else np.array([0.0, 1.0])

    features = Features("unused")
    monkeypatch.setattr(features, "_encode", encode)
    assert features.similarity("cup", "cup") == 1
    assert features.similarity("cup", "box") == 0
    assert features.similarity("", "cup") == 0
    assert encoded == ["cup", "box"]


@pytest.mark.parametrize("reverse", [False, True])
def test_image_hash_tracks_horizontal_gradient(reverse):
    image = Image.new("L", (9, 8))
    row = list(range(9))
    image.putdata((row[::-1] if reverse else row) * 8)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    assert Features.dhash(buffer.getvalue()) == (0 if reverse else 2**64 - 1)
