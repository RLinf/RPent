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
    with pytest.raises(ValueError, match="rho"):
        select_by_score_mass({"item": 1}, value)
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
    from types import MappingProxyType

    from rpent.planner.context.skim.selection import flatten

    assert select_by_score_mass({"a": 1, "b": 2}, np.float32(0.5)) == {"b"}
    assert flatten({"state": MappingProxyType({"x": 1})}) == {"state.x": 1}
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


@pytest.mark.parametrize("field", ["prompt", "instruction"])
@pytest.mark.parametrize("text", ["", "lift"])
def test_equal_instructions_skip_embedding(field, text, monkeypatch):
    features = Features("unused")
    monkeypatch.setattr(
        features, "similarity", lambda *_: pytest.fail("unexpected lookup")
    )
    assert difference({field: text}, {field: text}, {}, features) == 0.0


def test_state_and_command_strings_have_explicit_semantics(monkeypatch):
    features = Features("unused")
    current = {"pos": [1.0], "status": "ok"}
    previous = {"pos": [0.0], "status": "ok"}
    ranges = {"pos.0": (-1, 1)}
    for encoder in (None, features):
        assert physical_change(current, previous, ranges, encoder) == 0.5
        assert (
            physical_change(current, previous, ranges, encoder, include_strings=True)
            == 0.25
        )
    monkeypatch.setattr(features, "similarity", lambda *_: 0.75)
    assert (
        physical_change(
            {"prompt": "lift"}, {"prompt": "raise"}, {}, features, include_strings=True
        )
        == 0.25
    )


@pytest.mark.parametrize("nested", [True, False])
def test_nested_rotation_scored_once(nested):
    def frame(pos, quat):
        state = {"pos": [np.float32(pos)], "quat": list(map(np.int64, quat))}
        return {"state": [state] if nested else state}

    a = frame(1, [0, 0, 1, 0])
    b = frame(0, [0, 0, 0, 1])
    path = "state.0" if nested else "state"
    fields = (f"{path}.quat",)
    ranges = {f"{path}.pos.0": (-1, 1), f"{path}.quat.2": (-1, 1)}
    assert orientation_difference(a, b, fields=fields) == pytest.approx(1)
    assert physical_change(a, b, ranges, quaternion_fields=fields) == pytest.approx(
        0.75
    )


def test_ambiguous_paths_do_not_silently_overwrite_values():
    with pytest.raises(ValueError, match="Ambiguous"):
        physical_change({"a.b": 1, "a": {"b": 2}}, {}, {})


def test_equivalent_rotations_keep_zero_mass_history():
    q = [0, 0, 0.70710678, 0.70710678]
    scores = {
        str(i): physical_change(
            {"q": q}, {"q": [(-1) ** i * x for x in q]}, {}, quaternion_fields=("q",)
        )
        for i in range(10)
    }
    assert set(scores.values()) == {0.0}
    assert select_by_score_mass(scores, 0.1) == set(scores)
    assert (
        orientation_difference(
            {"q": [0, 0, 0, 1]}, {"q": [0, 0, 1e-6, 1]}, fields=("q",)
        )
        > 0
    )


@pytest.mark.parametrize("integer", [int, np.int64, np.uint64])
def test_large_integer_delta(integer):
    base = 2**53
    assert (
        difference(
            {"x": integer(base)}, {"x": integer(base + 1)}, {"x": (base, base + 10)}
        )
        == 0.1
    )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_similarity_is_rejected(monkeypatch, value):
    features = Features("unused")
    monkeypatch.setattr(
        features, "_encode", lambda text: np.array([value if text == "a" else 1.0])
    )
    with pytest.raises(ValueError, match="Non-finite embedding similarity"):
        features.similarity("a", "b")


@pytest.mark.parametrize("field", ["prompt", "instruction"])
def test_only_top_level_command_text_uses_embeddings(field, monkeypatch):
    features = Features("unused")
    monkeypatch.setattr(features, "similarity", lambda *_: 0.75)
    old, new = {field: "lift"}, {field: "raise"}
    assert physical_change(new, old, {}, features, include_strings=True) == 0.25
    assert (
        physical_change(
            {"args": new}, {"args": old}, {}, features, include_strings=True
        )
        == 1.0
    )
