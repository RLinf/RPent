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

"""The RPent reward service's independently frozen production settings."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

DINO_MODEL = "facebook/dinov2-base"
DINO_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
SIGLIP_MODEL = "google/siglip-so400m-patch14-384"
SIGLIP_REVISION = "9fdffc58afc957d1a03a25b10dba0329ab15c2a3"
CALIBRATION_SHA256 = "3bdd828bb21b485815316425c218d9c14ac959f7ab971751ab46a155a97d1268"
SCORER_VERSION = f"robopaint-v4.1-{CALIBRATION_SHA256[:12]}"


@dataclass(frozen=True)
class ScorerConfig:
    """Calibration for the production v4.1 reward."""

    version: str = SCORER_VERSION
    tau_lab: float = 14.0
    tau_color: float = 22.0
    siglip_bias: float = 0.18
    subject_radius: int = 2
    subject_sigma: float = 1.0
    structure_weight: float = 0.0
    area_tolerance: float = 1.25
    area_slope: float = 2.0
    semantic_stage1: float = 0.15
    semantic_stage2: float = 0.30


SCORER_CONFIG = ScorerConfig()

_DINO_HASHES = {
    "config.json": "f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70",
    "preprocessor_config.json": "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
    "model.safetensors": "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
}
_SIGLIP_HASHES = {
    "config.json": "adc04928d8fd19a61822584fe0cf2e813e5ebac17f3e49fb1ea096860ae6457b",
    "preprocessor_config.json": "f59da2f87c3cd079bd4f8f3037e81b277c60c498e279a8020331f67a5a3157e8",
    "model.safetensors": "ea2abad2b7f8a9c1aa5e49a244d5d57ffa71c56f720c94bc5d240ef4d6e1d94a",
}


def model_file_hashes(directory: Path) -> dict[str, str]:
    """Hash model weights and the configuration files that control preprocessing."""
    root = directory.resolve(strict=True)
    checkpoints = sorted(root.glob("*.safetensors"))
    if not checkpoints:
        raise ValueError(f"Expected model safetensors in {root}")
    files = [root / "config.json", root / "preprocessor_config.json", *checkpoints]
    files.extend(sorted(root.glob("*.safetensors.index.json")))
    digests = {}
    for file in files:
        sha = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(chunk)
        digests[file.name] = sha.hexdigest()
    return digests


def _authenticated_model(
    source: str,
    repository: str,
    revision: str,
    expected: dict[str, str],
    *,
    local_files_only: bool,
) -> str:
    if source == repository:
        from huggingface_hub import snapshot_download

        source = snapshot_download(
            repository,
            revision=revision,
            allow_patterns=list(expected),
            local_files_only=local_files_only,
        )
    root = Path(source).resolve(strict=True)
    actual = model_file_hashes(root)
    mismatches = sorted(
        name
        for name in set(actual) | set(expected)
        if actual.get(name) != expected.get(name)
    )
    if mismatches:
        raise ValueError(
            f"Frozen checkpoint mismatch for {repository}: {', '.join(mismatches)}"
        )
    return str(root)


def resolve_production_models(
    dino: str, siglip: str, *, local_files_only: bool
) -> tuple[str, str]:
    """Resolve and authenticate both snapshots before the service reports its frozen ID."""
    return (
        _authenticated_model(
            dino,
            DINO_MODEL,
            DINO_REVISION,
            _DINO_HASHES,
            local_files_only=local_files_only,
        ),
        _authenticated_model(
            siglip,
            SIGLIP_MODEL,
            SIGLIP_REVISION,
            _SIGLIP_HASHES,
            local_files_only=local_files_only,
        ),
    )
