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

"""Configurable Sim2Real geometric 3D back-projection & depth perturbations.

Stage 3 defaults focus cleanly on the dominant real-robot failure modes observed
on physical Franka + RealSense D435i deployments:
  1. Per-episode, per-camera world-space 3D translation bias on back-projected
     geometry (asymmetric: larger on external cameras, smaller on wrist cameras,
     halved when an episode has no wrist camera);
  2. RealSense D435i wrist near-field depth blind zone (< 12 cm -> NaN);
  3. Group-level 50/50 clean-vs-perturbed mixing so clean simulation benchmarks
     preserve zero regression while perturbed groups train closed-loop RGB
     visual-servoing recovery.

All observation perturbations run once per capture inside ``RecordedPerception``
before SAM3 and SGLang encoding, guaranteeing identical RGB/depth views for
segmentation, back-projection, and VLM replay (preserving SGLang SHA-256
multimodal prefix checks).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Sim2RealPerturbationConfig:
    """Knobs for Stage 3 Sim2Real observation/control regularization."""

    enabled: bool = False
    # Episode/group-level activation probability (1.0 for explicit custom configs;
    # stage3_default() sets 0.50 so 50% of GRPO groups stay strictly clean).
    perturb_prob: float = 1.0
    # Per-episode, per-camera world-frame 3D back-projection bias (metres).
    # XY uses polar annulus sampling r ~ U(min, max), theta ~ U(0, 2*pi);
    # Z uses uniform sampling dz ~ U(-z, +z).
    ext_xy_bias_min_m: float = 0.0
    ext_xy_bias_max_m: float = 0.0
    ext_z_bias_m: float = 0.0
    wrist_xy_bias_min_m: float = 0.0
    wrist_xy_bias_max_m: float = 0.0
    wrist_z_bias_m: float = 0.0
    # Scale factor applied to external bias when an episode has no wrist camera.
    no_wrist_scale: float = 0.5
    # RealSense D435 wrist near-field cutoff (< 12 cm -> NaN); never drops full channel.
    wrist_min_depth_m: float = 0.12
    # Legacy optional knobs (default 0.0 / disabled in Stage 3; kept for backward
    # compatibility with explicit custom configs and regression tests).
    depth_noise_a_m: float = 0.0
    depth_noise_b_m: float = 0.0
    edge_dropout_prob: float = 0.0
    edge_grad_thresh_m: float = 0.015
    specular_hole_ratio: float = 0.0
    specular_patch_size: int = 8
    ext_trans_jitter_m: float = 0.0
    ext_rot_jitter_deg: float = 0.0
    wrist_trans_jitter_m: float = 0.0
    wrist_rot_jitter_deg: float = 0.0
    photometric_jitter: float = 0.0
    rgb_noise_std: float = 0.0
    jpeg_quality_min: int = 0
    jpeg_quality_max: int = 0
    blur_prob: float = 0.0
    tcp_residual_m: float = 0.0
    gripper_contact_delay_prob: float = 0.0
    # Shared robust 3D point filtering (active on Real Franka via real_robot_filter()).
    robust_point_filter: bool = False
    mad_sigma: float = 3.5
    mask_erode_px: int = 0

    @classmethod
    def stage3_default(cls) -> "Sim2RealPerturbationConfig":
        """Focused geometric Stage 3 preset (50/50 clean mix, RGB untouched)."""
        return cls(
            enabled=True,
            perturb_prob=0.50,
            ext_xy_bias_min_m=0.008,
            ext_xy_bias_max_m=0.020,
            ext_z_bias_m=0.010,
            wrist_xy_bias_min_m=0.002,
            wrist_xy_bias_max_m=0.008,
            wrist_z_bias_m=0.005,
            no_wrist_scale=0.5,
            wrist_min_depth_m=0.12,
            robust_point_filter=False,
            mask_erode_px=0,
        )

    @classmethod
    def real_robot_filter(cls) -> "Sim2RealPerturbationConfig":
        """Disable synthetic noise while keeping robust MAD/IQR + mask erosion active."""
        return cls(
            enabled=False, robust_point_filter=True, mad_sigma=3.5, mask_erode_px=1
        )

    @classmethod
    def from_mapping(cls, raw: dict[str, Any] | None) -> "Sim2RealPerturbationConfig":
        if not raw:
            return cls()
        if raw.get("preset") == "stage3":
            base = cls.stage3_default().__dict__.copy()
            base.update({k: v for k, v in raw.items() if k in base})
            return cls(**base)
        valid = cls().__dict__.copy()
        valid.update({k: v for k, v in raw.items() if k in valid})
        return cls(**valid)

    @classmethod
    def from_env(cls) -> "Sim2RealPerturbationConfig":
        spec = os.environ.get("RPENT_SIM2REAL_CONFIG", "").strip()
        if not spec:
            return cls()
        if spec.lower() in {"stage3", "1", "true", "on"}:
            return cls.stage3_default()
        if spec.startswith("{"):
            return cls.from_mapping(json.loads(spec))
        path = Path(spec).expanduser()
        if path.is_file():
            return cls.from_mapping(json.loads(path.read_text(encoding="utf-8")))
        raise ValueError(f"Unsupported RPENT_SIM2REAL_CONFIG value: {spec!r}")


def is_wrist_camera(camera_name: str) -> bool:
    low = camera_name.lower()
    return any(tok in low for tok in ("wrist", "hand_camera", "gripper"))


def erode_mask(mask: np.ndarray, pixels: int = 1) -> np.ndarray:
    """Lightly erode a 2D boolean mask to shed RealSense flying-pixel edges.

    Falls back to the original mask if erosion would leave too few pixels.
    """
    if pixels <= 0 or mask.ndim != 2 or not mask.any():
        return mask
    eroded = binary_erosion(mask, iterations=int(pixels))
    return eroded if int(eroded.sum()) >= 12 else mask


def filter_robust_points(
    points: np.ndarray, *, mad_sigma: float = 3.5, min_keep: int = 8
) -> np.ndarray:
    """Reject 3D depth flying-pixel outliers via per-axis Median Absolute Deviation."""
    if len(points) < max(min_keep, 10):
        return points
    med = np.median(points, axis=0)
    abs_dev = np.abs(points - med)
    mad = np.median(abs_dev, axis=0)
    # 1.4826 scales MAD to Gaussian std; clamp floor to 5 mm so tight flat planes survive.
    scale = np.maximum(1.4826 * mad, 0.005)
    keep = np.all(abs_dev <= float(mad_sigma) * scale, axis=1)
    return points[keep] if int(keep.sum()) >= min_keep else points


def _seed_uint32(seed_key: str) -> int:
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _cam2world_from_calibration(calibration: dict[str, Any]) -> np.ndarray | None:
    if "extrinsic_cam2world" in calibration:
        return np.asarray(calibration["extrinsic_cam2world"], dtype=np.float64)
    if "camera_to_world" in calibration:
        # RoboDojo stores USD (+X right, +Y up, -Z forward); convert to OpenCV axes.
        return np.asarray(calibration["camera_to_world"], dtype=np.float64) @ np.diag(
            [
                1.0,
                -1.0,
                -1.0,
                1.0,
            ]
        )
    return None


class Sim2RealPerturber:
    """Episode-seeded geometric & sensor perturber for Stage 3 Sim2Real RL."""

    def __init__(
        self,
        config: Sim2RealPerturbationConfig,
        *,
        episode_seed: int = 0,
        has_wrist_camera: bool = True,
    ) -> None:
        self.config = config
        self._episode_seed = int(episode_seed)
        self._has_wrist_camera = bool(has_wrist_camera)
        self._ep_rng = np.random.default_rng(self._episode_seed)
        self._cam_jitters: dict[str, np.ndarray] = {}
        self._cam_world_biases: dict[tuple[str, bool], np.ndarray] = {}
        prob = float(config.perturb_prob)
        if not config.enabled or prob <= 0.0:
            self.episode_perturbed = False
        elif prob >= 1.0:
            self.episode_perturbed = True
        else:
            gate_rng = np.random.default_rng(_seed_uint32(f"{self._episode_seed}:gate"))
            self.episode_perturbed = bool(float(gate_rng.random()) < prob)
        # Episode-consistent photometric parameters (only used when legacy > 0).
        j = float(config.photometric_jitter)
        self._brightness = (
            float(self._ep_rng.uniform(1.0 - j, 1.0 + j)) if j > 0 else 1.0
        )
        self._contrast = float(self._ep_rng.uniform(1.0 - j, 1.0 + j)) if j > 0 else 1.0
        self._gamma = (
            float(self._ep_rng.uniform(1.0 - 0.5 * j, 1.0 + 0.5 * j)) if j > 0 else 1.0
        )
        self._channel_gain = (
            self._ep_rng.uniform(1.0 - 0.5 * j, 1.0 + 0.5 * j, size=(1, 1, 3))
            if j > 0
            else np.ones((1, 1, 3), dtype=np.float64)
        )

    def _has_rgb_perturbation(self) -> bool:
        cfg = self.config
        return bool(
            cfg.photometric_jitter > 0
            or cfg.rgb_noise_std > 0
            or cfg.blur_prob > 0
            or (
                cfg.jpeg_quality_max > 0
                and cfg.jpeg_quality_min <= cfg.jpeg_quality_max
            )
        )

    def _world_bias_m(
        self, camera: str, *, has_wrist_camera: bool | None = None
    ) -> np.ndarray:
        """Per-episode, per-camera constant world-frame 3D bias [dx, dy, dz] in metres."""
        if not self.episode_perturbed:
            return np.zeros(3, dtype=np.float64)
        eff_has_wrist = (
            self._has_wrist_camera
            if has_wrist_camera is None
            else bool(has_wrist_camera)
        )
        key = (camera, eff_has_wrist)
        if key not in self._cam_world_biases:
            cfg = self.config
            rng = np.random.default_rng(
                _seed_uint32(f"{self._episode_seed}:bias:{camera}")
            )
            wrist = is_wrist_camera(camera)
            if wrist:
                r_min = max(0.0, float(cfg.wrist_xy_bias_min_m))
                r_max = max(r_min, float(cfg.wrist_xy_bias_max_m))
                z_lim = max(0.0, float(cfg.wrist_z_bias_m))
            else:
                scale = 1.0 if eff_has_wrist else max(0.0, float(cfg.no_wrist_scale))
                r_min = max(0.0, float(cfg.ext_xy_bias_min_m)) * scale
                r_max = max(r_min, float(cfg.ext_xy_bias_max_m)) * scale
                z_lim = max(0.0, float(cfg.ext_z_bias_m)) * scale
            dx = dy = dz = 0.0
            if r_max > 0.0:
                radius = float(rng.uniform(r_min, r_max))
                theta = float(rng.uniform(0.0, 2.0 * np.pi))
                dx = radius * float(np.cos(theta))
                dy = radius * float(np.sin(theta))
            if z_lim > 0.0:
                dz = float(rng.uniform(-z_lim, z_lim))
            self._cam_world_biases[key] = np.array([dx, dy, dz], dtype=np.float64)
        return self._cam_world_biases[key]

    def _extrinsic_jitter(self, camera: str) -> np.ndarray:
        if not self.episode_perturbed:
            return np.eye(4, dtype=np.float64)
        if camera not in self._cam_jitters:
            rng = np.random.default_rng(
                _seed_uint32(f"{self._episode_seed}:ext:{camera}")
            )
            wrist = is_wrist_camera(camera)
            t_lim = (
                self.config.wrist_trans_jitter_m
                if wrist
                else self.config.ext_trans_jitter_m
            )
            r_lim_rad = np.deg2rad(
                self.config.wrist_rot_jitter_deg
                if wrist
                else self.config.ext_rot_jitter_deg
            )
            mat = np.eye(4, dtype=np.float64)
            if r_lim_rad > 0:
                axis = rng.normal(size=3)
                norm = float(np.linalg.norm(axis))
                if norm > 1e-8:
                    angle = float(rng.uniform(-r_lim_rad, r_lim_rad))
                    mat[:3, :3] = Rotation.from_rotvec(axis / norm * angle).as_matrix()
            if t_lim > 0:
                mat[:3, 3] = rng.uniform(-t_lim, t_lim, size=3)
            self._cam_jitters[camera] = mat
        return self._cam_jitters[camera]

    def _perturb_rgb(self, rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if not self._has_rgb_perturbation():
            return rgb
        cfg = self.config
        img = np.asarray(rgb[..., :3], dtype=np.float32) / 255.0
        if cfg.photometric_jitter > 0:
            img = np.clip(img, 0.0, 1.0)
            img = np.power(img, self._gamma)
            img = (img - 0.5) * self._contrast + 0.5
            img = img * self._brightness * self._channel_gain
        img = np.clip(img * 255.0, 0.0, 255.0)
        if cfg.rgb_noise_std > 0:
            img = np.clip(
                img + rng.normal(0.0, cfg.rgb_noise_std, size=img.shape), 0.0, 255.0
            )
        out = img.astype(np.uint8)
        pil_img = Image.fromarray(out)
        if cfg.blur_prob > 0 and float(rng.random()) < cfg.blur_prob:
            pil_img = pil_img.filter(
                ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.8)))
            )
        if cfg.jpeg_quality_max > 0 and cfg.jpeg_quality_min <= cfg.jpeg_quality_max:
            quality = int(rng.integers(cfg.jpeg_quality_min, cfg.jpeg_quality_max + 1))
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            pil_img = Image.open(buf).convert("RGB")
        return np.asarray(pil_img, dtype=np.uint8)

    def _perturb_world(
        self,
        camera: str,
        world: np.ndarray,
        calibration: dict[str, Any],
        rng: np.random.Generator,
        *,
        has_wrist_camera: bool | None = None,
    ) -> np.ndarray:
        cfg = self.config
        pts = np.asarray(world, dtype=np.float32).copy()
        valid = np.all(np.isfinite(pts), axis=-1)
        if not valid.any():
            return pts

        bias = self._world_bias_m(camera, has_wrist_camera=has_wrist_camera)
        jitter = self._extrinsic_jitter(camera)
        has_cam_jitter = bool(np.any(jitter != np.eye(4, dtype=np.float64)))
        needs_cam_frame = bool(
            (is_wrist_camera(camera) and cfg.wrist_min_depth_m > 0)
            or cfg.edge_dropout_prob > 0
            or cfg.specular_hole_ratio > 0
            or cfg.depth_noise_a_m > 0
            or cfg.depth_noise_b_m > 0
            or has_cam_jitter
        )

        cam2world = _cam2world_from_calibration(calibration)
        if cam2world is None or not needs_cam_frame:
            if np.any(bias != 0.0):
                pts[valid] += bias.astype(np.float32)
            if cam2world is None and cfg.depth_noise_a_m > 0:
                noise = rng.normal(0.0, cfg.depth_noise_a_m, size=pts.shape).astype(
                    np.float32
                )
                pts[valid] += noise[valid]
            return pts

        world2cam = np.linalg.inv(cam2world)
        r_wc = world2cam[:3, :3].astype(np.float32)
        t_wc = world2cam[:3, 3].astype(np.float32)
        cam_pts = np.einsum("ij,...j->...i", r_wc, pts) + t_wc
        z = cam_pts[..., 2]
        valid &= np.isfinite(z) & (z > 0.0)
        if not valid.any():
            return pts

        # 1) Wrist camera RealSense near-field blind zone (< wrist_min_depth_m).
        if is_wrist_camera(camera) and cfg.wrist_min_depth_m > 0:
            valid &= z >= cfg.wrist_min_depth_m

        # 2) Legacy optional edge flying-pixel dropout at steep depth discontinuities.
        if cfg.edge_dropout_prob > 0 and z.ndim == 2:
            z_safe = np.where(valid, z, np.nan)
            gy = np.abs(np.diff(z_safe, axis=0, prepend=z_safe[:1, :]))
            gx = np.abs(np.diff(z_safe, axis=1, prepend=z_safe[:, :1]))
            edge = (
                np.isfinite(gy)
                & np.isfinite(gx)
                & (np.maximum(gy, gx) >= cfg.edge_grad_thresh_m)
            )
            drop_edge = edge & (rng.random(z.shape) < cfg.edge_dropout_prob)
            valid &= ~drop_edge

        # 3) Legacy optional specular / dark-surface patch NaN holes.
        if cfg.specular_hole_ratio > 0 and z.ndim == 2:
            h, w = z.shape
            ps = max(2, int(cfg.specular_patch_size))
            gh, gw = max(1, (h + ps - 1) // ps), max(1, (w + ps - 1) // ps)
            grid_drop = rng.random((gh, gw)) < cfg.specular_hole_ratio
            full_drop = np.repeat(np.repeat(grid_drop, ps, axis=0), ps, axis=1)[:h, :w]
            valid &= ~full_drop

        # 4) Legacy optional quadratic axial depth noise along optical rays.
        if cfg.depth_noise_a_m > 0 or cfg.depth_noise_b_m > 0:
            sigma = cfg.depth_noise_a_m + cfg.depth_noise_b_m * (z**2)
            dz = rng.normal(0.0, 1.0, size=z.shape).astype(np.float32) * sigma
            scale = np.where(
                valid & (z > 1e-4),
                np.maximum(0.05, (z + dz) / np.maximum(z, 1e-4)),
                1.0,
            )
            cam_pts = cam_pts * scale[..., None]

        # 5) Per-episode camera-local jitter + world-frame 3D bias.
        jittered_c2w = (cam2world @ jitter).astype(np.float64)
        jittered_c2w[:3, 3] += bias
        j32 = jittered_c2w.astype(np.float32)
        out = np.einsum("ij,...j->...i", j32[:3, :3], cam_pts) + j32[:3, 3]
        out[~valid] = np.nan
        return out.astype(np.float32)

    def _perturb_depth(
        self,
        camera: str,
        depth_m: np.ndarray,
        calibration: dict[str, Any],
        rng: np.random.Generator,
        *,
        has_wrist_camera: bool | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        cfg = self.config
        z = np.asarray(depth_m, dtype=np.float32).copy()
        valid = np.isfinite(z) & (z > 0.0)
        if not valid.any():
            return z, calibration

        if is_wrist_camera(camera) and cfg.wrist_min_depth_m > 0:
            valid &= z >= cfg.wrist_min_depth_m

        if cfg.edge_dropout_prob > 0 and z.ndim == 2:
            z_safe = np.where(valid, z, np.nan)
            gy = np.abs(np.diff(z_safe, axis=0, prepend=z_safe[:1, :]))
            gx = np.abs(np.diff(z_safe, axis=1, prepend=z_safe[:, :1]))
            edge = (
                np.isfinite(gy)
                & np.isfinite(gx)
                & (np.maximum(gy, gx) >= cfg.edge_grad_thresh_m)
            )
            drop_edge = edge & (rng.random(z.shape) < cfg.edge_dropout_prob)
            valid &= ~drop_edge

        if cfg.specular_hole_ratio > 0 and z.ndim == 2:
            h, w = z.shape
            ps = max(2, int(cfg.specular_patch_size))
            gh, gw = max(1, (h + ps - 1) // ps), max(1, (w + ps - 1) // ps)
            grid_drop = rng.random((gh, gw)) < cfg.specular_hole_ratio
            full_drop = np.repeat(np.repeat(grid_drop, ps, axis=0), ps, axis=1)[:h, :w]
            valid &= ~full_drop

        if cfg.depth_noise_a_m > 0 or cfg.depth_noise_b_m > 0:
            sigma = cfg.depth_noise_a_m + cfg.depth_noise_b_m * (z**2)
            dz = rng.normal(0.0, 1.0, size=z.shape).astype(np.float32) * sigma
            z = np.where(valid & (z > 1e-4), np.maximum(0.05 * z, z + dz), z)

        z[~valid] = np.nan
        new_cal = dict(calibration)
        jitter = self._extrinsic_jitter(camera)
        bias = self._world_bias_m(camera, has_wrist_camera=has_wrist_camera)
        if "extrinsic_cam2world" in new_cal:
            c2w = np.asarray(new_cal["extrinsic_cam2world"], dtype=np.float64)
            perturbed = c2w @ jitter
            perturbed[:3, 3] = perturbed[:3, 3] + bias
            new_cal["extrinsic_cam2world"] = perturbed.tolist()
        elif "camera_to_world" in new_cal:
            c2w = np.asarray(new_cal["camera_to_world"], dtype=np.float64)
            perturbed = c2w @ jitter
            perturbed[:3, 3] = perturbed[:3, 3] + bias
            new_cal["camera_to_world"] = perturbed.tolist()
        return z.astype(np.float32), new_cal

    def perturb_capture(
        self,
        camera: str,
        raw_rgb: np.ndarray,
        world_or_depth: np.ndarray,
        calibration: dict[str, Any],
        *,
        step_idx: int = 0,
        has_wrist_camera: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Apply deterministic Sim2Real perturbations prior to SAM3 and VLM encoding."""
        if not self.episode_perturbed:
            return raw_rgb, world_or_depth, calibration
        rng = np.random.default_rng(
            _seed_uint32(f"{self._episode_seed}:step{step_idx}:{camera}")
        )
        new_rgb = (
            self._perturb_rgb(raw_rgb, rng) if self._has_rgb_perturbation() else raw_rgb
        )
        if world_or_depth is None:
            return new_rgb, None, calibration
        arr = np.asarray(world_or_depth)
        if arr.ndim == 2:
            new_depth, new_cal = self._perturb_depth(
                camera, arr, calibration, rng, has_wrist_camera=has_wrist_camera
            )
            return new_rgb, new_depth, new_cal
        new_world = self._perturb_world(
            camera, arr, calibration, rng, has_wrist_camera=has_wrist_camera
        )
        return new_rgb, new_world, calibration

    def sample_tcp_residual(self, step_idx: int) -> np.ndarray:
        """Return a small 3D execution residual vector in metres (zeros when disabled)."""
        if not self.episode_perturbed or self.config.tcp_residual_m <= 0:
            return np.zeros(3, dtype=np.float64)
        rng = np.random.default_rng(
            _seed_uint32(f"{self._episode_seed}:tcp:{step_idx}")
        )
        lim = float(self.config.tcp_residual_m)
        return rng.uniform(-lim, lim, size=3)

    def should_inject_gripper_delay(self, step_idx: int) -> bool:
        if not self.episode_perturbed or self.config.gripper_contact_delay_prob <= 0:
            return False
        rng = np.random.default_rng(
            _seed_uint32(f"{self._episode_seed}:grip:{step_idx}")
        )
        return bool(float(rng.random()) < self.config.gripper_contact_delay_prob)
