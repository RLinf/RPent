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


"""Observe an existing render product in Kit. Never step physics or run a verifier."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import omni.ext
import omni.kit.app
import omni.replicator.core as rep
import omni.usd
from pxr import Usd, UsdGeom, UsdRender
from scipy.spatial.transform import Rotation

from .calibration import _classify_camera_role_name, pose, robot_mounts


class _Camera:
    def __init__(self, product, path, folder):
        self.product = product
        self.path = path
        self.role = _classify_camera_role_name(path)
        # A viewer and a task camera may both look external. Keep the latest
        # frame per product so the backend can match the actual task RGB.
        key = hashlib.sha256(product.encode()).hexdigest()
        self.target = folder / f"{self.role}-{key}.npz"
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        self.rgb.attach([product])
        try:
            self.depth.attach([product])
        except Exception:
            self.rgb.detach([product])
            raise

    def close(self):
        self.target.unlink(missing_ok=True)
        self.depth.detach([self.product])
        self.rgb.detach([self.product])

    def publish(self, stage):
        image = np.asarray(self.rgb.get_data())
        if (
            image.ndim != 3
            or image.shape[2] < 3
            or image.dtype != np.uint8
            or not image.size
        ):
            return False
        rgb = image[:, :, :3]
        depth = np.asarray(self.depth.get_data(), dtype=np.float32)
        if depth.shape != rgb.shape[:2]:
            return False
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        target = self.target
        camera = UsdGeom.Camera.Get(stage, self.path)
        xyz, quat = pose(camera.GetPrim(), UsdGeom.GetStageMetersPerUnit(stage))
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
        matrix[:3, 3] = xyz
        params = {
            "path": self.path,
            "focal": camera.GetFocalLengthAttr().Get(),
            "ha": camera.GetHorizontalApertureAttr().Get(),
            "va": camera.GetVerticalApertureAttr().Get(),
            "hao": camera.GetHorizontalApertureOffsetAttr().Get(),
            "vao": camera.GetVerticalApertureOffsetAttr().Get(),
        }
        pending = target.with_suffix(".tmp")
        with pending.open("wb") as stream:
            np.savez(
                stream,
                rgb_digest=digest,
                depth=depth,
                camera=json.dumps(params),
                camera_to_world=matrix,
            )
        pending.replace(target)
        return True


class EpisodeSensors(omni.ext.IExt):
    """Attach depth to the task's render products inside its own Kit process."""

    def on_startup(self, ext_id):
        self.folder = Path(os.environ["RPENT_R1_CAMERA_DIR"])
        self.robot = os.environ["RPENT_R1_ROBOT"]
        self.cameras = {}
        self.stage_id = None
        self.warning = None
        self.subscription = (
            omni.kit.app.get_app()
            .get_post_update_event_stream()
            .create_subscription_to_pop(self._update, name="RPent episode depth")
        )

    def _detach(self):
        cameras, self.cameras = self.cameras, {}
        for camera in cameras.values():
            camera.close()

    def on_shutdown(self):
        self.subscription = None
        self._detach()

    def _sync_products(self, stage):
        root = stage.GetPrimAtPath("/Render")
        if not root:
            return
        found = {}
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdRender.Product):
                continue
            product = UsdRender.Product(prim)
            targets = product.GetCameraRel().GetTargets()
            if len(targets) != 1 or not str(targets[0]).startswith("/World/"):
                continue
            path = str(targets[0])
            found[str(prim.GetPath())] = path
        for product, camera in list(self.cameras.items()):
            if found.get(product) != camera.path:
                self.cameras.pop(product).close()
        for product, path in found.items():
            if product not in self.cameras:
                self.cameras[product] = _Camera(product, path, self.folder)

    def _update(self, _event):
        try:
            context = omni.usd.get_context()
            stage = context.get_stage()
            if stage is None:
                return
            if context.get_stage_id() != self.stage_id:
                self._detach()
                self.stage_id = context.get_stage_id()
            self._sync_products(stage)
            ready = {cam.role for cam in self.cameras.values() if cam.publish(stage)}
            target = self.folder / "mounts.json"
            if ready == {"external", "wrist"} and not target.exists():
                arms = robot_mounts(stage, self.robot)
                if arms:
                    pending = target.with_suffix(".tmp")
                    pending.write_text(json.dumps({"arms": arms}))
                    pending.replace(target)
        except Exception as error:
            # A task can destroy the stage before the next update. A missing
            # pair fails the strict check in RPent rather than reusing old data.
            import carb

            if self.warning != str(error):
                carb.log_warn(f"RPent could not sample cameras: {error}")
                self.warning = str(error)
