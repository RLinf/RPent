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

"""Serve station RGB-D without owning either arm SDK."""

from __future__ import annotations

import argparse
import signal
from contextlib import ExitStack, closing
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from robots.arx5.cameras import CameraFrameHub, capture_observation, open_cameras
from robots.arx5.env_client import Arx5EnvClient
from robots.arx5.observation import ArxConfig
from rpent.utils.rpc.rpc_facade import RpcFacade

if TYPE_CHECKING:
    from rlinf.robotics.parts.cameras import RealSenseCamera


class CameraFacade(RpcFacade):
    """Serialize full captures while allowing concurrent cached frame reads."""

    def __init__(
        self,
        station: ArxConfig,
        cameras: dict[str, RealSenseCamera],
        clients: dict[str, Arx5EnvClient],
    ) -> None:
        super().__init__()
        capture_lock = Lock()

        def poses() -> dict[str, dict]:
            return {side: client.observe() for side, client in clients.items()}

        def capture(*, after_s: float | None = None) -> dict:
            with capture_lock:
                return capture_observation(cameras, poses, after_s=after_s)

        self._rpc["env.get_observation"] = capture
        if station.live_observation.enabled:
            hub = CameraFrameHub(cameras, station)
            self._rpc["env.get_live_frames"] = hub.live
            self._rpc["env.get_depth_by_frame_id"] = hub.depth
        self._readonly_methods.update(self._rpc)


def main() -> None:
    """Start a loopback-only service with exclusive ownership of the cameras."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station-config", type=Path, required=True)
    args = parser.parse_args()
    station = ArxConfig.load(args.station_config)
    endpoint = urlsplit(station.camera_endpoint or "")
    if not endpoint.port or endpoint.hostname != "127.0.0.1":
        parser.error("Expected camera_endpoint http://127.0.0.1:PORT")
    with ExitStack() as stack:
        clients = {
            side: stack.enter_context(closing(Arx5EnvClient(side, arm)))
            for side, arm in station.arms.items()
        }
        cameras = stack.enter_context(open_cameras(station))
        facade = CameraFacade(station, cameras, clients)
        signal.signal(signal.SIGTERM, lambda *_: facade._shutdown_event.set())
        facade.serve(transport="http", host="127.0.0.1", port=endpoint.port)


if __name__ == "__main__":
    main()
