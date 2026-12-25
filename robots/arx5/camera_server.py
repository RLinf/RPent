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

import argparse
import signal
from collections.abc import Mapping
from contextlib import ExitStack, closing
from pathlib import Path
from urllib.parse import urlsplit

from robots.arx5.cameras import capture_observation, open_cameras
from robots.arx5.env_client import Arx5EnvClient
from robots.arx5.observation import CAMERAS, ArxConfig
from rpent.utils.rpc.rpc_facade import RpcFacade


class CameraFacade(RpcFacade):
    """Serialize full RGB-D captures using the facade's exclusive RPC lock."""

    def __init__(self, cameras: dict, clients: Mapping[str, Arx5EnvClient]) -> None:
        super().__init__()

        def poses() -> dict:
            return {side: client.observe() for side, client in clients.items()}

        previous = {}

        def capture(*, after_s=None, views=CAMERAS):
            if (
                not views
                or len(set(views)) != len(views)
                or not set(views) <= cameras.keys()
            ):
                raise ValueError("Expected distinct configured camera names")
            return capture_observation(
                {name: cameras[name] for name in views},
                poses,
                after_s=after_s,
                previous=previous,
            )

        self._rpc["env.get_observation"] = capture


def main() -> None:
    """Start a loopback-only service with exclusive ownership of the cameras."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station-config", type=Path, required=True)
    args = parser.parse_args()
    station = ArxConfig.load(args.station_config)
    endpoint = urlsplit(station.camera_endpoint)
    with ExitStack() as stack:
        clients = {
            side: stack.enter_context(closing(Arx5EnvClient(side, arm)))
            for side, arm in station.arms.items()
        }
        cameras = stack.enter_context(open_cameras(station))
        facade = CameraFacade(cameras, clients)
        signal.signal(signal.SIGTERM, lambda *_: facade._shutdown_event.set())
        facade.serve(transport="http", host="127.0.0.1", port=endpoint.port)


if __name__ == "__main__":
    main()
