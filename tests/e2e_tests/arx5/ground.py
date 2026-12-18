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

"""Ground one visible target in one ARX5 observation without moving the arms."""

import argparse
import json
from contextlib import closing
from pathlib import Path

from components.models.molmo.client import MolmoClient
from robots.arx5.env_client import Arx5EnvClient
from robots.arx5.observation import CAMERAS, ArxConfig, SnapshotClient, ground_surface


def main() -> None:
    """Print the grounding receipt and exit nonzero if the target was not found."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--camera", choices=CAMERAS, default="head")
    parser.add_argument("--query", required=True, help="A visible surface point.")
    args = parser.parse_args()
    config = ArxConfig.load(args.config)
    with closing(Arx5EnvClient("right", config.arms["right"])) as right:
        with closing(SnapshotClient(config, right)) as snapshots:
            snapshot = snapshots.capture()
    with closing(MolmoClient(config.molmo_endpoint)) as molmo:
        result = ground_surface(snapshot, molmo, args.query, args.camera)
    print(json.dumps(result, allow_nan=False))
    if not result["found"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
