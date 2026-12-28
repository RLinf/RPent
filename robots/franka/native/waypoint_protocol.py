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

"""Wire contract shared by Waypoint preflight, client and the owning RPC worker."""

from collections.abc import Mapping


class ControllerStopped(RuntimeError):
    """A stopped hardware controller reported by its owning worker."""


WAYPOINT_PROTOCOL = "waypoint-v1"


def waypoint_protocol_error(
    peer: Mapping[str, object], arm: str | None = None
) -> str | None:
    """Return the incompatibility before either side starts native motion."""
    version = peer.get("waypoint_protocol")
    if version != WAYPOINT_PROTOCOL:
        return (
            "--controller waypoint requires the updated Franka RPC. "
            f"Waypoint protocol mismatch (local={WAYPOINT_PROTOCOL}, peer={version or 'unversioned'}). "
            "Reconnecting an arm does not reload the RPC worker."
        )
    if peer.get("supports_waypoint") is False:
        return "Waypoint requires the RPent Franky and Robotiq drivers and the SDK built by robots/franka/native/sdk/build.sh."
    if arm is not None and "waypoint_arms" in peer:
        required = {"left", "right"} if arm == "dual" else {arm}
        available = peer["waypoint_arms"]
        if not isinstance(available, list) or not required.issubset(available):
            return f"Waypoint unavailable for {arm}. Check the Robotiq drivers and build/waypoint-sdk on the arm owners."
    return None


if __name__ == "__main__":
    import json
    import sys

    # run_eval.sh can reset the rig before starting the Python evaluator.
    error = waypoint_protocol_error(json.load(sys.stdin)["result"], sys.argv[1])
    if error:
        sys.exit(f"[run_eval] {error}")
