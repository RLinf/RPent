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

"""Connect to SAM3 or launch its local RPC worker."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpent.utils.config import get_repo_root, resolve_cuda_device
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.rpc import RpcClient, make_rpc_client


def add_sam3_args(parser: argparse.ArgumentParser) -> None:
    """Add connection and GPU options for the SAM3 worker."""
    parser.add_argument(
        "--sam3-endpoint",
        help="Connect to an existing SAM3 RPC service at [protocol://]host:port "
        "(http or socket). When SAM3 is enabled and this option is omitted, "
        "RPent starts a local worker using model-sam3 and SAM3_CHECKPOINT_PATH.",
    )
    parser.add_argument(
        "--sam3-cuda-device",
        type=int,
        help="The local SAM3 worker may share GPUs with other services. "
        "Defaults to --cuda-device, then inherits CUDA_VISIBLE_DEVICES.",
    )


def spawn_sam3_server(
    args: argparse.Namespace, output_dir: Path
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Return the owned local worker or a connection to a borrowed server."""
    if args.sam3_endpoint is not None:
        return None, make_rpc_client(args.sam3_endpoint)

    host, port = "127.0.0.1", pick_free_port()
    device = resolve_cuda_device(args, "sam3")
    daemon = ProcessDaemon(
        name="sam3_server",
        cmd=[
            sys.executable,
            str(get_repo_root() / "components" / "models" / "sam3" / "server.py"),
            "--transport",
            "http",
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
        ],
        env_overrides={"CUDA_VISIBLE_DEVICES": str(device)}
        if device is not None
        else None,
        log_path=str(output_dir / "sam3_server.log"),
    )
    daemon.start()
    return daemon, make_rpc_client(f"http://{host}:{port}")
