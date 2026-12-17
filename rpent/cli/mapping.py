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

"""Entry point for the ``rpent-mapping`` console script.

The mapping helpers belong to the ``tool-mapping`` component, which no core
module needs at import time. The import stays inside :func:`main` so a
core-only wheel keeps a working ``--help`` and reports a missing component
instead of failing to load.
"""

from __future__ import annotations

import sys

from rpent.install.require import MissingComponentError, require


def _print_uninstalled_help() -> int:
    """Describe the mapping CLI when its component is not installed."""
    print(
        "usage: rpent-mapping [-h] "
        "{prepare-stereo,raft-to-rgbd,refine-depth,init-template} ...\n"
        "\n"
        "Install offline mapping tools from an RPent checkout with\n"
        "`./rpent-install.sh install tool-mapping --venv .venv-mapping`.\n"
        "For refine-depth on a CUDA GPU, use a separate environment with\n"
        "`./rpent-install.sh install tool-mapping_lingbot --venv .venv-mapping-lingbot`."
    )
    return 0


def main() -> int:
    """Run the offline mapping CLI installed in this environment."""
    if "-h" in sys.argv or "--help" in sys.argv:
        try:
            from components.tools.mapping import cli
        except ModuleNotFoundError as exc:
            if (exc.name or "").split(".")[0] != "components":
                raise
            return _print_uninstalled_help()

        return cli.main()
    component = (
        "tool-mapping_lingbot" if sys.argv[1:2] == ["refine-depth"] else "tool-mapping"
    )
    try:
        cli = require(component, "components.tools.mapping.cli")
    except MissingComponentError as exc:
        print(exc, file=sys.stderr)
        return 1
    return cli.main()


if __name__ == "__main__":
    sys.exit(main())
