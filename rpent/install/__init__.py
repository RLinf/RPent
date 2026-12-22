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

"""Component manifests, resolution, and the ``rpent install`` installer."""

from __future__ import annotations

from typing import Any

_EXPORTS = {
    "Catalog": "rpent.install.manifest",
    "Component": "rpent.install.manifest",
    "FINGERPRINT_NAME": "rpent.install.installer",
    "InstallConfigError": "rpent.install.errors",
    "InstallError": "rpent.install.errors",
    "MissingComponentError": "rpent.install.require",
    "Resolution": "rpent.install.resolve",
    "discover": "rpent.install.manifest",
    "discover_components": "rpent.install.manifest",
    "fingerprint_path": "rpent.install.installer",
    "read_fingerprint": "rpent.install.installer",
    "require": "rpent.install.require",
    "resolve": "rpent.install.resolve",
    "write_fingerprint": "rpent.install.installer",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(module_name)
    return getattr(module, name)
