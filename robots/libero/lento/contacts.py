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

"""Robot-side re-exports for LIBERO Panda finger-pad contact sensing.

The MuJoCo / ``rlinf`` implementation lives in :mod:`components.sim.libero.contacts`
so ``components/sim/libero/env_server.py`` stays free of ``robots.*`` imports under
the ``#370`` one-way component layout.
"""

from __future__ import annotations

from components.sim.libero.contacts import (
    _PAD_CONTACTS_CMD,
    PAD_CONTACT_SCOPE,
    PAD_CONTACTS_SCHEMA,
    PAD_FORCE_THRESHOLD_N,
    PAD_GEOM_SIDES,
    ROBOT_BODY_PREFIXES,
    _PadContactConnection,
    format_contact_telemetry,
    pad_contact_worker,
    pad_contact_worker_port,
    read_pad_contacts,
    unwrap_robosuite_sim,
)

__all__ = [
    "PAD_CONTACTS_SCHEMA",
    "PAD_CONTACT_SCOPE",
    "PAD_FORCE_THRESHOLD_N",
    "PAD_GEOM_SIDES",
    "ROBOT_BODY_PREFIXES",
    "_PAD_CONTACTS_CMD",
    "_PadContactConnection",
    "format_contact_telemetry",
    "pad_contact_worker",
    "pad_contact_worker_port",
    "read_pad_contacts",
    "unwrap_robosuite_sim",
]
