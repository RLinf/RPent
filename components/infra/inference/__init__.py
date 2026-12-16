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

"""Standalone role-based inference client, transport, and discovery layer."""

from components.infra.inference.clients import (
    AMActorClient,
    CustomRoleClient,
    GrounderClient,
    SegmenterClient,
)
from components.infra.inference.config import InferenceConfig, RoleEndpointConfig
from components.infra.inference.contracts import (
    ALL_MODEL_ROLES,
    OPENAI_HTTP_ROLES,
    RPC_ROLES,
    AMActor,
    CustomRole,
    Grounder,
    GroundResult,
    ModelRole,
    PerceivedRegion,
    PerceiveFrame,
    PerceiveResult,
    Segmenter,
    SegmentResult,
    VerifyResult,
    parse_model_role,
    split_model_role,
)
from components.infra.inference.discovery import (
    MANIFEST_PATH,
    InferenceContext,
    ManifestDiscoveryError,
    RUAInferManifest,
    build_inference_context,
    fetch_ruainfer_manifest,
)
from components.infra.inference.server import RoleRpcServer
from components.infra.inference.transport import (
    DEFAULT_RPC_TIMEOUT_S,
    JSON_MEDIA_TYPE,
    MSGPACK_V1_MEDIA_TYPE,
    RoleRpcError,
    RoleRpcTransport,
)

__all__ = [
    "ALL_MODEL_ROLES",
    "AMActor",
    "AMActorClient",
    "CustomRole",
    "CustomRoleClient",
    "DEFAULT_RPC_TIMEOUT_S",
    "GroundResult",
    "Grounder",
    "GrounderClient",
    "InferenceConfig",
    "InferenceContext",
    "JSON_MEDIA_TYPE",
    "MANIFEST_PATH",
    "MSGPACK_V1_MEDIA_TYPE",
    "ManifestDiscoveryError",
    "ModelRole",
    "OPENAI_HTTP_ROLES",
    "PerceiveFrame",
    "PerceiveResult",
    "PerceivedRegion",
    "RPC_ROLES",
    "RUAInferManifest",
    "RoleEndpointConfig",
    "RoleRpcError",
    "RoleRpcServer",
    "RoleRpcTransport",
    "SegmentResult",
    "Segmenter",
    "SegmenterClient",
    "VerifyResult",
    "build_inference_context",
    "fetch_ruainfer_manifest",
    "parse_model_role",
    "split_model_role",
]
