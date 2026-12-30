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

"""Tools package: stateless declarations, composable providers, and runtime Toolkit bus."""

from rpent.tools.base import (
    FINISH_TOOLS,
    ObservationMode,
    Tool,
    ToolPreExecutionError,
    ToolRefusedError,
    ToolResult,
    ToolSpec,
    ToolValidationError,
    finish_payload,
    iter_tools,
    tool,
    tool_error,
)
from rpent.tools.execution import (
    LockGroup,
    ToolCancelled,
    ToolLimitExceeded,
    ToolScheduler,
    current_tool_operation,
)
from rpent.tools.media import (
    CameraMetadata,
    ImageDeliveryPolicy,
    ImageKind,
    recorded_image,
    select_images,
)
from rpent.tools.protocol import (
    BaseToolProvider,
    BatchScopeProvider,
    EpisodeHooks,
    ToolProvider,
)
from rpent.tools.toolkit import Toolkit

__all__ = [
    "FINISH_TOOLS",
    "BaseToolProvider",
    "BatchScopeProvider",
    "CameraMetadata",
    "EpisodeHooks",
    "ImageDeliveryPolicy",
    "ImageKind",
    "LockGroup",
    "ObservationMode",
    "Tool",
    "ToolCancelled",
    "ToolLimitExceeded",
    "ToolPreExecutionError",
    "ToolProvider",
    "ToolRefusedError",
    "ToolResult",
    "ToolScheduler",
    "ToolSpec",
    "ToolValidationError",
    "Toolkit",
    "current_tool_operation",
    "finish_payload",
    "iter_tools",
    "recorded_image",
    "select_images",
    "tool",
    "tool_error",
]
