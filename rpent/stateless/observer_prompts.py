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

"""Prompt builders, image selection/encoding, and payload helpers for async observation."""

from __future__ import annotations

import ast
import base64
import io
import json
import math
import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

from rpent.stateless.contracts import TurnImage
from rpent.utils.logging import get_logger

logger = get_logger("async_observer")

DEFAULT_OBSERVER_ACTS: tuple[str, ...] = ("move_pose", "move_delta", "set_gripper")
DEFAULT_MID_ACT_SKIP_TOOLS: tuple[str, ...] = ("set_gripper",)

_OBSERVER_SYSTEM_PROMPT = """Robot anomaly monitor. Check ONLY for failures requiring replanning: missed/slipped grasp, dropped/wrong object, collision/jam, ACT failure, or unexpected target-object or destination-container displacement vs REFERENCE frames.
Normal arm/gripper motion between frames is expected—do NOT flag normal robot motion.
EMPTY-GRASP RULE FOR GRIPPER CLOSE (e.g. set_gripper with commanded_gripper=CLOSE/HOLD): If the completed tool closed the gripper and the wrist/eye_in_hand or primary camera shows the fingers fully closed on empty air/table with no object grasped (especially when finger_gap_m is near 0), you MUST output anomaly=true (severity="critical").
APPROACH DISPLACEMENT RULE: For move_pose or anchored approach move_delta, compare BEFORE-CELL REFERENCE / APPROACH ANCHOR (primary and wrist/eye_in_hand) vs POST-ACT CURRENT (primary and wrist/eye_in_hand) against target_query (note grounding metadata reflects the pre-motion snapshot). If target_query disappeared, shifted to another spot on the table, or is no longer present/reachable beneath the gripper (empty table/air instead of target_query), you MUST output anomaly=true (severity="critical").
TRANSPORT / DESTINATION DISPLACEMENT RULE: During CLOSE/HOLD lift or transport, compare BEFORE-CELL REFERENCE (primary) vs POST-ACT CURRENT (primary) for any shift/displacement of the task destination container (e.g. basket/tray/bowl) across the table (do NOT flag held-object slip if finger_gap_m > 0.01 and the object remains grasped).
OPEN RETREAT RULE: During an intentional upward OPEN retreat (dz > 0 after release), object staying behind is normal—flag ONLY physical collision or execution failure.
Output ONLY compact JSON (no prose, no markdown):
- If normal: {"anomaly":false}
- If anomalous: {"anomaly":true,"severity":"warning|critical","summary":"<=15 words","recommended_action":"<=10 words"}"""

_MID_ACT_OBSERVER_SYSTEM_PROMPT = """Mid-ACT robot anomaly monitor. You are inspecting an IN-PROGRESS motion primitive snapshot comparing BEFORE ACT / APPROACH ANCHOR vs CURRENT MID-ACT frames (primary + wrist/eye_in_hand) and robot telemetry.
Do NOT flag normal partial motion toward the goal (the arm has not finished moving yet).
HARD RULE FOR commanded_gripper=OPEN: When commanded_gripper is OPEN, NEVER flag "gripper is empty" or "not holding object" merely because the fingers are open. HOWEVER, during an OPEN descent or approach (e.g. move_delta/move_pose/move_to with dz <= 0.02), DIRECTLY COMPARE APPROACH ANCHOR / BEFORE ACT (wrist/eye_in_hand) vs CURRENT MID-ACT (wrist/eye_in_hand) and the primary view against target_query: if the target object that was directly beneath or in front of the gripper in BEFORE ACT or at the anchored location has suddenly disappeared, moved, or been shifted away so the gripper is now descending onto empty table/air (even if BEFORE ACT (wrist/eye_in_hand) already showed empty table after an earlier jump), you MUST IMMEDIATELY output {"anomaly":true,"severity":"critical","summary":"Target object displaced/missing under gripper during approach","recommended_action":"Abort approach and re-localize target"}. During an intentional upward OPEN retreat (dz > 0.02), object staying behind is expected—NEVER flag empty gripper or target disappearance. Also output anomaly=true for unexpected collision, jam, obstruction, or external interference.
RULES FOR commanded_gripper=CLOSE/HOLD: During a lift or transport motion, compare BEFORE ACT (primary) vs CURRENT MID-ACT (primary) and wrist view: output anomaly=true if the gripper is empty / closed on air (e.g. tiny finger_gap_m near 0 with nothing between fingers), if a held object slipped/dropped onto the table (only if finger_gap_m drops or object visibly falls—do NOT flag when finger_gap_m > 0.01 and object remains held), if the task destination/container (e.g. basket/tray/bowl) or target_query shifted/displaced across the table between BEFORE ACT (primary) and CURRENT MID-ACT (primary), or if collision/obstruction/interference occurs.
Output ONLY compact JSON (no prose, no markdown):
- If normal: {"anomaly":false}
- If anomalous: {"anomaly":true,"severity":"warning|critical","summary":"<=15 words","recommended_action":"<=10 words"}"""

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

_EXPLICIT_FAILURE_STATUSES = frozenset(
    {
        "execution_failed",
        "failed",
        "error",
        "localization_failed",
        "timeout",
        "timed_out",
    }
)


def _compact_value(value: Any, *, depth: int = 0) -> Any:
    """Drop oversized binary/ndarray payloads before sending ACT context to the observer VLM."""
    if depth > 4:
        return "..."
    if isinstance(value, Mapping):
        if len(value) == 1 and "__ndarray__" in value:
            spec = value["__ndarray__"]
            if isinstance(spec, Mapping):
                return {
                    "__ndarray__": {
                        "dtype": spec.get("dtype"),
                        "shape": spec.get("shape"),
                    }
                }
        out: dict[str, Any] = {}
        for k, v in value.items():
            if k in {"images", "rgb", "depth", "segmentation", "point_cloud"}:
                continue
            out[str(k)] = _compact_value(v, depth=depth + 1)
        return out
    if isinstance(value, list):
        if len(value) > 20:
            return [_compact_value(item, depth=depth + 1) for item in value[:20]] + [
                f"... ({len(value) - 20} more)"
            ]
        return [_compact_value(item, depth=depth + 1) for item in value]
    if isinstance(value, str) and len(value) > 1000:
        return value[:1000] + "... (truncated)"
    return value


def _extract_finger_gap_m(
    state_part: Mapping[str, Any], result_part: Any
) -> float | None:
    """Compute finger gap in meters from 2-element gripper joint positions if available."""
    candidates: list[Any] = []
    robot = state_part.get("robot")
    if isinstance(robot, Mapping):
        candidates.append(robot.get("gripper_qpos_m"))
        candidates.append(robot.get("gripper_qpos"))
    if isinstance(result_part, Mapping):
        candidates.append(result_part.get("gripper_qpos_m"))
        candidates.append(result_part.get("gripper_qpos"))
    for raw in candidates:
        if (
            isinstance(raw, (list, tuple))
            and len(raw) == 2
            and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw
            )
        ):
            return round(abs(float(raw[0]) - float(raw[1])), 4)
    return None


def _classify_commanded_gripper(
    arguments: Mapping[str, Any],
) -> tuple[str, str] | None:
    """Classify generic ``arguments.get('gripper')`` into semantic intent."""
    if "gripper" not in arguments:
        return None
    val = arguments["gripper"]
    if isinstance(val, bool):
        return (
            (
                "CLOSE/HOLD",
                "gripper is expected to hold the target object during lift/transport",
            )
            if val
            else (
                "OPEN",
                "gripper is intentionally open/empty during approach, descent, opening, or retreat",
            )
        )
    if isinstance(val, (int, float)):
        if float(val) < 0:
            return (
                "OPEN",
                "gripper is intentionally open/empty during approach, descent, opening, or retreat",
            )
        return (
            "CLOSE/HOLD",
            "gripper is expected to hold the target object during lift/transport",
        )
    if isinstance(val, str):
        lower = val.strip().lower()
        if lower == "open":
            return (
                "OPEN",
                "gripper is intentionally open/empty during approach, descent, opening, or retreat",
            )
        if lower in {"close", "hold"}:
            return (
                "CLOSE/HOLD",
                "gripper is expected to hold the target object during lift/transport",
            )
    return None


def _compact_act_payload(event: Any) -> dict[str, Any]:
    """Build compact JSON-serializable post-ACT / planning event payload."""
    receipt = event.receipt
    result_part = (
        receipt.get("result") if isinstance(receipt.get("result"), Mapping) else receipt
    )
    state_part = (
        receipt.get("state") if isinstance(receipt.get("state"), Mapping) else {}
    )
    compact_state: dict[str, Any] = {}
    for key in (
        "observation_id",
        "robot",
        "contacts",
        "task_progress",
        "terminated",
        "truncated",
        "native_task_success",
    ):
        if key in state_part:
            compact_state[key] = _compact_value(state_part[key])
    payload: dict[str, Any] = {
        "task": event.task_description,
        "cell_index": event.cell_index,
        "act_index": event.act_index,
        "tool": event.tool_name,
        "arguments": _compact_value(event.arguments),
        "result": _compact_value(result_part),
        "state": compact_state,
        "cell_code_excerpt": event.cell_code[:1200],
    }
    gripper_intent = _classify_commanded_gripper(event.arguments)
    if gripper_intent is not None:
        payload["commanded_gripper"] = gripper_intent[0]
    if event.target_query:
        payload["target_query"] = event.target_query
        if event.mode == "post_act":
            payload["target_check"] = (
                "grounding reflects pre-motion frame; verify POST-ACT CURRENT "
                "(primary and wrist) still show target_query present/reachable "
                "(not displaced onto empty table)"
            )
    if _is_open_retreat(event.tool_name, event.arguments):
        payload["retreat_note"] = (
            "Intentional upward OPEN retreat after release; object staying behind "
            "is expected—do NOT flag empty gripper or target disappearance."
        )
    elif (
        event.mode == "post_act"
        and gripper_intent is not None
        and gripper_intent[0] == "CLOSE/HOLD"
        and event.tool_name in {"move_delta", "move_pose"}
    ):
        payload["transport_check"] = (
            "Compare BEFORE-CELL REFERENCE (primary) vs POST-ACT CURRENT (primary) "
            "for held-object retention AND any shift/displacement of the task "
            "destination/container."
        )
    finger_gap_m = _extract_finger_gap_m(state_part, result_part)
    if finger_gap_m is not None:
        payload["finger_gap_m"] = finger_gap_m
    return payload


def _receipt_reports_failure(receipt: Mapping[str, Any]) -> bool:
    """Return True when an ACT receipt explicitly reports execution/status failure."""
    result_part = (
        receipt.get("result") if isinstance(receipt.get("result"), Mapping) else receipt
    )
    if not isinstance(result_part, Mapping):
        return False
    status = str(result_part.get("status") or "").strip().lower()
    if status in _EXPLICIT_FAILURE_STATUSES:
        return True
    execution = result_part.get("execution")
    if isinstance(execution, Mapping) and execution.get("ok") is False:
        return True
    return False


def _parse_verdict_json(raw_text: str) -> tuple[bool, str, str, str] | None:
    """Parse ``(anomaly, severity, summary, recommended_action)`` from model output."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    fence = _CODE_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        payload = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("anomaly"), bool):
        return None
    anomaly = payload["anomaly"]
    severity = str(
        payload.get("severity") or ("warning" if anomaly else "none")
    ).lower()
    if severity not in {"none", "warning", "critical"}:
        severity = "warning" if anomaly else "none"
    summary = str(payload.get("summary") or payload.get("reason") or "").strip()
    recommended_action = str(payload.get("recommended_action") or "").strip()
    return anomaly, severity, summary, recommended_action


@lru_cache(maxsize=64)
def _encode_observer_image_cached(
    raw: bytes,
    max_side: int,
    image_format: str,
    jpeg_quality: int,
) -> tuple[str, str]:
    """Thread-safe bounded LRU cache for resized/base64-encoded observer images."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as img:
            rgb = img if img.mode == "RGB" else img.convert("RGB")
            w, h = rgb.size
            if max_side > 0 and max(w, h) > max_side:
                if w >= h:
                    new_w = max_side
                    new_h = max(1, round(h * (max_side / w)))
                else:
                    new_h = max_side
                    new_w = max(1, round(w * (max_side / h)))
                rgb = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            fmt = image_format.lower()
            if fmt == "jpeg":
                rgb.save(buf, format="JPEG", quality=jpeg_quality)
                return "jpeg", base64.b64encode(buf.getvalue()).decode("ascii")
            rgb.save(buf, format="PNG", compress_level=1)
            return "png", base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        # Preserve synthetic non-image payloads used in offline unit tests.
        return "png", base64.b64encode(raw).decode("ascii")


def _encode_observer_image(
    raw: bytes,
    *,
    max_side: int = 336,
    image_format: str = "jpeg",
    jpeg_quality: int = 80,
) -> tuple[str, str]:
    """Resize and encode camera bytes for lightweight Observer VLM transport."""
    return _encode_observer_image_cached(
        bytes(raw), int(max_side), str(image_format).lower(), int(jpeg_quality)
    )


def _is_wrist_image(img: TurnImage) -> bool:
    """Return True when ``img`` represents a wrist / eye-in-hand camera view."""
    cam = str(img.meta.get("camera") or "").lower()
    lbl = img.label.lower()
    return (
        "wrist" in cam or "eye_in_hand" in cam or "wrist" in lbl or "eye_in_hand" in lbl
    )


def select_observer_reference_images(
    images: Sequence[TurnImage],
    *,
    max_images: int = 2,
) -> list[TurnImage]:
    """Select up to ``max_images`` reference views, preserving primary + wrist."""
    if not images or max_images <= 0:
        return []
    primary_idx: int | None = None
    wrist_idx: int | None = None
    for idx, img in enumerate(images):
        if _is_wrist_image(img):
            if wrist_idx is None:
                wrist_idx = idx
        elif primary_idx is None:
            primary_idx = idx
        if primary_idx is not None and wrist_idx is not None:
            break
    selected_indices: list[int] = []
    if primary_idx is not None:
        selected_indices.append(primary_idx)
    if wrist_idx is not None and len(selected_indices) < max_images:
        selected_indices.append(wrist_idx)
    if len(selected_indices) < max_images:
        chosen = set(selected_indices)
        for idx in range(len(images)):
            if idx not in chosen:
                selected_indices.append(idx)
                chosen.add(idx)
                if len(selected_indices) >= max_images:
                    break
    return [images[idx] for idx in selected_indices]


def _select_primary_image(images: Sequence[TurnImage]) -> TurnImage | None:
    """Return the first non-wrist image (preferring primary scene camera), or None."""
    for img in select_observer_reference_images(images, max_images=2):
        if not _is_wrist_image(img):
            return img
    return None


def _extract_target_query_from_args(arguments: Mapping[str, Any] | None) -> str | None:
    """Extract a clean grounding/move_pose target query from tool arguments."""
    if not isinstance(arguments, Mapping):
        return None
    target = arguments.get("target")
    if isinstance(target, Mapping):
        q = target.get("query")
        if isinstance(q, str) and q.strip():
            return q.strip()
    q = arguments.get("query")
    if isinstance(q, str) and q.strip():
        return q.strip()
    return None


def _analyze_cell_localization(code: str) -> tuple[bool, str | None]:
    """Return ``(calls_localization, target_query)`` from cell Python source."""
    if not code:
        return False, None
    calls_loc = False
    found_query: str | None = None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        calls_loc = "move_pose(" in code or "ground(" in code
        return calls_loc, None

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = (
            node.func.attr
            if isinstance(node.func, ast.Attribute)
            else (node.func.id if isinstance(node.func, ast.Name) else "")
        )
        if name not in {"move_pose", "ground"}:
            continue
        calls_loc = True
        for kw in node.keywords:
            if (
                kw.arg == "query"
                and isinstance(kw.value, ast.Constant)
                and isinstance(kw.value.value, str)
            ):
                q = kw.value.value.strip()
                if q:
                    found_query = q
            elif kw.arg == "target" and isinstance(kw.value, ast.Dict):
                for k_node, v_node in zip(kw.value.keys, kw.value.values):
                    if (
                        isinstance(k_node, ast.Constant)
                        and k_node.value == "query"
                        and isinstance(v_node, ast.Constant)
                        and isinstance(v_node.value, str)
                    ):
                        q = v_node.value.strip()
                        if q:
                            found_query = q
    return calls_loc, found_query


def _is_descent_move_delta(
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    *,
    allow_hold: bool = False,
) -> bool:
    """Return True for non-retreat ``move_delta`` approach/descent motions."""
    if tool_name != "move_delta" or not isinstance(arguments, Mapping):
        return False
    intent = _classify_commanded_gripper(arguments)
    if intent is None:
        return False
    if intent[0] != "OPEN" and not (allow_hold and intent[0] == "CLOSE/HOLD"):
        return False
    dxyz = arguments.get("dxyz")
    if (
        isinstance(dxyz, Sequence)
        and not isinstance(dxyz, (str, bytes))
        and len(dxyz) == 3
    ):
        try:
            dz = float(dxyz[2])
        except (TypeError, ValueError):
            return False
        if math.isfinite(dz) and dz > 0.02:
            return False
    return True


def _is_open_descent_approach(
    tool_name: str, arguments: Mapping[str, Any] | None
) -> bool:
    """Return True for OPEN-gripper ``move_delta`` approach/descent (non-retreat)."""
    return _is_descent_move_delta(tool_name, arguments, allow_hold=False)


def _is_open_retreat(tool_name: str, arguments: Mapping[str, Any] | None) -> bool:
    """Return True for intentional upward OPEN-gripper ``move_delta`` retreat (dz > 0.02)."""
    if tool_name != "move_delta" or not isinstance(arguments, Mapping):
        return False
    intent = _classify_commanded_gripper(arguments)
    if intent is None or intent[0] != "OPEN":
        return False
    dxyz = arguments.get("dxyz")
    if (
        isinstance(dxyz, Sequence)
        and not isinstance(dxyz, (str, bytes))
        and len(dxyz) == 3
    ):
        try:
            dz = float(dxyz[2])
        except (TypeError, ValueError):
            return False
        return math.isfinite(dz) and dz > 0.02
    return False


def _with_approach_anchor(
    ref_images: Sequence[TurnImage],
    anchor_primary: TurnImage | None,
) -> list[TurnImage]:
    """Substitute anchored primary view into slot 0 while keeping max 2 reference views."""
    if anchor_primary is None:
        return list(ref_images)[:2]
    anchored = TurnImage(
        label=anchor_primary.label,
        png_bytes=anchor_primary.png_bytes,
        meta={**dict(anchor_primary.meta), "approach_anchor": True},
    )
    wrist = next((img for img in ref_images if _is_wrist_image(img)), None)
    if wrist is not None:
        return [anchored, wrist]
    return [anchored]


def _format_observer_image_label(prefix: str, img: TurnImage) -> str:
    """Build a concise, consistent camera label pairing BEFORE and CURRENT views."""
    if img.meta.get("approach_anchor") is True:
        cam = str(img.meta.get("camera") or "primary").strip() or "primary"
        return f"APPROACH ANCHOR ({cam} before target localization)"
    camera = str(img.meta.get("camera") or "").strip()
    if camera:
        cam_lower = camera.lower()
        if _is_wrist_image(img):
            if "eye_in_hand" in cam_lower and "wrist" not in cam_lower:
                cam_label = f"{camera} / wrist"
            elif "wrist" in cam_lower and "eye_in_hand" not in cam_lower:
                cam_label = f"eye_in_hand / {camera}"
            else:
                cam_label = camera
        else:
            cam_label = camera
        step_index = img.meta.get("step_index")
        if step_index is not None:
            return f"{prefix} ({cam_label}, step {step_index})"
        return f"{prefix} ({cam_label})"
    return f"{prefix} ({img.label or 'camera'})"


def _encode_rgb_array(
    rgb: Any,
    *,
    max_side: int = 336,
    image_format: str = "jpeg",
    jpeg_quality: int = 80,
) -> tuple[str, bytes]:
    """Resize and encode a raw HxWx3 RGB array inside the background observer worker."""
    import numpy as np
    from PIL import Image

    img = Image.fromarray(np.ascontiguousarray(rgb))
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if max_side > 0 and max(w, h) > max_side:
        if w >= h:
            new_w = max_side
            new_h = max(1, round(h * (max_side / w)))
        else:
            new_h = max_side
            new_w = max(1, round(w * (max_side / h)))
        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    fmt = image_format.lower()
    if fmt == "jpeg":
        img.save(buf, format="JPEG", quality=jpeg_quality)
        return "jpeg", buf.getvalue()
    img.save(buf, format="PNG", compress_level=1)
    return "png", buf.getvalue()


def _compute_image_thumbnails(
    images: Sequence[TurnImage], *, thumb_size: int = 96
) -> list[Any] | None:
    """Decode and resize ``images`` once into float32 thumbnails for repeated diff checks."""
    if not images:
        return []
    try:
        import numpy as np
        from PIL import Image
    except Exception:
        return None
    thumbs: list[Any] = []
    for img_obj in images:
        try:
            with Image.open(io.BytesIO(img_obj.png_bytes)) as img:
                thumbs.append(
                    np.asarray(
                        img.convert("RGB").resize(
                            (thumb_size, thumb_size), Image.Resampling.BILINEAR
                        ),
                        dtype=np.float32,
                    )
                )
        except Exception as exc:
            logger.warning("Observer thumbnail decode failed: %s", exc)
            thumbs.append(None)
    return thumbs


def _compute_images_diff(
    ref_images: Sequence[TurnImage],
    cur_images: Sequence[TurnImage],
    *,
    thumb_size: int = 96,
    ref_thumbs: Sequence[Any] | None = None,
) -> float:
    """Return max per-camera mean absolute pixel diff in [0, 255]."""
    if not ref_images or not cur_images:
        return 0.0
    max_diff = 0.0
    try:
        import numpy as np
        from PIL import Image
    except Exception:
        return (
            0.0
            if all(a.png_bytes == b.png_bytes for a, b in zip(ref_images, cur_images))
            else 255.0
        )

    for idx, (ref, cur) in enumerate(zip(ref_images, cur_images)):
        if ref.png_bytes == cur.png_bytes:
            continue
        try:
            cached_a = (
                ref_thumbs[idx]
                if ref_thumbs is not None and idx < len(ref_thumbs)
                else None
            )
            if cached_a is not None:
                arr_a = cached_a
            else:
                with Image.open(io.BytesIO(ref.png_bytes)) as img_a:
                    arr_a = np.asarray(
                        img_a.convert("RGB").resize(
                            (thumb_size, thumb_size), Image.Resampling.BILINEAR
                        ),
                        dtype=np.float32,
                    )
            with Image.open(io.BytesIO(cur.png_bytes)) as img_b:
                arr_b = np.asarray(
                    img_b.convert("RGB").resize(
                        (thumb_size, thumb_size), Image.Resampling.BILINEAR
                    ),
                    dtype=np.float32,
                )
            diff = float(np.mean(np.abs(arr_a - arr_b)))
        except Exception:
            diff = 255.0
        if diff > max_diff:
            max_diff = diff
    return max_diff


def select_ref_and_cur_images(
    reference_images: Sequence[TurnImage],
    current_images: Sequence[TurnImage],
) -> tuple[list[TurnImage], list[TurnImage]]:
    """Bound reference and current views to at most 2 each (<= 4 total)."""
    refs = (
        list(reference_images[:2])
        if len(reference_images) > 2
        else list(reference_images)
    )
    curs = (
        select_observer_reference_images(current_images, max_images=2)
        if len(current_images) > 2
        else list(current_images)
    )
    return refs, curs


def encode_observer_image_parts(
    prefix: str,
    images: Sequence[TurnImage],
    *,
    max_side: int,
    image_format: str,
    jpeg_quality: int,
    use_frame_refs: bool = False,
) -> list[dict[str, Any]]:
    """Format labeled image parts for multimodal chat payloads or ``ruainfer://frame/`` refs."""
    parts: list[dict[str, Any]] = []
    for img in images:
        parts.append(
            {"type": "text", "text": _format_observer_image_label(prefix, img)}
        )
        frame_ref = img.meta.get("frame_ref")
        if use_frame_refs and isinstance(frame_ref, str) and frame_ref.strip():
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": (
                            f"ruainfer://frame/{frame_ref.strip()}"
                            f"?max_side={int(max_side)}&format={image_format}"
                            f"&quality={int(jpeg_quality)}"
                        )
                    },
                }
            )
            continue
        if img.meta.get("encoded_format") == image_format:
            mime_sub = image_format
            b64 = base64.b64encode(img.png_bytes).decode("ascii")
        else:
            mime_sub, b64 = _encode_observer_image(
                img.png_bytes,
                max_side=max_side,
                image_format=image_format,
                jpeg_quality=jpeg_quality,
            )
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/{mime_sub};base64,{b64}"},
            }
        )
    return parts


def build_mid_act_user_message(
    event: Any,
    *,
    max_side: int,
    image_format: str,
    jpeg_quality: int,
    use_frame_refs: bool = False,
) -> list[dict[str, Any]]:
    """Build the multimodal user message for an IN-PROGRESS mid-ACT check (<=4 images)."""
    telemetry = event.receipt.get("telemetry")
    args_json = json.dumps(
        _compact_value(event.arguments), ensure_ascii=False, default=str
    )
    gripper_intent = _classify_commanded_gripper(event.arguments)
    has_anchor = any(
        img.meta.get("approach_anchor") is True for img in event.reference_images
    )
    header_lines = [f"IN-PROGRESS mid-ACT snapshot of {event.tool_name}({args_json})."]
    is_retreat = _is_open_retreat(event.tool_name, event.arguments)
    if gripper_intent is not None:
        intent_label, intent_desc = gripper_intent
        header_lines.append(f"commanded_gripper: {intent_label} ({intent_desc})")
        if intent_label == "OPEN":
            if is_retreat:
                header_lines.append(
                    "INTENTIONAL OPEN RETREAT (dz > 0): object staying behind is "
                    "expected—do NOT flag empty gripper or target disappearance."
                )
            else:
                header_lines.append(
                    "Compare BEFORE ACT (wrist/eye_in_hand) vs CURRENT MID-ACT "
                    "(wrist/eye_in_hand)"
                    + (
                        " and APPROACH ANCHOR vs CURRENT primary view against target_query: "
                        if has_anchor
                        else ": "
                    )
                    + "if the target vanished, shifted away, or wrist is descending onto "
                    "empty table/air instead of target_query, flag anomaly=true."
                )
        elif intent_label == "CLOSE/HOLD":
            if has_anchor:
                header_lines.append(
                    "Compare APPROACH ANCHOR / BEFORE ACT (primary) vs CURRENT MID-ACT "
                    "(primary) for held-object retention AND displacement of "
                    "target_query / destination container."
                )
            else:
                header_lines.append(
                    "Compare BEFORE ACT (primary) vs CURRENT MID-ACT (primary) for "
                    "BOTH held-object retention AND any displacement/shift of the "
                    "task destination/container across the table."
                )
    header = " ".join(header_lines)
    payload = {
        "task": event.task_description,
        "phase": "mid_act_in_progress",
        "cell_index": event.cell_index,
        "act_index": event.act_index,
        "tool": event.tool_name,
        "arguments": _compact_value(event.arguments),
        **({"target_query": event.target_query} if event.target_query else {}),
        **(
            {"commanded_gripper": gripper_intent[0]}
            if gripper_intent is not None
            else {}
        ),
        "cell_code_excerpt": event.cell_code[:300],
    }
    payload_text = json.dumps(payload, ensure_ascii=False, default=str)
    user_content: list[dict[str, Any]] = [
        {"type": "text", "text": f"{header}\n{payload_text}"}
    ]
    refs, curs = select_ref_and_cur_images(event.reference_images, event.images)
    user_content.extend(
        encode_observer_image_parts(
            "BEFORE ACT",
            refs,
            max_side=max_side,
            image_format=image_format,
            jpeg_quality=jpeg_quality,
            use_frame_refs=use_frame_refs,
        )
    )
    # Keep the ACT context and reference images reusable across snapshots.
    step = {
        "step_index": event.receipt.get("step_index"),
        "control_steps": event.receipt.get("control_steps"),
        "telemetry": _compact_value(telemetry) if telemetry is not None else {},
    }
    user_content.append(
        {
            "type": "text",
            "text": "\n" + json.dumps(step, ensure_ascii=False, default=str) + "\n",
        }
    )
    user_content.extend(
        encode_observer_image_parts(
            "CURRENT MID-ACT",
            curs,
            max_side=max_side,
            image_format=image_format,
            jpeg_quality=jpeg_quality,
            use_frame_refs=use_frame_refs,
        )
    )
    return user_content


def build_act_user_message(
    event: Any,
    *,
    max_side: int,
    image_format: str,
    jpeg_quality: int,
    use_frame_refs: bool = False,
) -> list[dict[str, Any]]:
    """Build the multimodal user message for post-ACT or planning observation (<=4 images)."""
    payload_text = json.dumps(
        _compact_act_payload(event),
        ensure_ascii=False,
        default=str,
    )
    user_content: list[dict[str, Any]] = [{"type": "text", "text": payload_text}]
    is_planning = (
        event.mode == "planning" or event.tool_name == "planning_camera_monitor"
    )
    ref_prefix = "PLANNING-START REFERENCE" if is_planning else "BEFORE-CELL REFERENCE"
    cur_prefix = "LIVE PLANNING CURRENT" if is_planning else "POST-ACT CURRENT"
    refs, curs = select_ref_and_cur_images(event.reference_images, event.images)
    user_content.extend(
        encode_observer_image_parts(
            ref_prefix,
            refs,
            max_side=max_side,
            image_format=image_format,
            jpeg_quality=jpeg_quality,
            use_frame_refs=use_frame_refs,
        )
    )
    user_content.extend(
        encode_observer_image_parts(
            cur_prefix,
            curs,
            max_side=max_side,
            image_format=image_format,
            jpeg_quality=jpeg_quality,
            use_frame_refs=use_frame_refs,
        )
    )
    return user_content
