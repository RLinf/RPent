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

"""Check configured role-based inference endpoints (``rpent check-inference``)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any

from rpent.cli.inference import add_inference_cli_args

_DEFAULT_ROLE_CHOICES = (
    "planner",
    "observer",
    "grounder",
    "segmenter",
    "am_actor",
    "custom",
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rpent check-inference",
        description="Verify per-role HTTP/RPC inference endpoints.",
    )
    add_inference_cli_args(parser, include_observer_credentials=True)
    parser.add_argument(
        "--base-url",
        default=None,
        help="Alias for --planner-url.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Alias for --planner-model.",
    )
    parser.add_argument(
        "--molmo-endpoint",
        default=None,
        help="Alias for --grounder-url.",
    )
    parser.add_argument(
        "--sam3-endpoint",
        default=None,
        help="Alias for --segmenter-sam3-url.",
    )
    parser.add_argument(
        "--roles",
        nargs="+",
        choices=list(_DEFAULT_ROLE_CHOICES),
        default=None,
        help="Optional subset of roles to probe (default: all configured roles).",
    )
    parser.add_argument(
        "--describe",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also call <role>.describe() on healthy Role RPC endpoints.",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=5.0,
        help="Per-endpoint health timeout in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print structured JSON instead of a human-readable report.",
    )
    return parser


def run_check_inference(args: argparse.Namespace) -> tuple[bool, dict[str, Any]]:
    """Run manifest + endpoint health checks and return ``(ok, payload)``."""
    from components.infra.inference.config import InferenceConfig
    from components.infra.inference.contracts import (
        ModelRole,
        parse_model_role,
        split_model_role,
    )
    from components.infra.inference.discovery import (
        ManifestDiscoveryError,
        build_inference_context,
    )

    config = InferenceConfig.from_args(args)
    if not config.has_any_endpoint():
        return False, {
            "ok": False,
            "error": (
                "No inference endpoints configured. Pass at least one per-role "
                "endpoint flag (e.g. --planner-url, --observer-url, --grounder-url, "
                "--segmenter-url, --molmo-endpoint, or --sam3-endpoint)."
            ),
            "roles": {},
        }

    try:
        context = build_inference_context(config)
    except ManifestDiscoveryError as exc:
        return False, {
            "ok": False,
            "ruainfer_url": config.ruainfer_url,
            "error": str(exc),
            "roles": {},
        }

    try:
        target_roles: list[ModelRole] | None = (
            [parse_model_role(r) for r in args.roles] if args.roles else None
        )
        health = context.check_health(roles=target_roles, timeout_s=args.timeout_s)
        if getattr(args, "describe", True):
            for role_name, info in health.items():
                if not info.get("ok") or info.get("protocol") != "role_rpc":
                    continue
                role, variant = split_model_role(role_name)
                try:
                    client: Any = None
                    if variant is not None:
                        if role == ModelRole.GROUNDER:
                            client = context.named_grounder(variant)
                        elif role == ModelRole.SEGMENTER:
                            client = context.named_segmenter(variant)
                    elif role == ModelRole.GROUNDER:
                        client = context.grounder
                    elif role == ModelRole.SEGMENTER:
                        client = context.segmenter
                    elif role == ModelRole.AM_ACTOR:
                        client = context.am_actor
                    elif role == ModelRole.CUSTOM:
                        client = context.custom
                    if client is not None:
                        info["describe"] = client.describe(timeout_s=args.timeout_s)
                except Exception as exc:
                    info["describe_error"] = str(exc)

        all_ok = bool(health) and all(bool(item.get("ok")) for item in health.values())
        payload: dict[str, Any] = {
            "ok": all_ok,
            "ruainfer_url": config.ruainfer_url,
            "manifest": (
                {
                    "protocol_version": context.manifest.protocol_version,
                    "stack": context.manifest.stack,
                    "hardware": context.manifest.hardware,
                }
                if context.manifest is not None
                else None
            ),
            "roles": health,
        }
        return all_ok, payload
    finally:
        context.close()


def _format_report(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    if payload.get("manifest"):
        m = payload["manifest"]
        lines.append(
            f"manifest: stack={m.get('stack') or '-'} "
            f"hardware={m.get('hardware') or '-'} "
            f"protocol={m.get('protocol_version') or '-'}"
        )
    if payload.get("error"):
        lines.append(f"error: {payload['error']}")
    roles = payload.get("roles") or {}
    for role_name, info in roles.items():
        status = "OK" if info.get("ok") else "FAIL"
        url = info.get("url") or "-"
        proto = info.get("protocol") or "-"
        model_id = info.get("model_id") or "-"
        line = f"  [{status}] {role_name}: url={url} protocol={proto} model={model_id}"
        if not info.get("ok") and info.get("error"):
            line += f" error={info['error']}"
        lines.append(line)
    lines.append(f"overall: {'ok' if payload.get('ok') else 'failed'}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``rpent check-inference``."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.timeout_s <= 0:
        parser.error("--timeout-s must be positive")
    ok, payload = run_check_inference(args)
    if args.as_json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(_format_report(payload))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
