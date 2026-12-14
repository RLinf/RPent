#!/usr/bin/env python3
"""Generate Light and Dark 2x3 vertical bar chart SVGs for RPent's README."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parents[1] / "_static" / "leaderboard"
DEFAULT_RESULTS = ASSETS_DIR / "results.json"
DEFAULT_STAR_ICON = ASSETS_DIR / "rpent-star-icon.png"

THEMES = {
    "light": {
        "bg": "#FFFFFF",
        "bg_opacity": "1.0",
        "border": "#E5E7EB",
        "border_opacity": "0.9",
        "title": "#111827",
        "subtitle": "#57606A",
        "legend": "#1F2937",
        "val": "#111827",
        "val_base": "#4B5563",
        "bar_label": "#374151",
        "bar_sub": "#57606A",
        "axis": "#D0D7DE",
        "pill_bg": "#FFFFFF",
        "pill_bg_opacity": "1.0",
        "pill_stroke": "#9CA3AF",
        "pill_text": "#374151",
        "base0": "#BCC4D0",
        "base1": "#C7CFD9",
        "base2": "#D2D9E2",
        "base3": "#DCE2EA",
        "badge_bg": "#FFFFFF",
        "badge_opacity": "0.94",
        "frontier_top": "#4F86F7",
        "frontier_bot": "#7B3FE4",
        "open_top": "#22C58B",
        "open_bot": "#15A36E",
    },
    "dark": {
        "bg": "#FFFFFF",
        "bg_opacity": "0.035",
        "border": "#FFFFFF",
        "border_opacity": "0.12",
        "title": "#F0F6FC",
        "subtitle": "#9CA3AF",
        "legend": "#E6EDF3",
        "val": "#F8FAFC",
        "val_base": "#A1AAB8",
        "bar_label": "#D1D9E0",
        "bar_sub": "#9CA3AF",
        "axis": "#38414E",
        "pill_bg": "#1E293B",
        "pill_bg_opacity": "0.75",
        "pill_stroke": "#475569",
        "pill_text": "#E2E8F0",
        "base0": "#4F5B6E",
        "base1": "#434E5F",
        "base2": "#384252",
        "base3": "#303947",
        "badge_bg": "#F8FAFC",
        "badge_opacity": "0.86",
        "frontier_top": "#6096FF",
        "frontier_bot": "#8B5CF6",
        "open_top": "#34D399",
        "open_bot": "#10B981",
    },
}


def load_rates(results_path: Path) -> dict[tuple[str, str], float]:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    rates: dict[tuple[str, str], float] = {}
    for row in data["results"]:
        if "rate" in row and row["rate"] is not None:
            rates[(row["view_id"], row["configuration_id"])] = float(row["rate"])
    return rates


def rounded_top_rect(x: float, y: float, w: float, h: float, r: float = 5.0) -> str:
    """SVG path for a rectangle with rounded top corners and a flat bottom."""
    r = min(r, w / 2, max(h, 0.0))
    if h <= 0.1:
        return f"M {x:.2f} {y:.2f} h {w:.2f}"
    return (
        f"M {x:.2f} {y + h:.2f} "
        f"V {y + r:.2f} "
        f"A {r:.2f} {r:.2f} 0 0 1 {x + r:.2f} {y:.2f} "
        f"H {x + w - r:.2f} "
        f"A {r:.2f} {r:.2f} 0 0 1 {x + w:.2f} {y + r:.2f} "
        f"V {y + h:.2f} Z"
    )


def build_panels(rates: dict[tuple[str, str], float]) -> list[dict]:
    def get(view: str, cfg: str) -> float:
        return rates[(view, cfg)]

    return [
        {
            "title": "LIBERO-PRO",
            "max_val": 108.0,
            "bars": [
                {"label": "GPT-6 Astra", "val": get("libero-pro", "gpt-6-astra-low"), "role": "frontier"},
                {"label": "DS-V4.1", "val": get("libero-pro", "deepseek-v4-1-flash-xhigh"), "role": "open"},
                {"label": "ASPIRE", "val": get("libero-pro", "aspire"), "role": "base0"},
                {"label": "π_RLinf", "val": get("libero-pro", "pi-rlinf"), "role": "base1"},
                {"label": "π₀.₅", "val": get("libero-pro", "pi0-5"), "role": "base2"},
            ],
        },
        {
            "title": "LIBERO",
            "max_val": 112.0,
            "bars": [
                {"label": "Opus-4.7", "val": get("standard-libero", "opus-4-7-max"), "role": "frontier"},
                {"label": "AtomVLA", "val": get("standard-libero", "atomvla"), "role": "base0"},
                {"label": "π_RLinf", "val": get("standard-libero", "pi-rlinf"), "role": "base1"},
                {"label": "π₀", "val": get("standard-libero", "pi0"), "role": "base2"},
                {"label": "OpenVLA", "val": get("standard-libero", "openvla"), "role": "base3"},
            ],
        },
        {
            "title": "RoboCasa365 (Target50)",
            "max_val": 70.0,
            "bars": [
                {"label": "GPT-6 Astra", "val": get("robocasa", "gpt-6-astra-high"), "role": "frontier"},
                {"label": "DS-V4.1", "val": get("robocasa", "deepseek-v4-1-flash-api-xhigh"), "role": "open"},
                {"label": "Xiaomi-R1", "val": get("robocasa", "xiaomi-robotics-1"), "role": "base0"},
                {"label": "RLDX-1", "val": get("robocasa", "rldx-1"), "role": "base1"},
                {"label": "π₀.₅", "val": get("robocasa", "pi0-5"), "role": "base2"},
            ],
        },
        {
            "title": "RoboTwin 2.0 (C2R)",
            "max_val": 78.0,
            "bars": [
                {"label": "MiMo-V2.6", "val": get("robotwin", "mimo-v2-6-pro-api-high"), "role": "open"},
                {"label": "DS-V4.1", "val": get("robotwin", "deepseek-v4-1-flash-api-xhigh"), "role": "open"},
                {"label": "GPT-5.5", "val": get("robotwin", "gpt-5-5-xhigh"), "role": "frontier"},
                {"label": "LingBot", "val": get("robotwin", "lingbot-vla"), "role": "base0"},
                {"label": "π₀.₅", "val": get("robotwin", "pi0-5"), "role": "base1"},
            ],
        },
        {
            "title": "Lento 1.0 · 8 Sim Benchmarks",
            "max_val": 66.0,
            "bars": [
                {"label": "Lento 1.0", "sub": "8-Bench Avg", "val": 52.44, "role": "open"},
                {"label": "GPT-6 Astra", "sub": "8-Bench Avg", "val": 54.40, "role": "base0"},
                {"label": "Base Qwen", "sub": "8-Bench Avg", "val": 7.04, "role": "base2"},
            ],
        },
        {
            "title": "Lento 1.0 · Real Franka",
            "max_val": 114.0,
            "bars": [
                {"label": "Lento 1.0", "sub": "0.89 s / act", "val": 82.5, "role": "open"},
                {"label": "GPT-6 Astra", "sub": "11.1 s / act", "val": 97.5, "role": "base0"},
                {"label": "Base Qwen", "sub": "2.53 s / act", "val": 30.0, "role": "base2"},
            ],
        },
    ]


def render_svg(panels: list[dict], star_b64: str, theme: dict[str, str]) -> str:
    width = 1440
    height = 860

    fill_map = {
        "frontier": "url(#grad-frontier)",
        "open": "url(#grad-open)",
        "base0": theme["base0"],
        "base1": theme["base1"],
        "base2": theme["base2"],
        "base3": theme["base3"],
    }

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="RPent Performance Evaluation">',
        "  <defs>",
        '    <linearGradient id="grad-frontier" x1="0" y1="0" x2="1" y2="1">',
        f'      <stop offset="0%" stop-color="{theme["frontier_top"]}"/>',
        f'      <stop offset="100%" stop-color="{theme["frontier_bot"]}"/>',
        "    </linearGradient>",
        '    <linearGradient id="grad-open" x1="0" y1="0" x2="0" y2="1">',
        f'      <stop offset="0%" stop-color="{theme["open_top"]}"/>',
        f'      <stop offset="100%" stop-color="{theme["open_bot"]}"/>',
        "    </linearGradient>",
        f'    <image id="rpent-star-bar" width="28" height="28" href="data:image/png;base64,{star_b64}"/>',
        f'    <image id="rpent-star-header" width="76" height="76" href="data:image/png;base64,{star_b64}"/>',
        "  </defs>",
        "  <style>",
        '    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif; }',
        f'    .title {{ font-size: 34px; font-weight: 700; fill: {theme["title"]}; letter-spacing: -0.4px; }}',
        f'    .subtitle {{ font-size: 14.5px; font-weight: 400; fill: {theme["subtitle"]}; }}',
        f'    .legend {{ font-size: 15px; font-weight: 500; fill: {theme["legend"]}; }}',
        f'    .val {{ font-size: 16px; font-weight: 600; fill: {theme["val"]}; }}',
        f'    .val-base {{ font-size: 15.5px; font-weight: 500; fill: {theme["val_base"]}; }}',
        f'    .bar-label {{ font-size: 12px; font-weight: 500; fill: {theme["bar_label"]}; }}',
        f'    .bar-sub {{ font-size: 11.5px; font-weight: 400; fill: {theme["bar_sub"]}; }}',
        f'    .pill-text {{ font-size: 13.5px; font-weight: 500; fill: {theme["pill_text"]}; }}',
        "  </style>",
        f'  <rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="16" fill="{theme["bg"]}" fill-opacity="{theme["bg_opacity"]}" stroke="{theme["border"]}" stroke-opacity="{theme["border_opacity"]}" stroke-width="1.5"/>',
        '  <text x="56" y="64" class="title">RPent Performance Evaluation</text>',
        '  <text x="56" y="92" class="subtitle">6 benchmarks (%): LIBERO-PRO, LIBERO, RoboCasa365 (Target50), RoboTwin 2.0 (C2R), Lento 1.0 Sim (8-Bench Avg), Lento 1.0 Real Franka</text>',
        '  <g transform="translate(1310,26)">',
        '    <use href="#rpent-star-header"/>',
        "  </g>",
        '  <g transform="translate(56,114)">',
        '    <rect x="0" y="0" width="15" height="15" rx="3.5" fill="url(#grad-frontier)"/>',
        '    <text x="23" y="12.5" class="legend">RPent (Frontier Brain)</text>',
        f'    <rect x="208" y="0" width="15" height="15" rx="3.5" fill="{theme["open_top"]}"/>',
        '    <text x="231" y="12.5" class="legend">RPent (Open-Weight / Lento 1.0)</text>',
        f'    <rect x="492" y="0" width="15" height="15" rx="3.5" fill="{theme["base0"]}"/>',
        '    <text x="515" y="12.5" class="legend">Standalone VLA / Baseline</text>',
        "  </g>",
    ]

    col_x = [56, 516, 976]
    row_y = [175, 515]
    panel_w = 408
    chart_h = 200

    for idx, panel in enumerate(panels):
        col = idx % 3
        row = idx // 3
        px = col_x[col]
        py = row_y[row]
        base_y = py + chart_h

        bars = panel["bars"]
        n = len(bars)
        max_val = panel["max_val"]

        if n == 5:
            bar_w, gap = 64.0, 14.0
        elif n == 4:
            bar_w, gap = 74.0, 18.0
        else:
            bar_w, gap = 84.0, 26.0

        total_bars_w = n * bar_w + (n - 1) * gap
        start_x = px + (panel_w - total_bars_w) / 2.0

        parts.append(f'  <g data-panel="{html.escape(panel["title"])}">')
        line_x1 = start_x - 10
        line_x2 = start_x + total_bars_w + 10
        parts.append(
            f'    <line x1="{line_x1:.1f}" y1="{base_y:.1f}" x2="{line_x2:.1f}" y2="{base_y:.1f}" stroke="{theme["axis"]}" stroke-width="1.2"/>'
        )

        row_has_sub = any(
            "sub" in b
            for p in panels[row * 3 : (row + 1) * 3]
            for b in p["bars"]
        )

        for i, b in enumerate(bars):
            bx = start_x + i * (bar_w + gap)
            bh = max(4.0, (b["val"] / max_val) * chart_h)
            by = base_y - bh
            cx = bx + bar_w / 2.0
            fill = fill_map[b["role"]]
            val_cls = "val" if b["role"] in ("frontier", "open") else "val-base"

            parts.append(f'    <path d="{rounded_top_rect(bx, by, bar_w, bh, r=5.0)}" fill="{fill}"/>')
            if b["role"] in ("frontier", "open") and bh >= 52.0:
                badge_size = 34.0
                badge_x = cx - badge_size / 2.0
                badge_y = by + 12.0
                parts.append(
                    f'    <rect x="{badge_x:.1f}" y="{badge_y:.1f}" width="{badge_size:.1f}" height="{badge_size:.1f}" rx="8" fill="{theme["badge_bg"]}" fill-opacity="{theme["badge_opacity"]}"/>'
                )
                parts.append(
                    f'    <use href="#rpent-star-bar" x="{badge_x + 3.0:.1f}" y="{badge_y + 3.0:.1f}"/>'
                )
            parts.append(
                f'    <text x="{cx:.1f}" y="{by - 9:.1f}" text-anchor="middle" class="{val_cls}">{b["val"]:.1f}</text>'
            )
            if b["label"] == "π_RLinf":
                label_markup = 'π<tspan dy="2.5" font-size="9">RLinf</tspan>'
            else:
                label_markup = html.escape(b["label"])
            parts.append(
                f'    <text x="{cx:.1f}" y="{base_y + 18:.1f}" text-anchor="middle" class="bar-label">{label_markup}</text>'
            )
            if "sub" in b:
                parts.append(
                    f'    <text x="{cx:.1f}" y="{base_y + 34:.1f}" text-anchor="middle" class="bar-sub">{html.escape(b["sub"])}</text>'
                )

        pill_y = base_y + (48 if row_has_sub else 34)
        pill_h = 28
        pill_w = max(140, len(panel["title"]) * 8.4 + 36)
        pill_x = px + (panel_w - pill_w) / 2.0
        parts.append(
            f'    <rect x="{pill_x:.1f}" y="{pill_y:.1f}" width="{pill_w:.1f}" height="{pill_h}" rx="14" fill="{theme["pill_bg"]}" fill-opacity="{theme["pill_bg_opacity"]}" stroke="{theme["pill_stroke"]}" stroke-width="1.2"/>'
        )
        parts.append(
            f'    <text x="{px + panel_w / 2:.1f}" y="{pill_y + 18.5:.1f}" text-anchor="middle" class="pill-text">{html.escape(panel["title"])}</text>'
        )
        parts.append("  </g>")

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--star-icon", type=Path, default=DEFAULT_STAR_ICON)
    parser.add_argument("--out-dir", type=Path, default=ASSETS_DIR)
    args = parser.parse_args()

    rates = load_rates(args.results)
    panels = build_panels(rates)
    star_b64 = base64.b64encode(args.star_icon.read_bytes()).decode("ascii")
    for name, theme in THEMES.items():
        out_path = args.out_dir / f"readme-leaderboard-{name}.svg"
        svg = render_svg(panels, star_b64, theme)
        out_path.write_text(svg, encoding="utf-8")
        print(f"Wrote {out_path} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
