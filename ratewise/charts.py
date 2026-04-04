"""SVG charts for the app's light hospitality theme."""
from __future__ import annotations

import math
from html import escape

from markupsafe import Markup

FOREST = "#1f4e47"
GOLD = "#c8a25a"
CORAL = "#d9776b"
SAGE = "#8fb3a5"
MUTED = "#7b7368"
GRID = "#ebe4d8"
TYPE_COLORS = {"standard": SAGE, "deluxe": FOREST, "suite": GOLD}
FONT = 'font-family="Avenir Next, Segoe UI, system-ui, sans-serif"'


def nice(v: float) -> float:
    if v <= 0:
        return 1.0
    e = 10 ** math.floor(math.log10(v))
    return next(s * e for s in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if v <= s * e)


def grouped_columns(labels: list[str], series: dict[str, list[float]], money: bool = True,
                    width: int = 760, height: int = 240) -> Markup:
    left, top, bottom = 52, 26, 26
    w, h = width - left - 8, height - top - bottom
    y_max = nice(max(v for s in series.values() for v in s) * 1.08)
    gw = w / len(labels)
    bw = gw * 0.78 / len(series)
    out = [f'<svg viewBox="0 0 {width} {height}" class="chart" {FONT} role="img">']
    for k in range(5):
        v = y_max * k / 4
        y = top + h - h * v / y_max
        out.append(f'<line x1="{left}" x2="{left + w}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">'
                   f'{"$" if money else ""}{v:,.0f}</text>')
    for j, name in enumerate(series):
        out.append(f'<circle cx="{left + 6 + j * 100}" cy="9" r="5" fill="{TYPE_COLORS.get(name, CORAL)}"/>'
                   f'<text x="{left + 16 + j * 100}" y="13" font-size="12" fill="{MUTED}">{escape(name)}</text>')
    for i, label in enumerate(labels):
        for j, (name, values) in enumerate(series.items()):
            bh = h * values[i] / y_max
            x = left + i * gw + gw * 0.11 + j * bw
            out.append(f'<rect x="{x:.1f}" y="{top + h - bh:.1f}" width="{bw - 1:.1f}" height="{bh:.1f}" rx="2" '
                       f'fill="{TYPE_COLORS.get(name, CORAL)}"><title>{escape(label)} {escape(name)}: '
                       f'{values[i]:,.0f}</title></rect>')
        if i % max(1, len(labels) // 9) == 0:
            out.append(f'<text x="{left + (i + .5) * gw:.1f}" y="{height - 8}" text-anchor="middle" font-size="11" '
                       f'fill="{MUTED}">{escape(label)}</text>')
    out.append("</svg>")
    return Markup("".join(out))


def response_curve(prices: list[float], sold: list[float], contribution: list[float], rooms: int,
                   marks: dict[str, float], width: int = 760, height: int = 300) -> Markup:
    """Rooms sold (left axis) and expected contribution (right axis) against price."""
    left, right, top, bottom = 52, 64, 20, 34
    w, h = width - left - right, height - top - bottom
    x_min, x_max = min(prices), max(prices)
    c_max = nice(max(contribution) * 1.1)
    sx = lambda p: left + w * (p - x_min) / max(x_max - x_min, 1)
    sy_rooms = lambda v: top + h - h * v / rooms
    sy_c = lambda v: top + h - h * max(v, 0) / c_max
    out = [f'<svg viewBox="0 0 {width} {height}" class="chart" {FONT} role="img" aria-label="Price response">']
    for k in range(5):
        y = top + h * k / 4
        out.append(f'<line x1="{left}" x2="{left + w}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="{FOREST}">'
                   f'{rooms * (4 - k) / 4:.0f}</text>')
        out.append(f'<text x="{left + w + 6}" y="{y + 4:.1f}" font-size="11" fill="{GOLD}">'
                   f'${c_max * (4 - k) / 4:,.0f}</text>')
    for p in prices[:: max(1, len(prices) // 8)]:
        out.append(f'<text x="{sx(p):.1f}" y="{height - 14}" text-anchor="middle" font-size="11" fill="{MUTED}">${p:.0f}</text>')
    out.append(f'<text x="{left + w / 2}" y="{height - 1}" text-anchor="middle" font-size="11" fill="{MUTED}">nightly rate</text>')
    out.append(f'<polyline points="{" ".join(f"{sx(p):.1f},{sy_rooms(v):.1f}" for p, v in zip(prices, sold))}" '
               f'fill="none" stroke="{FOREST}" stroke-width="2.5"/>')
    out.append(f'<polyline points="{" ".join(f"{sx(p):.1f},{sy_c(v):.1f}" for p, v in zip(prices, contribution))}" '
               f'fill="none" stroke="{GOLD}" stroke-width="2.5"/>')
    colors = {"recommended": CORAL, "rate card": MUTED, "competitor": SAGE}
    for i, (label, p) in enumerate(marks.items()):
        if x_min <= p <= x_max:
            x = sx(p)
            out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{top + h}" stroke="{colors.get(label, CORAL)}" '
                       f'stroke-dasharray="4 3" stroke-width="1.6"/>')
            out.append(f'<text x="{x + 4:.1f}" y="{top + 12 + i * 14}" font-size="11" fill="{colors.get(label, CORAL)}">'
                       f'{escape(label)} ${p:.0f}</text>')
    out.append("</svg>")
    return Markup("".join(out))


def policy_bars(labels: list[str], values: list[float], width: int = 520, bar_h: int = 34) -> Markup:
    left = 120
    v_max = nice(max(values) * 1.05)
    height = bar_h * len(labels) + 4
    colors = [MUTED, CORAL, FOREST]
    out = [f'<svg viewBox="0 0 {width} {height}" class="chart narrow" {FONT} role="img">']
    for i, (label, v) in enumerate(zip(labels, values)):
        bw = (width - left - 90) * v / v_max
        y = i * bar_h
        out.append(f'<text x="{left - 10}" y="{y + 21}" text-anchor="end" font-size="13" fill="{FOREST}">{escape(label)}</text>')
        out.append(f'<rect x="{left}" y="{y + 7}" width="{bw:.1f}" height="{bar_h - 14}" rx="4" fill="{colors[i % 3]}"/>')
        out.append(f'<text x="{left + bw + 8:.1f}" y="{y + 21}" font-size="13" fill="{FOREST}">${v:,.0f}</text>')
    out.append("</svg>")
    return Markup("".join(out))
