# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Text and SVG summaries."""

from __future__ import annotations

import html
import math
from collections.abc import Iterable

from .backend import UncertainBackend, WellResult

RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def table(results: Iterable[WellResult]) -> str:
    rows = [f"{'well':28}{'intended':>11}{'mean':>11}{'bias %':>9}{'CV %':>8}  largest source"]
    for r in results:
        rows.append(f"{r.name:28}{r.ideal:11.4g}{r.mean:11.4g}{100 * r.bias:9.1f}{100 * r.cv:8.1f}  {r.dominant}")
    return "\n".join(rows)


def plate_svg(backend: UncertainBackend, plate, solute: str | None = None, title: str = "") -> str:
    """The plate drawn as a heat map of relative RMS error. Hover a well for its numbers."""
    size, pad, top = 34, 30, 74
    res = {}
    for w in plate.get_all_items():
        if w in backend.wells and backend.wells[w].volume.any():
            r = backend.result(w, solute)
            if r.ideal:
                res[w.name] = r
    # A well that dried out in any simulated plate has no concentration there, so its error is not a number.
    worst = max((r.rms_error for r in res.values() if math.isfinite(r.rms_error)), default=0) or 1
    step = next(s for e in range(-4, 3) for m in (1, 2, 5) if (s := m * 10.0**e) * len(RAMP) >= worst)
    cols, rows = plate.num_items_x, plate.num_items_y
    width, height = pad + cols * size + 10, top + rows * size + 52
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="system-ui,sans-serif">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
           f'<text x="{pad}" y="24" font-size="15" font-weight="600" fill="#191919">{html.escape(title or plate.name)}</text>',
           f'<text x="{pad}" y="43" font-size="11.5" fill="#666666">RMS error of {html.escape(solute or "volume")} relative to the intended value</text>']  # fmt: skip
    for i in range(cols):
        out.append(f'<text x="{pad + (i + 0.5) * size}" y="{top - 6}" font-size="10" text-anchor="middle" fill="#666666">{i + 1}</text>')  # fmt: skip
    for j in range(rows):
        out.append(f'<text x="{pad - 8}" y="{top + (j + 0.62) * size}" font-size="10" text-anchor="end" fill="#666666">{chr(65 + j)}</text>')  # fmt: skip
    for k, w in enumerate(plate.get_all_items()):
        cx, cy = pad + (k // rows + 0.5) * size, top + (k % rows + 0.5) * size
        r = res.get(w.name)
        if r is None:
            out.append(f'<circle cx="{cx}" cy="{cy}" r="14" fill="none" stroke="#dddddd"/>')
            continue
        if not math.isfinite(r.rms_error):
            tip = f"{w.name}: intended {r.ideal:.4g}, runs dry in some or all simulated plates"
            out.append(f'<circle cx="{cx}" cy="{cy}" r="14" fill="#ffffff" stroke="#b3261e" stroke-dasharray="3 2"><title>{html.escape(tip)}</title></circle>')  # fmt: skip
            out.append(f'<text x="{cx}" y="{cy + 3.5}" font-size="9.5" text-anchor="middle" pointer-events="none" fill="#b3261e">dry</text>')
            continue
        level = min(len(RAMP) - 1, int(r.rms_error / step))
        tip = f"{w.name}: intended {r.ideal:.4g}, mean {r.mean:.4g}, CV {f'{100 * r.cv:.1f} %' if r.mean else 'undefined'}, mostly {r.dominant}"
        out.append(f'<circle cx="{cx}" cy="{cy}" r="14" fill="{RAMP[level]}"><title>{html.escape(tip)}</title></circle>')
        out.append(f'<text x="{cx}" y="{cy + 3.5}" font-size="9.5" text-anchor="middle" pointer-events="none" fill="{"#ffffff" if level > 2 else "#191919"}">{100 * r.rms_error:.{0 if r.rms_error >= 0.095 else 1}f}</text>')  # fmt: skip
    y = top + rows * size + 18
    for i, c in enumerate(RAMP):
        out.append(f'<rect x="{pad + i * 36}" y="{y}" width="34" height="9" rx="2" fill="{c}"/>')
        out.append(f'<text x="{pad + i * 36}" y="{y + 22}" font-size="9.5" fill="#666666">{100 * step * i:.3g}</text>')
    out.append(f'<text x="{pad + len(RAMP) * 36}" y="{y + 22}" font-size="9.5" fill="#666666">{100 * step * len(RAMP):.3g} %</text>')
    return "\n".join([*out, "</svg>"])
