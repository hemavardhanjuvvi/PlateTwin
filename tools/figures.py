# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Redraw docs/error_growth.png"""

import asyncio
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).parent.parent
sys.path[:0] = [str(root), str(root / "examples")]
from dose_response import STEPS, fitted_ic50, simulate  # noqa: E402

plt.style.use(root / "tools/style.mplstyle")
fresh, plate = asyncio.run(simulate(True))
aged, plate2 = asyncio.run(simulate(True, bench_hours=4))
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
steps = np.arange(1, STEPS)
rows = [fresh.result(plate[f"A{c}"][0], "drug") for c in range(2, STEPS + 1)]
for source, label in (("systematic", "channel calibration"), ("random", "random scatter"), ("carryover", "tip film")):
    y = [100 * r.contributions[source] / r.ideal for r in rows]
    a.plot(steps, y, marker="o", ms=5, label=label)
a.set(title="Calibration error grows step by step", xlabel="dilution step", ylabel="error in concentration (%)", ylim=(0, 9))
a.legend(loc="upper left")
bins = np.linspace(0.7, 1.3, 61)
for be, p, label in ((fresh, plate, "read at once"), (aged, plate2, "4 h uncovered")):
    b.hist(fitted_ic50(be, p).ravel(), bins, density=True, histtype="stepfilled", alpha=0.75, label=label)
b.axvline(1, color="#191919", lw=1, ls=(0, (4, 3)))
b.set(title="IC50 fitted from a noise-free assay", xlabel="fitted IC50 / true IC50", yticks=[])
b.grid(axis="y", visible=False)
b.legend(loc="upper right")
fig.savefig(root / "docs/error_growth.png")
