# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""How far does pipetting alone move an IC50?

An ordinary dose-response plate: 200 µL of drug in column 1, 1:2 dilutions across to column 11,
eight rows on eight channels, column 12 without drug. Two ways to run the same dilution are
compared: one set of tips for the whole plate, or fresh tips at every step.

    python examples/dose_response.py
"""

import asyncio
from pathlib import Path

import numpy as np
from pylabrobot.liquid_handling import LiquidHandler
from pylabrobot.liquid_handling.standard import Mix
from pylabrobot.resources import cor_96_wellplate_360uL_Fb, set_volume_tracking
from pylabrobot.resources.hamilton import STARLetDeck, hamilton_96_tiprack_300uL

from platetwin import SOURCES, UncertainBackend, plate_svg, table

TOP_UM, IC50_UM, STEPS = 100.0, 1.0, 11


async def dilute(lh, tips, plate, fresh_tips: bool):
    """The protocol itself: plain PyLabRobot, nothing in it knows about PlateTwin."""
    channels, mix = list(range(8)), [Mix(volume=80, repetitions=4, flow_rate=150)] * 8
    if not fresh_tips:
        await lh.pick_up_tips(tips["A1:H1"])
    for col in range(1, STEPS):
        if fresh_tips:
            await lh.pick_up_tips(tips[f"A{col}:H{col}"])
        await lh.aspirate(plate[f"A{col}:H{col}"], vols=[100] * 8, use_channels=channels)
        await lh.dispense(plate[f"A{col + 1}:H{col + 1}"], vols=[100] * 8, use_channels=channels, mix=mix)
        if fresh_tips:
            await lh.return_tips()
    if not fresh_tips:
        await lh.return_tips()


async def simulate(fresh_tips: bool, bench_hours: float = 0.0, replicates: int = 4000):
    set_volume_tracking(True)
    backend = UncertainBackend(replicates=replicates, seed=1)
    lh = LiquidHandler(backend=backend, deck=STARLetDeck())
    tips, plate = hamilton_96_tiprack_300uL("tips"), cor_96_wellplate_360uL_Fb("plate")
    lh.deck.assign_child_resource(tips, rails=1)
    lh.deck.assign_child_resource(plate, rails=10)
    await lh.setup()
    for k, well in enumerate(plate.get_all_items()):
        if k < 8:
            backend.fill(well, 200, drug=TOP_UM)
        elif k < 8 * STEPS:
            backend.fill(well, 100)
    await dilute(lh, tips, plate, fresh_tips)
    await backend.wait(3600 * bench_hours)
    return backend, plate


def fitted_ic50(backend, plate, block="all"):
    """Fit each row the way an analyst would: against the concentrations the protocol promised."""
    wells = [plate[f"{r}{c}"][0] for r in "ABCDEFGH" for c in range(1, STEPS + 1)]
    true = np.stack([backend.samples(w, "drug", block) for w in wells]).reshape(8, STEPS, -1)
    nominal = TOP_UM * 0.5 ** np.arange(STEPS)
    response = 1 / (1 + true / IC50_UM)  # noise-free assay, so all scatter is pipetting
    log_ic50 = np.zeros((8, true.shape[-1]))
    for _ in range(30):  # Gauss-Newton on log(IC50)
        fit = 1 / (1 + nominal[None, :, None] / np.exp(log_ic50)[:, None])
        slope = fit * (1 - fit)
        log_ic50 += ((response - fit) * slope).sum(1) / (slope**2).sum(1)
    return np.exp(log_ic50)


if __name__ == "__main__":
    out = Path(__file__).parent.parent / "docs"
    for name, kw in {"fresh tips": {"fresh_tips": True}, "one set of tips": {"fresh_tips": False},
                     "fresh tips, 4 h uncovered": {"fresh_tips": True, "bench_hours": 4}}.items():  # fmt: skip
        backend, plate = asyncio.run(simulate(**kw))
        ic50 = fitted_ic50(backend, plate)
        row = [plate[f"A{c}"][0] for c in range(2, STEPS + 1)]
        print(f"\n== {name}: IC50 {np.mean(ic50):.3f} µM (true {IC50_UM}), CV {100 * np.std(ic50) / np.mean(ic50):.1f} %, "
              f"{backend.elapsed_s / 60:.0f} min on deck")  # fmt: skip
        print(table(backend.results(row, "drug")))
        r = backend.result(row[-1], "drug")
        print("last well by source:", {s: f"{100 * r.contributions[s] / r.ideal:.2f} %" for s in SOURCES})
        print("warnings:", *backend.warnings[:3], sep="\n  ")
        if name == "fresh tips":
            (out / "dose_response.svg").write_text(plate_svg(backend, plate, "drug", "1:2 dilution series, fresh tips"))
