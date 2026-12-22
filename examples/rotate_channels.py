# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""A dilution series that averages out channel calibration, at no cost in tips or liquid.

    python examples/rotate_channels.py

In the usual series channel 1 makes every step of row A, so its calibration error adds up ten
times over. Here each step is made by a different channel. The head moves one row further at each
step, and the rows that fall off the end are done in a second pass by the first channels.
"""

import asyncio
import math

import numpy as np
from dose_response import IC50_UM, STEPS, TOP_UM, dilute, fitted_ic50
from pylabrobot.liquid_handling import LiquidHandler
from pylabrobot.liquid_handling.standard import Mix
from pylabrobot.resources import cor_96_wellplate_360uL_Fb, set_volume_tracking
from pylabrobot.resources.hamilton import STARLetDeck, hamilton_96_tiprack_300uL

from platetwin import UncertainBackend

ROWS = "ABCDEFGH"


async def dilute_rotating(lh, tips, plate):
    """Channel c serves row (c + step) mod 8. Channels keep their order along the arm in each pass."""
    mix = Mix(volume=80, repetitions=4, flow_rate=150)
    for step in range(STEPS - 1):
        source, target = step + 1, step + 2
        shift = step % 8
        for channels in (range(8 - shift), range(8 - shift, 8)):
            channels = list(channels)
            if not channels:
                continue
            rows = [ROWS[(c + shift) % 8] for c in channels]
            await lh.pick_up_tips([tips[f"{r}{source}"][0] for r in rows], use_channels=channels)
            await lh.aspirate([plate[f"{r}{source}"][0] for r in rows], vols=[100] * len(rows), use_channels=channels)
            await lh.dispense([plate[f"{r}{target}"][0] for r in rows], vols=[100] * len(rows), use_channels=channels,
                              mix=[mix] * len(rows))  # fmt: skip
            await lh.return_tips()


async def simulate(rotate: bool, replicates: int = 4000):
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
    await (dilute_rotating(lh, tips, plate) if rotate else dilute(lh, tips, plate, True))
    return backend, plate


def summary(rotate: bool) -> dict[str, float]:
    backend, plate = asyncio.run(simulate(rotate))
    last = [backend.result(plate[f"{r}{STEPS}"][0], "drug") for r in ROWS]
    ic50 = fitted_ic50(backend, plate)
    return {"last_well": float(np.mean([r.rms_error for r in last])),
            "systematic": float(np.mean([r.contributions["systematic"] / r.ideal for r in last])),
            "ic50_cv": float(np.std(ic50) / IC50_UM), "minutes": backend.elapsed_s / 60}  # fmt: skip


if __name__ == "__main__":
    for name, rotate in (("one channel per row", False), ("channels rotate", True)):
        s = summary(rotate)
        print(f"{name:22} last well off by {100 * s['last_well']:.1f} %, IC50 CV {100 * s['ic50_cv']:.1f} %, {s['minutes']:.0f} min")
    print(f"expected gain in the calibration part for ten steps: {10 / math.sqrt(8 + 2 * (2**2 - 1)):.2f} times")
