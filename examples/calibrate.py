# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Measure a robot, then predict what it does to an assay.

    python examples/calibrate.py

The robot here is made up, and worse than its data sheet: every channel delivers 3 % too little at 100 µL. The test
protocol is ordinary PyLabRobot. On a real deck, weigh the plate or read a dye in it and pass those volumes instead.
"""

import asyncio

import numpy as np
from dose_response import dilute, fitted_ic50
from pylabrobot.liquid_handling import LiquidHandler
from pylabrobot.resources import cor_96_wellplate_360uL_Fb, set_volume_tracking
from pylabrobot.resources.hamilton import STARLetDeck, hamilton_96_tiprack_300uL

from platetwin import ErrorModel, Spec, UncertainBackend, measure

VOLUMES, REPEATS = (20.0, 100.0, 200.0), 4
TRUE = Spec("the real robot", (20, 100, 200), (0.030, 0.015, 0.012), (0.015, 0.008, 0.007), shared=(-0.05, -0.03, -0.025))


async def deck(model, replicates, seed=1):
    set_volume_tracking(True)
    backend = UncertainBackend(model, replicates=replicates, seed=seed)
    lh = LiquidHandler(backend=backend, deck=STARLetDeck())
    tips, plate, water = hamilton_96_tiprack_300uL("tips"), cor_96_wellplate_360uL_Fb("plate"), cor_96_wellplate_360uL_Fb("water")
    for res, rails in ((tips, 1), (plate, 10), (water, 17)):
        lh.deck.assign_child_resource(res, rails=rails)
    await lh.setup()
    return backend, lh, tips, plate, water


async def dye_test(seed=1):
    """Each channel fills four wells at each of three volumes. Returns nominal volume, channel and what arrived."""
    backend, lh, tips, plate, water = await deck(ErrorModel(specs={300: TRUE}), 1, seed)
    for w in water.get_all_items():
        backend.fill(w, 300)
    for col in range(1, 13):
        v = VOLUMES[(col - 1) // REPEATS]
        await lh.pick_up_tips(tips[f"A{col}:H{col}"])
        await lh.aspirate(water[f"A{col}:H{col}"], vols=[v] * 8)
        await lh.dispense(plate[f"A{col}:H{col}"], vols=[v] * 8)
        await lh.return_tips()
    wells = [(VOLUMES[c // REPEATS], r, plate.get_item(8 * c + r)) for c in range(12) for r in range(8)]
    reading = np.random.default_rng(seed).normal(1, 0.003, len(wells))  # the plate reader has noise of its own
    return [v for v, _, _ in wells], [r for _, r, _ in wells], [backend.samples(w)[0] * n for (_, _, w), n in zip(wells, reading)]


async def assay(model):
    backend, lh, tips, plate, _ = await deck(model, 3000)
    for k, well in enumerate(plate.get_all_items()):
        if k < 88:
            backend.fill(well, 200 if k < 8 else 100, **({"drug": 100.0} if k < 8 else {}))
    await dilute(lh, tips, plate, True)
    return fitted_ic50(backend, plate)


def main():
    found = measure(*asyncio.run(dye_test()), name="our robot, dye test")
    print(found, "\n")
    out = {}
    for name, model in (("data sheet", ErrorModel()), ("dye test", ErrorModel(specs={300: found.spec})), ("the robot itself", ErrorModel(specs={300: TRUE}))):
        x = asyncio.run(assay(model))
        out[name] = float(x.mean()), float(x.std() / x.mean())
        print(f"IC50 predicted from {name:17} {out[name][0]:.3f} µM (true 1), CV {100 * out[name][1]:.1f} %")
    return found, out


if __name__ == "__main__":
    main()
