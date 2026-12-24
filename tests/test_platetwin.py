# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import asyncio
import gc
import math
import random
from dataclasses import replace

import numpy as np
import pytest
from pylabrobot.liquid_handling import LiquidHandler
from pylabrobot.liquid_handling.standard import Mix
from pylabrobot.resources import Coordinate, Trough, cor_96_wellplate_360uL_Fb, set_tip_tracking, set_volume_tracking
from pylabrobot.resources.hamilton import STARLetDeck, hamilton_96_tiprack_300uL

from platetwin import HAMILTON, ErrorModel, Spec, UncertainBackend, iso_8655, plate_svg, table

DRY = ErrorModel(film_ul=0, humidity=1.0)  # no carryover, no evaporation


def bench(model=DRY, n=4000, seed=1):
    set_volume_tracking(True)
    set_tip_tracking(True)
    be = UncertainBackend(model, replicates=n, seed=seed)
    deck = STARLetDeck()
    lh = LiquidHandler(backend=be, deck=deck)
    tips, plate = hamilton_96_tiprack_300uL("tips"), cor_96_wellplate_360uL_Fb("plate")
    deck.assign_child_resource(tips, rails=1)
    deck.assign_child_resource(plate, rails=10)
    return lh, be, tips, plate


def run(coro):
    return asyncio.run(coro)


async def move(lh, tip, src, dst, v, mix=None, drop=True, ch=0):
    if tip is not None:
        await lh.pick_up_tips(tip, use_channels=[ch])
    await lh.aspirate(src, vols=[v], use_channels=[ch])
    await lh.dispense(dst, vols=[v], use_channels=[ch], mix=[mix] if mix else None)
    if drop:
        await lh.return_tips()


def test_single_transfer_has_the_published_error():
    async def p():
        lh, be, tips, plate = bench(n=40000)
        await lh.setup()
        be.fill(plate["A1"][0], 300, dye=1.0)
        await move(lh, tips["A1"], plate["A1"], plate["B1"], 50)
        return be, plate["B1"][0]

    be, w = run(p())
    s = HAMILTON[300]
    assert np.std(be.samples(w, block="systematic")) == pytest.approx(50 * s.bias(50), rel=0.02)
    assert np.std(be.samples(w, block="random")) == pytest.approx(50 * s.noise(50), rel=0.02)
    assert np.std(be.samples(w)) == pytest.approx(50 * math.hypot(s.bias(50), s.noise(50)), rel=0.02)
    assert be.samples(w, block="ideal") == pytest.approx(50)


@pytest.mark.parametrize("transfer,diluent", [(100, 100), (50, 150)])
def test_serial_dilution_matches_error_propagation(transfer, diluent):
    """c_k = c_(k-1) A/(A+B), so d ln c_k = d ln c_(k-1) + B/(A+B) (eA - eB) to first order."""
    steps = 8
    mix = Mix(volume=100, repetitions=5, flow_rate=100)

    async def p():
        lh, be, tips, plate = bench(n=20000)
        await lh.setup()
        be.fill(plate["A12"][0], 340)
        be.fill(plate["B12"][0], 340)
        be.fill(plate["A1"][0], 300, drug=1000.0)
        cols = [plate[f"A{i}"] for i in range(2, 2 + steps)]
        for i, c in enumerate(cols):
            src = plate["A12"][0] if i % 2 else plate["B12"][0]
            be.wells[src].volume[:] = 1e4  # endless diluent
            src.tracker.set_volume(340)
            await move(lh, tips[i], [src], c, diluent)
        prev = plate["A1"]
        for i, c in enumerate(cols):
            await move(lh, tips[20 + i], prev, c, transfer, mix)
            prev = c
        return be, [c[0] for c in cols]

    be, wells = run(p())
    s, f = HAMILTON[300], diluent / (transfer + diluent)
    for k, w in enumerate(wells, 1):
        assert be.result(w, "drug").ideal == pytest.approx(1000 * (1 - f) ** k)
        want = f * math.sqrt(k * (s.noise(transfer) ** 2 + s.noise(diluent) ** 2))
        assert np.std(np.log(be.samples(w, "drug", "random"))) == pytest.approx(want, rel=0.03)
        # One channel does everything, so its calibration error is shared by A and B and adds
        # linearly over the steps; for equal volumes it cancels exactly.
        want = f * k * abs(s.bias(transfer) - s.bias(diluent))
        assert np.std(np.log(be.samples(w, "drug", "systematic"))) == pytest.approx(want, rel=0.05, abs=1e-9)


def test_wash_dilution_compounds():
    """Hanson & Chodera's fixed-tip effect: each transfer keeps (1 - d) of the solute."""

    async def p():
        lh, be, tips, plate = bench(replace(DRY, wash_dilution=0.063), n=10)
        await lh.setup()
        be.fill(plate["A1"][0], 100, drug=1.0)
        for i in range(2, 10):
            be.fill(plate[f"A{i}"][0], 50)
        for i in range(1, 9):
            await move(lh, tips[i], plate[f"A{i}"], plate[f"A{i + 1}"], 50, Mix(50, 3, 100))
        return be, plate["A9"][0]

    be, w = run(p())
    r = be.samples(w, "drug", "wash_dilution") / be.samples(w, "drug", "ideal")
    assert r == pytest.approx(0.937**8)


def test_carryover_is_one_film():
    async def p():
        lh, be, tips, plate = bench(replace(DRY, film_ul=0.5), n=50)
        await lh.setup()
        be.fill(plate["A1"][0], 200, hot=1000.0)
        be.fill(plate["B1"][0], 100)
        await move(lh, tips["A1"], plate["A1"], plate["C1"], 50, drop=False)
        await move(lh, None, plate["B1"], plate["D1"], 50)
        return be, plate

    be, plate = run(p())
    b1, d1 = plate["B1"][0], plate["D1"][0]
    c = 1000 * 0.5 / 100.5
    assert be.samples(b1, "hot", "carryover") == pytest.approx(c)
    # The tip was rinsed into B1, then took 50 µL of the mixture and left half a microlitre behind.
    assert be.samples(d1, "hot", "carryover") == pytest.approx(c)
    assert be.samples(d1, block="carryover") == pytest.approx(49.5)
    found = be.contaminated(plate.get_all_items(), "hot")
    assert set(found) == {b1.name, d1.name}


def test_fresh_tips_do_not_contaminate():
    async def p():
        lh, be, tips, plate = bench(replace(DRY, film_ul=0.5), n=50)
        await lh.setup()
        be.fill(plate["A1"][0], 200, hot=1000.0)
        be.fill(plate["B1"][0], 100)
        await move(lh, tips["A1"], plate["A1"], plate["C1"], 50)
        await move(lh, tips["B1"], plate["B1"], plate["D1"], 50)
        return be.contaminated(plate.get_all_items(), "hot")

    assert run(p()) == {}


def test_tip_returned_to_rack_keeps_its_film():
    async def p():
        lh, be, tips, plate = bench(replace(DRY, film_ul=0.5), n=50)
        await lh.setup()
        be.fill(plate["A1"][0], 200, hot=1000.0)
        be.fill(plate["B1"][0], 100)
        await move(lh, tips["A1"], plate["A1"], plate["C1"], 50)
        await move(lh, tips["A1"], plate["B1"], plate["D1"], 50)
        return be.contaminated(plate.get_all_items(), "hot")

    assert len(run(p())) == 2


def test_evaporation_follows_the_stefan_tube():
    """dV/dt = -k A / (H - V/A + b) integrates to a quadratic in the gap."""
    m = ErrorModel(film_ul=0, temperature_c=25, humidity=0.5)

    async def p():
        lh, be, tips, plate = bench(m, n=5)
        await lh.setup()
        w = plate["A1"][0]
        be.fill(w, 200, drug=1.0)
        await be.wait(6 * 3600)
        return be, w

    be, w = run(p())
    area = math.pi * w.get_size_x() ** 2 / 4
    g0 = w.get_size_z() - 200 / area + m.still_air_mm
    k = float(m.evaporation_ul_per_s(area, np.array(0.0))) * m.still_air_mm / area  # mm2/s
    g = math.sqrt(g0**2 + 2 * k * 6 * 3600)
    want = 200 - area * (g - g0)
    assert be.samples(w, block="evaporation") == pytest.approx(want, rel=2e-4)
    assert be.samples(w, "drug", "evaporation") == pytest.approx(200 / want, rel=2e-4)
    assert 0.5 < (200 - want) / 6 < 10  # microlitres per hour per well


def test_vapour_constants():
    # Saturation vapour density at 25 °C is 23.0 g/m3 in standard tables.
    m = ErrorModel(temperature_c=25, humidity=0.0, still_air_mm=1.0)
    flux = float(m.evaporation_ul_per_s(1e6, np.array(0.0))) * 998e-9  # kg/s per m2 across 1 mm
    diff = 2.12e-5 * (298.15 / 273.15) ** 1.81
    assert flux * 1e-3 / diff == pytest.approx(0.0230, rel=0.01)


def test_ideal_block_agrees_with_pylabrobot_and_mass_is_conserved():
    """Random protocols: the error-free plate must match PyLabRobot's own volume trackers."""

    async def p(seed):
        rnd = random.Random(seed)
        lh, be, tips, plate = bench(ErrorModel(humidity=1.0), n=30, seed=seed)
        await lh.setup()
        wells = [plate[f"{r}{c}"][0] for r in "ABCDEFGH" for c in (1, 2, 3)]
        for i, w in enumerate(wells):
            be.fill(w, 150, dye=float(i))
        total = sum(w.amount["dye"] for w in be.wells.values())
        for i in range(12):
            k = rnd.randint(1, 8)
            ch = sorted(rnd.sample(range(8), k))
            a, b = rnd.sample(wells, k), rnd.sample(wells, k)
            v = [rnd.choice([10, 20]) for _ in ch]
            await lh.pick_up_tips(tips[[8 * (i % 12) + c for c in ch]], use_channels=ch)
            for x, y, vol, c in zip(a, b, v, ch):
                if x.tracker.get_used_volume() >= vol and y.tracker.get_free_volume() >= vol:
                    await lh.aspirate([x], [vol], use_channels=[c])
                    await lh.dispense([y], [vol], use_channels=[c])
            await lh.return_tips()
        for w in wells:
            assert be.samples(w, block="ideal") == pytest.approx(w.tracker.get_used_volume())
        held = sum(w.amount["dye"] for w in be.wells.values())
        films = sum(t.liquid.amount.get("dye", 0) for _, t in be._by_tip.values())
        assert held + films == pytest.approx(total, rel=1e-12)
        assert (np.concatenate([w.volume for w in be.wells.values()]) >= 0).all()

    for seed in range(5):
        run(p(seed))


def test_head96_channels_are_independent():
    async def p():
        lh, be, tips, plate = bench(n=3000)
        await lh.setup()
        for w in plate.get_all_items():
            be.fill(w, 200, dye=1.0)
        await lh.pick_up_tips96(tips)
        await lh.aspirate96(plate, volume=50)
        return be, plate

    be, plate = run(p())
    a, b = (be.samples(plate[w][0], block="systematic") for w in ("A1", "H12"))
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.06
    assert np.std(200 - a) == pytest.approx(50 * 0.02, rel=0.05)


def test_warnings():
    async def p():
        lh, be, tips, plate = bench()
        await lh.setup()
        be.fill(plate["A1"][0], 300, dye=1.0)
        be.fill(plate["B1"][0], 100)
        await move(lh, tips["A1"], plate["A1"], plate["B1"], 4)
        await move(lh, tips["B1"], plate["B1"], plate["C1"], 50)
        await move(lh, tips["C1"], plate["C1"], plate["D1"], 50)
        return {(w.code, w.where) for w in be.warnings}

    assert {c for c, _ in run(p())} == {"below_range", "unmixed", "runs_dry"}


def test_breakdown_adds_up():
    """Independent small errors combine in quadrature."""

    async def p():
        lh, be, tips, plate = bench(ErrorModel(film_ul=0), n=20000)
        await lh.setup()
        be.fill(plate["A1"][0], 300, dye=1.0)
        await move(lh, tips["A1"], plate["A1"], plate["B1"], 100)
        return be.result(plate["B1"][0])

    r = run(p())
    quad = math.sqrt(sum(v * v for v in r.contributions.values()))
    assert r.rms_error * r.ideal == pytest.approx(quad, rel=0.02)
    assert r.dominant == "systematic"


def test_specs():
    s = HAMILTON[300]
    assert s.bias(50) == pytest.approx(0.02) and s.noise(10) == pytest.approx(0.02)
    assert s.bias(5) * 5 == pytest.approx(s.bias(10) * 10)  # absolute error floor
    assert (np.diff(s.bias(np.geomspace(1, 300, 50))) <= 1e-12).all()
    iso = iso_8655(200)
    assert iso.bias(200) * 200 == pytest.approx(1.6) and iso.bias(20) * 20 == pytest.approx(1.6)
    assert iso_8655(25).name.endswith("50 µL")  # next larger size, as the standard says
    with pytest.raises(ValueError):
        iso_8655(20000)
    m = ErrorModel()
    assert m.spec_for(360) is HAMILTON[300] and m.scaled(2).specs[300].cv[0] == 0.04
    assert isinstance(m.specs[50], Spec)


def test_reports_render():
    async def p():
        lh, be, tips, plate = bench()
        await lh.setup()
        be.fill(plate["A1"][0], 300, dye=1.0)
        await move(lh, tips["A1"], plate["A1"], plate["B1"], 50)
        return plate_svg(be, plate), table(be.results([plate["B1"][0]]))

    svg, text = run(p())
    import xml.dom.minidom

    xml.dom.minidom.parseString(svg)
    assert svg.count("<title>") == 2 and "systematic" in text


def test_a_refilled_rack_holds_clean_tips():
    """New tips can be given the memory address of old ones. They must not inherit their liquid."""

    async def p():
        lh, be, tips, plate = bench(ErrorModel(humidity=1.0), n=20)
        await lh.setup()
        be.fill(plate["A1"][0], 300, dye=1.0)
        for _ in range(30):
            await move(lh, tips["A1"], plate["A1"], plate["B1"], 5)  # leaves a film of dye in the tip
            tips.empty()
            gc.collect()
            tips.fill()
        for i, spot in enumerate(tips["A1:H12"]):
            be.fill(plate[i][0] if i > 1 else plate["H12"][0], 100)
            await move(lh, [spot], plate["H12"], plate["G12"], 1)
        return be, plate["G12"][0]

    be, w = run(p())
    assert not np.nan_to_num(be.samples(w, "dye")).any()


def test_a_container_keeps_its_liquid_when_it_moves():
    """PyLabRobot's hash of a resource includes its place on the deck."""

    async def p():
        lh, be, tips, plate = bench(n=10)
        await lh.setup()
        trough = Trough("buffer", 20, 70, 50, max_volume=50000)
        be.fill(trough, 1000, dye=2.0)
        be.fill(plate["A1"][0], 100)
        lh.deck.assign_child_resource(trough, location=Coordinate(700, 100, 100))
        await move(lh, tips["A1"], [trough], plate["A1"], 50)
        await move(lh, tips["B1"], plate["A1"], [trough], 20)
        lh.deck.unassign_child_resource(trough)
        lh.deck.assign_child_resource(trough, location=Coordinate(650, 100, 100))
        await move(lh, tips["C1"], [trough], plate["C1"], 50)  # still known to be unmixed
        return be, trough

    be, trough = run(p())
    assert be.samples(trough, block="ideal") == pytest.approx(1000 - 50 + 20 - 50)
    assert len(be.wells) == 3 and trough in be.wells
    assert ("unmixed", "buffer") in {(w.code, w.where) for w in be.warnings}
    assert not any(w.code == "runs_dry" for w in be.warnings)


def test_plate_picture_survives_wells_that_dry_out():
    async def p():
        lh, be, tips, plate = bench(ErrorModel(humidity=0.2), n=20)
        await lh.setup()
        be.fill(plate["A1"][0], 10, nanobody=1.0)
        be.fill(plate["B1"][0], 200, nanobody=1.0)
        await be.wait(9 * 3600)
        return be, plate

    be, plate = run(p())
    import xml.dom.minidom

    for solute in ("nanobody", None):
        svg = plate_svg(be, plate, solute)
        xml.dom.minidom.parseString(svg)
        assert svg.count("<title>") == 2 and "nan %" not in svg
    svg = plate_svg(be, plate, "nanobody")
    assert svg.count(">dry<") == 1 and "RMS error of nanobody" in svg
