# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import sys
from pathlib import Path

import numpy as np
import pytest

from platetwin import ErrorModel, Spec, gravimetric_ul, measure

sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))


def readings(rng, k=8, n=4, v=100.0, shared=-0.03, between=0.02, within=0.008):
    ch = np.repeat(np.arange(k), n)
    x = 1 + shared + between * rng.standard_normal(k)[ch] + within * rng.standard_normal(k * n)
    return np.full(k * n, v), ch, v * x


def test_recovers_the_truth_from_a_large_test():
    s = measure(*readings(np.random.default_rng(1), k=4000, n=6)).spec
    assert (s.volumes, len(s.shared)) == ((100.0,), 1)
    assert s.shared[0] == pytest.approx(-0.03, abs=1e-3)
    assert s.trueness[0] == pytest.approx(0.02, rel=0.03) and s.cv[0] == pytest.approx(0.008, rel=0.02)


@pytest.mark.parametrize("between", (0.0, 0.004, 0.02))
def test_intervals_cover_the_truth(between):
    """Nominal 95 %. The interval for the spread between channels is conservative by construction."""
    rng, hit = np.random.default_rng(2), np.zeros(3)
    for _ in range(2000):
        x = measure(*readings(rng, between=between)).levels[0]
        hit += [a <= t <= b for (a, b), t in ((x.shared_ci, -0.03), (x.between_ci, between), (x.within_ci, 0.008))]
    shared, spread, scatter = hit / 2000
    assert 0.935 < shared < 0.965 and 0.94 < spread <= 1 and 0.935 < scatter < 0.965


def test_weighing_water():
    """ISO 8655-6 gives Z = 1.0029 µL/mg at 20 °C and 1.0040 at 25 °C, both at 1013 hPa."""
    assert gravimetric_ul(1, 20) == pytest.approx(1.0029, abs=1e-4)
    assert gravimetric_ul(1, 25) == pytest.approx(1.0040, abs=1e-4)


def test_unusable_tests_are_refused():
    v, c, x = readings(np.random.default_rng(3))
    for bad in ((v[:-1], c[:-1], x[:-1]), (v, c, x[:-1]), (v[c == 0], c[c == 0], x[c == 0]), (v, np.arange(32), x), (v, c, np.where(c == 1, np.nan, x))):
        with pytest.raises(ValueError):
            measure(*bad)
    for bad in (dict(cv=(0.01,)), dict(shared=(0.1,)), dict(volumes=(5, 1))):
        with pytest.raises(ValueError):
            Spec(**{"name": "x", "volumes": (1, 5), "trueness": (0.1, 0.1), "cv": (0.1, 0.1), **bad})


def test_shared_error_scales_and_interpolates():
    s = Spec("x", (10, 1000), (0.01, 0.01), (0.01, 0.01), shared=(-0.04, 0.0))
    assert s.offset(100) == pytest.approx(-0.02) and s.offset(5) == pytest.approx(-0.08)
    assert ErrorModel(specs={300: s}).scaled(2).specs[300].shared == (-0.08, 0.0)
    assert Spec("y", (1,), (0.1,), (0.1,)).offset(3) == 0


def test_one_plate_finds_what_the_data_sheet_misses():
    """The numbers in the README."""
    from calibrate import TRUE, main

    found, ic50 = main()
    for level, true in zip(found.levels, TRUE.shared):
        assert level.shared_ci[0] < true < level.shared_ci[1]
    assert ic50["data sheet"][0] == pytest.approx(1.0, abs=0.01)
    assert ic50["the robot itself"][0] == pytest.approx(1.11, abs=0.01)
    assert ic50["dye test"][0] == pytest.approx(ic50["the robot itself"][0], abs=0.03)
