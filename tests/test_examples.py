# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""The numbers quoted in the README come from these examples, so they are tested too."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))
from dose_response import fitted_ic50  # noqa: E402
from rotate_channels import simulate, summary  # noqa: E402


@pytest.fixture(scope="module")
def results():
    return summary(False), summary(True)


def test_rotation_divides_calibration_error_as_statistics_say(results):
    """Ten equal errors from one channel add to 10. From eight channels, two of them used twice,
    they add in quadrature to sqrt(6 + 2 x 4)."""
    fixed, rotated = results
    assert fixed["systematic"] / rotated["systematic"] == pytest.approx(10 / math.sqrt(14), rel=0.03)


def test_numbers_quoted_in_the_readme(results):
    fixed, rotated = results
    assert 100 * fixed["last_well"] == pytest.approx(8.1, abs=0.2) and 100 * rotated["last_well"] == pytest.approx(3.3, abs=0.2)
    assert 100 * fixed["ic50_cv"] == pytest.approx(5.4, abs=0.2) and 100 * rotated["ic50_cv"] == pytest.approx(2.2, abs=0.2)


def test_rotation_makes_the_same_plate():
    """Without errors both protocols must give identical concentrations and a perfect IC50."""
    import asyncio

    for rotate in (False, True):
        backend, plate = asyncio.run(simulate(rotate, replicates=4))
        for col in range(1, 12):
            for row in "ABCDEFGH":
                got = backend.samples(plate[f"{row}{col}"][0], "drug", "ideal")
                assert got == pytest.approx(100 / 2 ** (col - 1))
        assert fitted_ic50(backend, plate, "ideal") == pytest.approx(1)
        assert not backend.warnings
