# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""How wrong a pipetting step is, as a function of volume."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class Spec:
    """Trueness and precision against volume.

    ``trueness`` and ``cv`` are fractions of the volume. Between listed volumes they are
    interpolated on log(volume); outside the list the absolute error of the nearest entry is kept,
    so relative error grows as 1/V below the smallest listed volume.

    ``trueness`` is the spread of the calibration error between channels. ``shared`` is an error that every channel
    has, with its sign, such as -0.03 for a liquid class that delivers 3 % too little. Data sheets do not give it.
    """

    name: str
    volumes: tuple[float, ...]
    trueness: tuple[float, ...]
    cv: tuple[float, ...]
    shared: tuple[float, ...] = ()

    def __post_init__(self):
        n = len(self.volumes)
        if any(len(x) != n for x in (self.trueness, self.cv)) or len(self.shared) not in (0, n):
            raise ValueError("trueness, cv and shared need one entry per volume")
        if min(self.volumes) <= 0 or any(a >= b for a, b in zip(self.volumes, self.volumes[1:])):
            raise ValueError("volumes must be positive and increasing")

    def _at(self, table, v):
        v = np.maximum(np.asarray(v, float), 1e-9)
        lo, hi = self.volumes[0], self.volumes[-1]
        inside = np.interp(np.log(np.clip(v, lo, hi)), np.log(self.volumes), table)
        return np.where(v < lo, inside * lo / v, inside)

    def bias(self, v):
        return self._at(self.trueness, v)

    def offset(self, v):
        return self._at(self.shared, v) if self.shared else 0.0

    def noise(self, v):
        return self._at(self.cv, v)

    def in_range(self, v: float) -> bool:
        return v >= self.volumes[0]


# Hamilton CO-RE channel, by disposable tip size (µL). Published figures, water at 20 °C:
# https://www.hamiltoncompany.com/knowledge-base/faq/what-is-the-accuracy-and-precision-of-zeus-x1
HAMILTON = {
    10: Spec("Hamilton 10 µL tip", (1, 5, 10), (0.050, 0.025, 0.015), (0.040, 0.015, 0.010)),
    50: Spec("Hamilton 50 µL tip", (1, 5, 50), (0.050, 0.025, 0.020), (0.040, 0.015, 0.0075)),
    300: Spec("Hamilton 300 µL tip", (10, 50, 300), (0.050, 0.020, 0.010), (0.020, 0.0075, 0.0075)),
    1000: Spec("Hamilton 1000 µL tip", (10, 100, 1000), (0.075, 0.020, 0.010), (0.035, 0.0075, 0.0075)),
}

# ISO 8655-2:2002 table 1: largest (systematic, random) error in µL for a piston pipette of the
# given nominal volume. The limits are absolute, so they bite hardest at small settings.
_ISO = {1: (0.05, 0.05), 2: (0.08, 0.04), 5: (0.125, 0.075), 10: (0.12, 0.08), 20: (0.2, 0.1), 50: (0.5, 0.2),
        100: (0.8, 0.3), 200: (1.6, 0.6), 500: (4.0, 1.5), 1000: (8.0, 3.0), 5000: (40.0, 15.0)}  # fmt: skip


def iso_8655(nominal: float) -> Spec:
    """A manual pipette that only just meets ISO 8655-2:2002."""
    size = min((n for n in _ISO if n >= nominal), default=None)
    if size is None:
        raise ValueError(f"ISO 8655-2 table 1 stops at {max(_ISO)} µL, asked for {nominal}")
    s, r = _ISO[size]
    v = tuple(size * f for f in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0))
    return Spec(f"ISO 8655-2 limit, {size} µL", v, tuple(s / x for x in v), tuple(r / x for x in v))


SOURCES = ("systematic", "random", "carryover", "evaporation", "wash_dilution")


@dataclass(frozen=True)
class ErrorModel:
    """Everything that separates the volumes in a protocol from the volumes in the wells.

    Args:
      specs: error tables keyed by tip capacity in µL. A tip uses the smallest key that holds it.
      film_ul: liquid left on the tip after it is emptied, which reaches the next well if the tip is
        reused. The default is a placeholder; a dye test on your own robot gives the real value.
      wash_dilution: fraction by which a sample is thinned by system liquid in washable fixed tips.
        Hanson & Chodera (2015, doi:10.1007/s10822-015-9888-6) use 0.063 for a Tecan Genesis.
      temperature_c, humidity: room conditions for evaporation from open wells.
      still_air_mm: thickness of still air above the plate, in series with the gap inside the well.
      overhead_s: time per pipetting command besides moving the liquid.
    """

    specs: dict[float, Spec] = field(default_factory=lambda: dict(HAMILTON))
    film_ul: float = 0.2
    wash_dilution: float = 0.0
    temperature_c: float = 22.0
    humidity: float = 0.45
    still_air_mm: float = 3.0
    overhead_s: float = 5.0

    def spec_for(self, capacity: float) -> Spec:
        # Filter tips hold a little less than their class, e.g. 360 µL for a "300 µL" tip.
        keys = sorted(self.specs)
        return self.specs[min(keys, key=lambda k: abs(np.log(k / capacity)))]

    def scaled(self, factor: float) -> ErrorModel:
        """The same instrument, ``factor`` times worse."""
        s = {k: replace(v, trueness=tuple(factor * x for x in v.trueness), cv=tuple(factor * x for x in v.cv), shared=tuple(factor * x for x in v.shared))
             for k, v in self.specs.items()}  # fmt: skip
        return replace(self, specs=s)

    def evaporation_ul_per_s(self, area_mm2: float, gap_mm: np.ndarray) -> np.ndarray:
        """Water lost by diffusion through the air column above the liquid (Stefan tube, dilute limit)."""
        t = self.temperature_c
        p_sat = 610.94 * np.exp(17.625 * t / (t + 243.04))  # Pa, Magnus form of Alduchov & Eskridge 1996
        c_sat = p_sat / (461.5 * (t + 273.15))  # kg/m3
        diff = 2.12e-5 * ((t + 273.15) / 273.15) ** 1.81  # m2/s, water vapour in air at 1 atm
        flux = diff * c_sat * (1 - self.humidity) / ((np.maximum(gap_mm, 0) + self.still_air_mm) * 1e-3)
        return flux * area_mm2 * 1e-6 / 998.0 * 1e9
