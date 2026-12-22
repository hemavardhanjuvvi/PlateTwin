# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""From a dye or balance test on your own robot to an error model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, f, t

from .errors import Spec


def gravimetric_ul(milligrams, celsius: float = 20.0, hectopascal: float = 1013.25):
    """Volume of water from its weight in air: density by Tanaka et al. (2001), buoyancy against 8 g/mL steel."""
    c = celsius
    water = 999.97495 * (1 - (c - 3.983035) ** 2 * (c + 301.797) / (522528.9 * (c + 69.34881)))  # kg/m3
    air = 100 * hectopascal / (287.05 * (c + 273.15))
    return np.asarray(milligrams, float) * 1000 / (water - air) * (1 - air / 8000)


@dataclass(frozen=True)
class Level:
    """What was found at one volume, as fractions of it. Each interval covers the true value 95 % of the time or a little more."""

    nominal: float
    shared: float  # error that all channels have in common
    shared_ci: tuple[float, float]
    between: float  # standard deviation from channel to channel
    between_ci: tuple[float, float]
    within: float  # scatter of one channel
    within_ci: tuple[float, float]
    channels: int
    readings: int


@dataclass(frozen=True)
class Measured:
    name: str
    levels: tuple[Level, ...]

    @property
    def spec(self) -> Spec:
        """Ready for ``ErrorModel(specs={tip_volume: ...})``."""
        v = self.levels
        return Spec(self.name, tuple(x.nominal for x in v), tuple(x.between for x in v), tuple(x.within for x in v), tuple(x.shared for x in v))

    def __str__(self) -> str:
        def cell(x, ci):
            return f"{100 * x:6.2f} ({100 * ci[0]:.2f} to {100 * ci[1]:.2f})".ljust(27)

        rows = [f"{self.name}\n{'µL':>7}  {'shared by all, %':27}{'between channels, %':27}{'scatter, %':27}"]
        rows += [f"{v.nominal:7g}  {cell(v.shared, v.shared_ci)}{cell(v.between, v.between_ci)}{cell(v.within, v.within_ci)}" for v in self.levels]
        return "\n".join(rows)


def measure(nominal, channel, volume, name: str = "measured") -> Measured:
    """Split measured volumes into shared error, spread between channels and scatter.

    One-way random-effects analysis of variance at each nominal volume. All arguments are flat arrays with one
    entry per reading; every channel must be read equally often at a given volume, at least twice.
    """
    nominal, channel, volume = (np.asarray(x).ravel() for x in (nominal, channel, volume))
    if not len(nominal) == len(channel) == len(volume):
        raise ValueError("nominal, channel and volume need one entry per reading")
    levels = []
    for v in np.unique(nominal):
        ids = np.unique(channel[nominal == v])
        groups = [volume[(nominal == v) & (channel == c)].astype(float) / v - 1 for c in ids]
        k, n = len(groups), len(groups[0])
        if k < 2 or n < 2 or any(len(g) != n for g in groups):
            raise ValueError(f"at {v:g} µL: need two or more channels, each read the same number of times, at least twice")
        x = np.array(groups)
        if not np.isfinite(x).all():
            raise ValueError(f"at {v:g} µL: some readings are missing")
        means, a, b = x.mean(1), k - 1, k * (n - 1)
        ms_between, ms_within = n * means.var(ddof=1), x.var(1, ddof=1).mean()
        lo, hi = 0.025, 0.975
        # Between channels: Williams (1962), conservative. Scatter: chi-squared. Mean: Student's t on channel means.
        ratio = ms_between / max(ms_within, 1e-300)
        ci = [a * ms_between * max(1 - f.ppf(q, a, b) / ratio, 0) / (n * chi2.ppf(q, a)) for q in (hi, lo)]
        half = t.ppf(hi, a) * means.std(ddof=1) / np.sqrt(k)
        m = float(means.mean())
        levels.append(Level(float(v), m, (m - half, m + half),
                            float(np.sqrt(max(ms_between - ms_within, 0) / n)), tuple(float(np.sqrt(c)) for c in ci),
                            float(np.sqrt(ms_within)), tuple(float(np.sqrt(b * ms_within / chi2.ppf(q, b))) for q in (hi, lo)), k, k * n))  # fmt: skip
    return Measured(name, tuple(levels))
