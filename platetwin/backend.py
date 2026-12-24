# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""A PyLabRobot backend that pipettes thousands of slightly different plates at once."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, MutableMapping
from dataclasses import dataclass

import numpy as np
from pylabrobot.liquid_handling.backends.backend import LiquidHandlerBackend
from pylabrobot.resources import Container, Tip

from .errors import SOURCES, ErrorModel


@dataclass(frozen=True)
class Warn:
    """Something in the protocol worth a second look."""

    code: str
    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.code:16} {self.where:24} {self.message}"


class Liquid:
    """Volume and dissolved amounts, one entry per simulated plate."""

    __slots__ = ("volume", "amount")

    def __init__(self, n: int):
        self.volume = np.zeros(n)
        self.amount: dict[str, np.ndarray] = {}

    def take(self, v: np.ndarray) -> Liquid:
        """Remove up to ``v`` µL of well-mixed liquid."""
        v = np.clip(v, 0, self.volume)
        out = Liquid(len(v))
        out.volume = v
        f = np.divide(v, self.volume, out=np.zeros_like(v), where=self.volume > 0)
        for s, a in self.amount.items():
            out.amount[s] = a * f
            self.amount[s] = a - out.amount[s]
        self.volume = self.volume - v
        return out

    def add(self, other: Liquid) -> None:
        self.volume = self.volume + other.volume
        for s, a in other.amount.items():
            self.amount[s] = self.amount.get(s, 0) + a

    def concentration(self, solute: str) -> np.ndarray:
        a = self.amount.get(solute, np.zeros_like(self.volume))
        return np.divide(a, self.volume, out=np.full_like(self.volume, np.nan), where=self.volume > 0)


class _ByContainer(MutableMapping):
    """Liquids by container object.

    PyLabRobot hashes a resource by its description, which includes its place on the deck. A plain dict
    would lose the liquid of a trough as soon as somebody moved it.
    """

    def __init__(self) -> None:
        self._items: dict[int, tuple[Container, Liquid]] = {}  # holding the container keeps its id from being reused

    def __getitem__(self, c: Container) -> Liquid:
        try:
            return self._items[id(c)][1]
        except KeyError:
            raise KeyError(c) from None

    def __setitem__(self, c: Container, lq: Liquid) -> None:
        self._items[id(c)] = (c, lq)

    def __delitem__(self, c: Container) -> None:
        del self._items[id(c)]

    def __iter__(self) -> Iterator[Container]:
        return (c for c, _ in self._items.values())

    def __len__(self) -> int:
        return len(self._items)


class _TipState:
    def __init__(self, n: int):
        self.liquid = Liquid(n)
        self.nominal = 0.0
        self.touched: set[str] = set()  # solutes the tip has been in contact with


class UncertainBackend(LiquidHandlerBackend):
    """Drop-in backend: pass it to ``LiquidHandler`` and run a protocol unchanged.

    The simulated plates are split into blocks. The first block has every error switched on, one
    block has none (the plate the protocol intends), and one block per source has only that source.
    A single pass through the protocol therefore gives the result, the reference and the breakdown.
    """

    def __init__(self, model: ErrorModel | None = None, replicates: int = 2000, seed: int = 0, num_channels: int = 8):
        super().__init__()
        self.model = model or ErrorModel()
        self.replicates = replicates
        self._channels = num_channels
        self._head96_installed = True
        self.rng = np.random.default_rng(seed)
        self.blocks = ("all", "ideal", *SOURCES)
        self.n = replicates * len(self.blocks)
        self._on = {s: self._mask("all") | self._mask(s) for s in SOURCES}
        # One persistent calibration error per channel and simulated robot; the 96-head has its own 96.
        self._calibration = {}
        self.wells: MutableMapping[Container, Liquid] = _ByContainer()
        self.warnings: list[Warn] = []
        self.elapsed_s = 0.0
        self._tips: dict[object, _TipState] = {}
        # The tip itself is kept too. Otherwise a new tip could be given the address, and the history, of an old one.
        self._by_tip: dict[int, tuple[Tip, _TipState]] = {}
        self._unmixed: set[int] = set()  # ids of containers, which self.wells keeps alive

    # -- set-up ------------------------------------------------------------------------------

    def _mask(self, block: str) -> np.ndarray:
        return np.repeat(np.array(self.blocks) == block, self.replicates)

    def fill(self, container: Container, volume: float, **concentrations: float) -> None:
        """Put liquid in a container before the protocol starts. Any concentration unit will do."""
        lq = Liquid(self.n)
        lq.volume[:] = volume
        lq.amount = {s: np.full(self.n, c * volume) for s, c in concentrations.items()}
        self.wells[container] = lq
        container.tracker.set_volume(volume)

    async def wait(self, seconds: float) -> None:
        """Let time pass on the deck, uncovered."""
        self._evaporate(seconds)

    # -- error model -------------------------------------------------------------------------

    def _warn(self, code: str, where, message: str) -> None:
        w = Warn(code, where if isinstance(where, str) else where.name, message)
        if w not in self.warnings:
            self.warnings.append(w)

    def _displaced(self, volume: float, tip: Tip, channel) -> np.ndarray:
        """What a piston set to ``volume`` really moves."""
        spec = self.model.spec_for(tip.maximal_volume)
        if channel not in self._calibration:
            self._calibration[channel] = self.rng.standard_normal(self.n)
        z = (self._calibration[channel] * spec.bias(volume) + spec.offset(volume)) * self._on["systematic"]
        e = self.rng.standard_normal(self.n) * self._on["random"] * spec.noise(volume)
        return np.maximum(volume * (1 + z + e), 0)

    def _evaporate(self, seconds: float) -> None:
        self.elapsed_s += seconds
        on = self._on["evaporation"]
        for c, lq in self.wells.items():
            area, depth = _open_area(c), c.get_size_z()
            if not area:
                continue
            # The gap barely changes in one step, but long waits are subdivided so that it can.
            steps = max(1, math.ceil(seconds / 600))
            for _ in range(steps):
                gap = depth - lq.volume / area
                loss = self.model.evaporation_ul_per_s(area, gap) * seconds / steps
                lq.volume = np.maximum(lq.volume - loss * on, 0)

    def _well(self, c: Container) -> Liquid:
        if c not in self.wells:
            self.wells[c] = Liquid(self.n)
        return self.wells[c]

    # -- operations --------------------------------------------------------------------------

    def _aspirate(self, container: Container, volume: float, tip: Tip, channel, mix) -> None:
        state, well = self._tips[channel], self._well(container)
        spec = self.model.spec_for(tip.maximal_volume)
        if not spec.in_range(volume):
            self._warn("below_range", container, f"{volume:g} µL is below the smallest specified volume ({spec.volumes[0]:g} µL) of the {spec.name}")  # fmt: skip
        if id(container) in self._unmixed and not mix:
            self._warn("unmixed", container, "aspirated after a dispense without mixing; the model assumes it is homogeneous")  # fmt: skip
        if mix:
            self._unmixed.discard(id(container))
        if mix or volume:
            self._rinse(state, well)
        want = self._displaced(volume, tip, channel)
        if np.mean((want > well.volume)[self._mask("all")]) > 0.01:
            p = np.mean((want > well.volume)[self._mask("all")])
            self._warn("runs_dry", container, f"holds too little for {volume:g} µL in {100 * p:.0f} % of simulated runs")  # fmt: skip
        got = well.take(want)
        if self.model.wash_dilution:
            for s in got.amount:
                got.amount[s] = got.amount[s] * (1 - self.model.wash_dilution * self._on["wash_dilution"])
        state.liquid.add(got)
        state.nominal += volume
        state.touched |= {s for s, a in got.amount.items() if a.any()}

    def _rinse(self, state: _TipState, well: Liquid) -> None:
        """An emptied tip carries a film; it joins the next liquid the tip enters."""
        if state.nominal == 0 and state.liquid.volume.any():
            film, state.liquid = state.liquid, Liquid(self.n)
            well.add(film)

    def _dispense(self, container: Container, volume: float, tip: Tip, channel, mix) -> None:
        state, well = self._tips[channel], self._well(container)
        if state.nominal - volume > 1e-6:
            out = state.liquid.take(self._displaced(volume, tip, channel))
            state.nominal -= volume
        else:  # emptying the tip: everything leaves except the film
            state.nominal = 0.0
            film = np.minimum(self.model.film_ul * self._on["carryover"], state.liquid.volume)
            out = state.liquid.take(state.liquid.volume - film)
        was_empty = not well.volume.any()
        well.add(out)
        cap = container.max_volume
        if cap and np.mean((well.volume > cap)[self._mask("all")]) > 0.01:
            self._warn("overflows", container, f"exceeds {cap:g} µL")
        if mix or was_empty:
            self._unmixed.discard(id(container))
        else:
            self._unmixed.add(id(container))

    def _clock(self, ops) -> None:
        # Channels work in parallel, so a command takes as long as its slowest channel.
        def seconds(op):
            t = op.volume / (op.flow_rate or 100.0)
            if op.mix:
                t += 2 * op.mix.repetitions * op.mix.volume / (op.mix.flow_rate or 100.0)
            return t

        self._evaporate(self.model.overhead_s + max(map(seconds, ops)))

    # -- PyLabRobot interface ----------------------------------------------------------------

    async def setup(self):
        await super().setup()

    async def stop(self):
        pass

    def serialize(self) -> dict:
        return {**super().serialize(), "num_channels": self._channels, "replicates": self.replicates}

    @property
    def num_channels(self) -> int:
        return self._channels

    def _pick(self, tip: Tip, channel) -> None:
        # A tip put back in its rack and picked up again keeps its history.
        self._tips[channel] = self._by_tip.setdefault(id(tip), (tip, _TipState(self.n)))[1]

    async def pick_up_tips(self, ops, use_channels):
        for op, ch in zip(ops, use_channels):
            self._pick(op.tip, ch)

    async def drop_tips(self, ops, use_channels):
        for ch in use_channels:
            self._tips.pop(ch, None)

    async def aspirate(self, ops, use_channels):
        for op, ch in zip(ops, use_channels):
            self._aspirate(op.resource, op.volume, op.tip, ch, op.mix)
        self._clock(ops)

    async def dispense(self, ops, use_channels):
        for op, ch in zip(ops, use_channels):
            self._dispense(op.resource, op.volume, op.tip, ch, op.mix)
        self._clock(ops)

    async def pick_up_tips96(self, pickup):
        for i, tip in enumerate(pickup.tips):
            if tip is not None:
                self._pick(tip, ("head96", i))

    async def drop_tips96(self, drop):
        for ch in [c for c in self._tips if isinstance(c, tuple)]:
            del self._tips[ch]

    def _each96(self, op, f):
        wells = op.wells if hasattr(op, "wells") else [op.container] * len(op.tips)
        for i, (well, tip) in enumerate(zip(wells, op.tips)):
            if tip is not None:
                f(well, op.volume, tip, ("head96", i), op.mix)
        self._clock([op])

    async def aspirate96(self, aspiration):
        self._each96(aspiration, self._aspirate)

    async def dispense96(self, dispense):
        self._each96(dispense, self._dispense)

    async def pick_up_resource(self, pickup):
        self._evaporate(self.model.overhead_s)

    async def move_picked_up_resource(self, move):
        self._evaporate(self.model.overhead_s)

    async def drop_resource(self, drop):
        self._evaporate(self.model.overhead_s)

    def can_pick_up_tip(self, channel_idx: int, tip: Tip) -> bool:
        return True

    # -- results -----------------------------------------------------------------------------

    def samples(self, container: Container, solute: str | None = None, block: str = "all") -> np.ndarray:
        """Volumes, or concentrations of ``solute``, across simulated plates."""
        lq = self._well(container)
        return (lq.volume if solute is None else lq.concentration(solute))[self._mask(block)]

    def result(self, container: Container, solute: str | None = None) -> WellResult:
        x = self.samples(container, solute)
        ideal = float(self.samples(container, solute, "ideal")[0])
        parts = {}
        for s in SOURCES:
            y = self.samples(container, solute, s)
            # Root-mean-square distance from the intended value: counts bias as well as scatter.
            parts[s] = float(np.sqrt(np.mean((y - ideal) ** 2)))
        return WellResult(container.name, solute, ideal, float(np.mean(x)), float(np.std(x)), parts)

    def results(self, containers, solute: str | None = None) -> list[WellResult]:
        return [self.result(c, solute) for c in containers]

    def contaminated(self, containers, solute: str, above: float = 0.0) -> Mapping[str, float]:
        """Wells that should hold none of ``solute`` but do, with the mean concentration found."""
        out = {}
        for c in containers:
            if self._well(c).volume.any() and not np.nan_to_num(self.samples(c, solute, "ideal")).any():
                x = float(np.nanmean(self.samples(c, solute)))
                if x > above:
                    out[c.name] = x
        return out


@dataclass(frozen=True)
class WellResult:
    name: str
    solute: str | None
    ideal: float
    mean: float
    sd: float
    contributions: Mapping[str, float]

    @property
    def cv(self) -> float:
        return self.sd / self.mean if self.mean else math.nan

    @property
    def bias(self) -> float:
        return self.mean / self.ideal - 1 if self.ideal else math.nan

    @property
    def rms_error(self) -> float:
        """Relative root-mean-square distance from the intended value."""
        return math.hypot(self.sd, self.mean - self.ideal) / self.ideal if self.ideal else math.nan

    @property
    def dominant(self) -> str:
        return max(self.contributions, key=self.contributions.get)


def _open_area(c: Container) -> float:
    """Liquid surface in mm²; 0 for shapes where it is unknown."""
    kind = getattr(c, "cross_section_type", None)
    x, y = c.get_size_x(), c.get_size_y()
    if kind is not None and kind.value == "circle":
        return math.pi * x * x / 4
    return x * y
