# PlateTwin

[![Tests](https://github.com/hemavardhanjuvvi/PlateTwin/actions/workflows/test.yml/badge.svg)](https://github.com/hemavardhanjuvvi/PlateTwin/actions/workflows/test.yml) ![Licence: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/licence-PolyForm%20Noncommercial%201.0.0-blue)

**Find out what a pipetting protocol really puts in the wells, before you run it.**

[PyLabRobot](https://github.com/PyLabRobot/pylabrobot) drives liquid-handling robots from Python. It tracks how much liquid each well should hold, but not what is dissolved in it or how far off it is likely to be. Its volume tracker says so: "no longer tracks individual liquids".

**Try it live: [hemavardhanjuvvi.github.io/PlateTwin](https://hemavardhanjuvvi.github.io/PlateTwin/).** Pipette a plate in your browser and see how far off the answer is.

PlateTwin is a PyLabRobot backend. Give it to `LiquidHandler` in place of the robot and run your protocol unchanged. It pipettes thousands of slightly different plates at once and tells you, for every well:

- the concentration you will get, with bias and CV
- which error source is responsible: channel calibration, random scatter, tip carry-over or evaporation
- which wells are contaminated, with what, and how much
- which steps look wrong: volumes below the tip's specified range, wells that run dry, aspirating before mixing

<p align="center"><img src="docs/dose_response.svg" width="520" alt="Plate heat map: concentration error grows from 0.1 % in column 1 to 8 % in column 11"></p>

## What a dilution series does

The plate above is a 1:2 dilution series on eight channels with Hamilton's published specifications: 2 % trueness and 0.75 % CV at 50 µL, better above that. Ten steps later the concentration is off by 8 %.

![Left: calibration error grows linearly over dilution steps. Right: distribution of fitted IC50](docs/error_growth.png)

- **Channel calibration dominates.** A channel that delivers 1 % too much does it at every step, so its error adds up linearly. Random scatter only grows with the square root of the number of steps.
- **Replicates on the same channel do not help.** They share the calibration error. Spread replicates over channels.
- **Fresh tips do not fix it.** With this protocol the IC50 has a CV of 5.4 % with or without them.
- **Rotating the channels does.** If a different channel makes each step, the calibration errors average instead of adding up. The last well goes from 8.1 % off to 3.3 %, and the IC50 CV from 5.4 % to 2.2 %, with the same tips and the same liquid. It costs two minutes ([`examples/rotate_channels.py`](examples/rotate_channels.py)).
- **Leaving the plate uncovered for four hours shifts the IC50 by 12 %.** Every well loses water at nearly the same rate, so the whole curve moves and still looks perfect.

Rotation averages errors that differ *between* channels. It does nothing for an error they all share, such as a wrong liquid class. It also needs room behind the plate for the channels that are not in use.

The assay in this example has no noise. All of the scatter comes from pipetting. Run it with `python examples/dose_response.py`.

## Measure your own robot

A data sheet is an average of somebody else's robots. It also leaves out the error that all channels share, for instance from a liquid class that does not suit your buffer. Rotating channels cannot remove that one.

One plate is enough to find it. Let every channel fill four wells at each of three volumes, weigh the plate or read a dye in it, and hand over the volumes:

```python
from platetwin import ErrorModel, UncertainBackend, measure

found = measure(nominal, channel, volume, name="our robot, dye test")   # one entry per well
print(found)
backend = UncertainBackend(ErrorModel(specs={300: found.spec}))
```

[`examples/calibrate.py`](examples/calibrate.py) does this for a made-up robot that delivers 3 % too little at 100 µL:

```
     µL  shared by all, %           between channels, %        scatter, %
     20   -5.82 (-7.65 to -3.99)      2.08 (1.24 to 4.40)        1.31 (1.03 to 1.83)
    100   -3.10 (-4.28 to -1.92)      1.37 (0.86 to 2.85)        0.64 (0.50 to 0.88)
    200   -2.47 (-3.38 to -1.55)      1.05 (0.63 to 2.20)        0.63 (0.49 to 0.88)
```

In brackets are 95 % intervals. Then it predicts the dilution series above:

| Error model | IC50 found, true value 1 | CV |
|---|---|---|
| Hamilton's data sheet | 1.01 | 5.4 % |
| The dye test | 1.11 | 4.6 % |
| The robot itself | 1.11 | 5.0 % |

Every curve is shifted by 11 % and looks perfect. The data sheet gives no hint of it, and one plate of dye finds it.

Eight channels say little about how much channels differ, which is why that interval is wide. For a balance, `gravimetric_ul` turns milligrams of water into microlitres with the density and buoyancy corrections.

## Use it

```sh
pip install git+https://github.com/hemavardhanjuvvi/PlateTwin
```

```python
from pylabrobot.liquid_handling import LiquidHandler
from platetwin import UncertainBackend, table, plate_svg

backend = UncertainBackend(replicates=2000)
lh = LiquidHandler(backend=backend, deck=deck)        # was: backend=STARBackend()
await lh.setup()

backend.fill(plate["A1"][0], 200, drug=100.0)         # µL, then concentrations in any unit
await my_protocol(lh, tips, plate)                    # unchanged
await backend.wait(3600)                              # an hour on the deck, uncovered

print(table(backend.results(plate["A1:A11"], "drug")))
print(backend.contaminated(plate.get_all_items(), "drug"))
print(*backend.warnings, sep="\n")
open("plate.svg", "w").write(plate_svg(backend, plate, "drug"))
```

`backend.samples(well, "drug")` returns the raw simulated concentrations, so you can push them through your own analysis, as the example does for an IC50 fit.

A well that runs dry in any simulated plate has no concentration there. `plate_svg` draws it as a dashed circle marked "dry".

You can also type in figures you already have:

```python
from platetwin import ErrorModel, Spec, iso_8655

mine = Spec("our P300 head, dye test, June", volumes=(10, 50, 300), trueness=(0.06, 0.03, 0.01), cv=(0.03, 0.012, 0.008))
backend = UncertainBackend(ErrorModel(specs={300: mine}, film_ul=0.4, temperature_c=24, humidity=0.35))
```

`iso_8655(200)` gives a manual pipette that only just passes ISO 8655-2:2002.

## How it works

Volumes and dissolved amounts are arrays with one entry per simulated plate, so a whole protocol runs once.

The array is divided into blocks. One block has every error switched on. One has none and is the plate you meant to make. Each of the others has a single error source. That gives the result, the reference and the breakdown from the same pass.

| Source | Model |
|---|---|
| Channel calibration | One normal draw per channel that lasts the whole run, scaled by the trueness at each volume (as in [Hanson & Chodera 2015](https://doi.org/10.1007/s10822-015-9888-6)), plus the error all channels share, if you measured one |
| Random scatter | A fresh normal draw per aspiration, scaled by the CV at that volume |
| Carry-over | A film stays in an emptied tip and joins the next liquid it touches, even if the tip went back to the rack in between |
| Evaporation | Diffusion of vapour through the air in the well (Stefan tube), from well geometry, temperature and humidity |
| Wash dilution | Optional loss of concentration in washable fixed tips |

## What the tests check

| Check | Agreement |
|---|---|
| Mean and spread of one transfer against the specification | 2 % |
| Serial dilutions (1:2 and 1:4, eight steps) against first-order error propagation | 3 % random, 5 % systematic |
| Evaporation over 6 h against the exact Stefan-tube solution | 0.02 % |
| Error-free block against PyLabRobot's own volume trackers, on random protocols | exact |
| Solute conserved between wells and tips, on random protocols | 10⁻¹² |
| Carry-over and wash dilution against hand calculation | exact |
| Gain from rotating channels against the statistics of ten shared errors | 3 % |
| Tips from a refilled rack start clean | yes |
| The 95 % intervals of `measure`, over 2000 simulated tests at three spreads | shared error and scatter 95 ± 1.5 %, spread between channels at least 94 % |
| `gravimetric_ul` against the Z factors of ISO 8655-6 at 20 and 25 °C | 10⁻⁴ |
| The browser demo against the real backend, IC50 mean and spread | 0.5 % and 4 % |

## Limits

- **The 0.2 µL tip film is a placeholder.** It depends on the liquid and the tip, and I have no measurement behind it. Set `film_ul` from a dye test before you trust contamination numbers. Which wells are contaminated does not depend on it.
- Published specifications are for water. Viscous, volatile or foaming liquids are worse.
- Trueness is read as one standard deviation of the calibration error between channels, following Hanson & Chodera. If you read it as a hard limit, systematic errors are smaller by up to √3.
- Wells are treated as mixed. PlateTwin warns when a protocol draws from a well before mixing it but does not model the gradient.
- Evaporation assumes still room air. A fan or a laminar-flow hood is much faster.

## Licence

[PolyForm Noncommercial 1.0.0](LICENSE): free for research, teaching and personal use. See [COMMERCIAL.md](COMMERCIAL.md) for company use.
