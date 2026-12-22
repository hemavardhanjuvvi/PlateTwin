# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""The browser demo repeats the dilution series in JavaScript. Hold it to the real backend."""

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

root = Path(__file__).parent.parent
sys.path.insert(0, str(root / "examples"))
import dose_response  # noqa: E402
import rotate_channels  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs node")


def in_browser(**options):
    code = (f"const B=require({json.dumps(str(root / 'demo/plate.js'))}),c=B.pipette(3000,5,{json.dumps(options)}),i=B.ic50(c);"
            "const m=i.reduce((a,b)=>a+b)/i.length,s=Math.sqrt(i.reduce((a,b)=>a+(b-m)**2,0)/i.length);"
            "console.log(JSON.stringify({m,s,e:[...B.wellError(c)]}))")  # fmt: skip
    return json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)


@pytest.mark.parametrize("rotate,hours", [(False, 0), (False, 4), (True, 0)])
def test_demo_matches_the_backend(rotate, hours):
    run = rotate_channels.simulate(True, 3000) if rotate else dose_response.simulate(True, hours, 3000)
    backend, plate = asyncio.run(run)
    ic50, got = dose_response.fitted_ic50(backend, plate), in_browser(rotate=rotate, hours=hours)
    assert got["m"] == pytest.approx(ic50.mean(), abs=0.005)
    assert got["s"] == pytest.approx(ic50.std(), rel=0.04)
    # The demo leaves out evaporation during the few minutes of pipetting itself.
    want = [[backend.result(plate[f"{r}{c}"][0], "drug").rms_error for c in range(1, 12)] for r in "ABCDEFGH"]
    assert np.mean(np.reshape(got["e"], (8, 11)), axis=0) == pytest.approx(np.mean(want, axis=0), abs=0.006)
