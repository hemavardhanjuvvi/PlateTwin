// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// The dilution series of examples/, with the error model of platetwin/errors.py and backend.py.
// tests/test_demo.py checks it against the real backend driven by PyLabRobot.
(function (root) {
  "use strict";
  const STEPS = 11, ROWS = 8, AREA = Math.PI * 6.86 ** 2 / 4, DEPTH = 10.67; // Corning 360 µL flat-bottom well, mm
  // Hamilton's published figures for a 300 µL tip at 100 µL, interpolated on log(volume).
  const at100 = (a, b) => a + (b - a) * Math.log(100 / 50) / Math.log(300 / 50);
  const DEFAULTS = { trueness: at100(0.02, 0.01), cv: 0.0075, film: 0.2, hours: 0, rotate: false, celsius: 22, humidity: 0.45 };

  function normal(seed) {
    let a = seed >>> 0, spare = null;
    const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    return () => { if (spare !== null) { const s = spare; spare = null; return s; } const r = Math.sqrt(-2 * Math.log(1 - u())), p = 2 * Math.PI * u(); spare = r * Math.sin(p); return r * Math.cos(p); };
  }
  function evaporation(gap, o) { // µL per second through the still air above the liquid (Stefan tube)
    const t = o.celsius, p = 610.94 * Math.exp(17.625 * t / (t + 243.04)), c = p / (461.5 * (t + 273.15)), d = 2.12e-5 * ((t + 273.15) / 273.15) ** 1.81;
    return d * c * (1 - o.humidity) / ((Math.max(gap, 0) + 3) * 1e-3) * AREA * 1e-6 / 998 * 1e9;
  }
  // Returns concentrations [plate][row * STEPS + column] in µM. Column 1 is meant to hold 100 µM.
  function pipette(plates, seed, options) {
    const o = { ...DEFAULTS, ...options }, z = normal(seed), out = new Float64Array(plates * ROWS * STEPS);
    for (let p = 0; p < plates; p++) {
      const channel = Array.from({ length: ROWS }, z);
      for (let r = 0; r < ROWS; r++) {
        let c = 100, v = 200; const vol = [];
        for (let k = 0; k < STEPS - 1; k++) {
          const ch = o.rotate ? (((r - k) % ROWS) + ROWS) % ROWS : r; // channel ch serves row (ch + k) mod 8
          const got = Math.max(0, 100 * (1 + channel[ch] * o.trueness + z() * o.cv)), given = got - Math.min(o.film, got);
          out[(p * ROWS + r) * STEPS + k] = c; vol.push(v - got); v = 100 + given; c = c * given / v;
        }
        out[(p * ROWS + r) * STEPS + STEPS - 1] = c; vol.push(v);
        if (o.hours) vol.forEach((v0, k) => { let w = v0; const n = Math.ceil(o.hours * 6), dt = o.hours * 3600 / n; for (let i = 0; i < n; i++) w = Math.max(0, w - evaporation(DEPTH - w / AREA, o) * dt); out[(p * ROWS + r) * STEPS + k] *= v0 / w; });
      }
    }
    return out;
  }
  const nominal = Array.from({ length: STEPS }, (_, k) => 100 * 0.5 ** k);
  function ic50(conc) { // one per row, fitted against the concentrations the protocol promised; the true value is 1 µM
    const n = conc.length / STEPS, out = new Float64Array(n);
    for (let i = 0; i < n; i++) { let l = 0; for (let it = 0; it < 12; it++) { let a = 0, b = 0; const e = Math.exp(l); for (let k = 0; k < STEPS; k++) { const f = 1 / (1 + nominal[k] / e), s = f * (1 - f); a += (1 / (1 + conc[i * STEPS + k]) - f) * s; b += s * s; } l += a / b; } out[i] = Math.exp(l); }
    return out;
  }
  function wellError(conc) { // root-mean-square relative error of each well over all plates
    const e = new Float64Array(ROWS * STEPS); for (let i = 0; i < conc.length; i++) e[i % e.length] += (conc[i] / nominal[i % STEPS] - 1) ** 2;
    return e.map((x) => Math.sqrt(x / (conc.length / e.length)));
  }
  root.PlateTwin = { pipette, ic50, wellError, nominal, DEFAULTS, STEPS, ROWS };
  if (typeof module !== "undefined") module.exports = root.PlateTwin;
})(typeof window !== "undefined" ? window : globalThis);
