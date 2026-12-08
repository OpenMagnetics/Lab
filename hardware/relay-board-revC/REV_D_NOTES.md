# Notes for rev D (from the rev C bench, 2026-12-03 .. 12-07)

What the first rev C board taught, for the next layout. Measured facts first, then the
change it suggests; hypotheses are marked as such. Details and data: `TODO.md` (BENCH sections),
`scripts/output/bench_*`, `scripts/calibrations/`. Board serial 2031373350485704003A0018.

## What worked (keep)

- Per-path OSL on on-board standards: LOAD 0.003 %, SHORT < 1 mohm, every config x mode reads back.
- Raw reciprocity 0.4-1.7 % at 0.1-1 MHz (rev B 6.6 %); link loops ~55 nH, column difference 0.3-7 nH.
- All eight Kelvin contacts work (Kelvin/2-wire ratio 1.000 per winding at 100 kHz); Kelvin resistances
  r1/r2 14/9 mohm vs 135/153 mohm 2-wire.
- On-board standards are extremely repeatable: 10 pF / 1R / empty-column readings equal to ~0.1 pF over
  5 runs and 3 days, whatever is clamped. Errors are systematic, so they can be calibrated out.
- Clamp-plane open/short/load compensation (software) recovers 2-wire to ~40 MHz on this board.

## 1. In-band resonance near 50 MHz (2-wire) -- the main bandwidth limit

- Measured: the raw OPEN/SHORT/LOAD stored in every `.mcalx` (FullRange) show, on all 16 paths, raw open
  ~ 1/(1-(f/49.5 MHz)^2) and the raw LOAD phase swinging to -30 deg at 47-50 MHz. The separation
  |short-open|/|load-open| falls from 38 (1 MHz) to 1.0-1.4 (50 MHz).
- Consequence: the on-board LOAD (standards column) no longer stands for the DUT path above ~30 MHz; the
  10 pF check droops to 4-7 pF and 1R goes to -25-25j ohm at 50 MHz. A resistor at the clamps fixes it in
  software, but every path then needs a clamp-plane load.
- Rev D:
  - Find the resonance before layout: SPICE the bridge band (CH1 divider, RC1/RC2 shunt, BNC launches,
    rails) with extracted parasitics and look for a series LC near 50 MHz. Push it above ~150 MHz
    (shorter rails/feeds, smaller loop to the shunt) or damp it (series R where it costs nothing).
  - Put the LOAD in the same electrical place as the DUT: a 100R that switches in at the terminal buses,
    not on a separate column, so OPEN/SHORT/LOAD/DUT share one error network.
  - Keep the raw-OSL separation as a design metric (> ~10 at the top of the band).

## 2. Kelvin front-end

- Compresses above ~0 dBm (100R reads 2246 raw at 0 dBm, 918 at +13); Kelvin is capped at -10 dBm, 23 dB
  below the 2-wire capacitance drive, so high impedances below ~1 MHz are noisy in Kelvin.
- Phase lags ~2.5x the simulation: raw LOAD 22 deg at 10 MHz / 116 deg at 50 MHz vs 9 / 43 deg in
  `simulate_frontend.py`. The model is optimistic (layout parasitics, op-amp macro).
- Each standard is sensed in a different topology (OPEN with the tie closed, SHORT on a bus, LOAD at the
  column pads, DUT at the clamps): Kelvin is only good to ~10 MHz, partly to 45 MHz with a clamp load.
- Rev D: more headroom (lower gain or an input attenuator, or a higher-rail / faster amplifier) so Kelvin
  runs at the full drive; re-simulate with layout parasitics; make the Kelvin standards sense where the DUT
  is sensed.

## 3. Kelvin SHORT is not an exact zero on HI=C paths

- Measured: 0.13 ohm / 21 nH on every HI=C Kelvin path vs 5 mohm / 0.75 nH on HI=A paths (raw short/load
  750 vs 20000 at 1 MHz). The 1R check's Kelvin inductance differs by the same 21 nH between directions.
- Rev D: check bus C's sense route against bus A's in the layout (asymmetric sense junction suspected);
  add a parasitic_report check that the SHORT residual is equal per terminal.

## 4. Unequal board loops to the two ends of a winding

- Measured (`c33-routes`): C33 with the magnetic changes by -2.9 / +0.5 pF (rails) and -1.2 / +5.6 pF
  (links) from 5 to 30 MHz; empty clamps change by only +0.01..+1.7 pF. Part of the earlier fwd/rev split
  was really item 1 (now 15.51 vs 15.35 pF at 20 MHz after the clamp load), but the route dependence stays.
- Rev D: equal-length arms per winding pair (A/B, C/D) and matched link-relay routes, so shorting a winding
  on itself does not drive current around it through the part's leakage.

## 5. Standards column

- The empty column reads 1.3-2 pF (5 pF at 50 MHz, 1-2 mS at 45-50 MHz); the 10 pF check reads +1.7 pF
  until the column is subtracted. The unselected standards hang on the column node through open contacts.
- Rev D: if the column stays, shorten it and isolate unselected standards (or ground their far ends);
  see also item 1 (prefer the LOAD at the terminal buses).

## 6. Clamps and operator standards

- Empty Kelvin clamps float the sense: the Kelvin OPEN needs force and sense joined in each clamp (wire
  stubs). A one-piece shorting bar across all 8 contacts is not at a two-terminal DUT's plane (series L up
  to 30 nH different).
- Rev D: a small set of plug-in calibration headers (Kelvin open, two-terminal short per pair, 100R/1 kohm
  load per pair) keyed to the clamps, so the clamp-plane compensation is repeatable and needs no solder wire.

## 7. Other bench observations

- 2-wire 1R drifted 1.12 -> 1.19 ohm in 2 h: contact resistance outside the OSL (use Kelvin for R).
- The Bode FULL-range OSL mis-corrects above ~20 MHz (coarse internal grid across a steep response);
  the USER OSL on the sweep grid works. Not a board change, but item 1 makes it worse.
- The first OSL attempt occasionally times out on loading a calibration (the driver retries; seen 2026-12-05).

## Already planned for rev D (from earlier decisions)

- 6 terminals for centre-tapped / 3-winding parts (~10 more relays, LQFP-64 MCU).
- DUT-jack ESD footprints (10 Mohm bleed, 0.2 pF diodes, DNP) if pre-compliance needs them.
