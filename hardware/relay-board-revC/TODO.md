# revC TODO

## BENCH 2026-12-03 -- first built board on the Bode 100 (DUT: RM concentric, modified)

Board serial 2031373350485704003A0018, firmware 2.0.0. Data: `scripts/output/REVC_DUT_20261203_*`.

Works: relay readback of every config x mode; per-path OSL (LOAD 0.003 %, SHORT < 1 mohm);
1R check 1.12 ohm (2-wire); terminal pairs clean (A-B, C-D inductive, cross pairs open);
link loops ~55 nH, column difference 0.3-7 nH; raw reciprocity 0.4-1.7 % at 0.1-1 MHz
(rev B 6.6 %). All eight Kelvin contacts verified (Kelvin/2-wire ratio per winding 1.000 at
100 kHz, normalised to the front-end gain 22.2 read on the 100R).

Open:
- [ ] 10 pF check reads +1.7 pF: standards-column stray outside the OSL (column with nothing
      selected reads 1.3-2 pF). The check now subtracts it; the column itself rises to 7.4 pF
      at 50 MHz.
- [ ] FULL-range OSL mis-corrects above ~20 MHz, drive-dependent: LOAD re-reads 127+10j ohm at
      50 MHz at 0 dBm, 100.9+1.3j at 13 dBm. Capacitance sweeps now take a USER OSL on their
      own grid (LOAD within 0.084 % to 50 MHz). Other HF sweeps (Z, 0 dBm) still use FULL.
- [ ] Config 7 (C33, electrostatic) falls as C(1-(f/65 MHz)^2): 15.6 pF -> 4.2 pF at 50 MHz,
      with the USER OSL too, in both directions (7/16 similar). Rev B rose with f (series L).
      Not the Kelvin contacts. In Kelvin mode it is much flatter (15.4 / 15.1 / 14.4 / 13.1 /
      9.1 pF at 10 / 19 / 31 / 39 / 50 MHz vs 2-wire 15.1 / 14.3 / 12.0 / 8.6 / 3.4): mostly the
      2-wire force path beyond the iso plane, i.e. board, not DUT. Next: empty clips, known C0G.
- [x] Kelvin OSL works (2026-12-03). Three fixes: (1) Kelvin OPEN keeps the 2-wire tie closed
      (with the clamps isolated the sense buses floated and the front-end read ~0 V, not what an
      open DUT presents; RelayMapRevC, firmware compose_word, verify_board check); (2) standards
      checked through the fresh OSL in Kelvin mode; (3) Kelvin drive capped at -10 dBm.
      Kelvin checks: 1R 1.007-1.008 ohm, 10 pF 9.6-10.0 pF (read at 1-10 MHz, column read with
      the tie closed). Windings: r1 14 mohm, r2 9 mohm at 1 kHz (2-wire: 135 / 153 mohm).
- [ ] Kelvin front-end compresses above ~0 dBm (x22 to CH1): 100R reads 2246 raw at 0 dBm, 1898
      at +6, 918 at +13; the Bode rejects a FULL OSL taken at >= 0 dBm. Kelvin is capped at
      -10 dBm (23 dB below the +13 dBm the 2-wire capacitance sweeps use), so high impedances
      below ~1 MHz are noisy in Kelvin. Rev D: lower the front-end gain (~x2-4) or add an
      attenuator so Kelvin can use the full drive.
- [ ] 2-wire 1R check drifted 1.12 -> 1.17-1.19 ohm within 2 h (two paths fail +/-15 %): contact
      resistance outside the OSL. Use Kelvin for resistances.
- [x] CapacitanceFit global fit chi2 ~1.2e4 (rev B RM: 22) -- two causes (2026-12-04):
      1. Board model: rev C linked buses sit on no rail and had no strays (C_LH/C_LG/C_LL were
         fixed to 0 with the LINK rail gone). Now stamped per linked bus: C_LH 1.5, C_LL 2.2,
         C_LG 23 pF fitted.
      2. The DUT: the trimmed part's short-circuit impedance carries ~3.7 uH of extra leakage
         that rises, then collapses to 0.4 uH with a ~92 ohm loss peak at 5-9 MHz (intact RM:
         0.7 uH, flat). Likely half-turn flux through one outer leg (ferrite). No smooth leakage
         form fits it (Debye/Cole-Cole/Lorentz/parallel RLC/core-proportional: 5-25 % rms), so
         C11/C22/C12 cannot be separated on this part.
      `fit(..., magnetics="free")` (two-port free per frequency; `combine_modes.py --fit free`)
      tests the board model on any part: chi2 16.2 to 20 MHz on REVC_DUT_COMB_20261204
      (2-wire alone 14.4), C33 15.44, C13 -8.09, C23 7.80 pF, agreeing with the differential.
- [ ] Above 20 MHz the free fit still breaks (chi2 200-1600 per config, every config): same band
      as the C33 droop. Fixture series terms also hit their bounds (L_link ~210-240 nH against
      ~55 nH measured, L_arm_A 200 nH). Bench 2026-12-04 (DUT clamped throughout) split it in two:
      1. Board loops x DUT leakage (2-wire, from ~5 MHz): `bench.py c33-routes` measures C33 with
         each winding shorted through the rails (configs 7/16) or through the A-B / C-D link
         relays. 5 -> 30 MHz change: rails -2.9 / +0.5 pF (fwd / rev), links -1.2 / +5.6 pF --
         same electrostatics, so it is the unequal board paths to the two ends of each winding
         driving current around it through the part's resonant 4 uH leakage (intact RM on rev B:
         +0.6 pF, smooth). On-board standards are flat here (10 pF 9.85 pF to 30 MHz), so it is
         not the calibration. Clamp-plane compensation cannot remove it (circulating current
         between two arms of one rail). Options: equal-length arms per winding pair (A/B, C/D)
         in the next layout; or model it (free fit has per-terminal arms: add the link routes
         as extra configurations to pin them).
      2. Calibration plane (2-wire > ~30 MHz, Kelvin > ~10 MHz): `bench.py hf-standards` reads
         the 10 pF / 1R / 100R standards on the same USER OSL as the DUT. LOAD re-reads 100.00
         (by construction) but 10 pF droops (2-wire 9.2/8.8 pF at 40 MHz, 6.7/4.3 at 50;
         Kelvin 9.2/9.0 at 20 MHz, 6.3/5.2 at 40) and 1R goes non-physical (2-wire -25-25j ohm
         at 50 MHz; Kelvin R 1.0 -> 9.6 ohm). The empty standards column climbs 1.6 -> ~5 pF
         with ~1-2 mS at 45-50 MHz. Kelvin at -20 dBm = -10 dBm: linear, not front-end
         compression or slew. One complex scale error (bad LOAD only) does not explain the 1R,
         so OPEN/SHORT (terminal bus) and LOAD (standards column) are not one plane above
         ~30 MHz. Needs the clamp-plane fixture compensation (empty clamps + shorting bar,
         `bench.py fixture-compensation`) or a known part in the clamps to say which reading
         is right; until then trust 2-wire <= 30 MHz, Kelvin <= 10 MHz (the combination's
         Kelvin-above-5-MHz choice is wrong above ~10 MHz).
      Offline follow-up 2026-12-04:
      - Re-split (REVC_DUT_COMB10_20261204: 2-wire < 10 MHz, Kelvin above, free fit <= 30 MHz):
        chi2 20.9, C33 15.47, C13 -8.04, C23 8.48 pF; differential C23 8.30 +- 0.30 (was 7.80 with
        the 5 MHz split) -> C23 carries ~0.5 pF of mode/split dependence. Fewer fixture terms at
        their bounds (5 vs 11), but L_link still ~200 nH against ~55 nH measured.
      - Link routes added to the free fit (2-wire, 1-30 MHz): the model predicts the forward and
        reverse routes identically (both rise to ~26 pF at 30 MHz); measured forward FALLS
        (19.1 -> 17.7) and reverse rises (19.0 -> 24.6). Fitting them only reaches 22.6/22.7.
        The lumped board model has no term that is antisymmetric under swapping which winding
        is on HI (all series-L x ground-stray terms raise C in a guarded measurement). Candidates:
        mutual coupling between the HI and LO loops, or ground-return current sharing the
        shunt's return. Not modelled; the empty-clamp c33-routes run tells board vs DUT.
      Bench 2026-12-05 (magnetic out; data output/bench_*_empty.csv, calibrations/fixture_compensation.json):
      - Empty clamps: C33 paths read 0.15-0.2 pF flat to 40 MHz (cfg 7), 0.2 -> 1.2 pF at 40 MHz
        (cfg 16); on-board standards repeat the DUT-day readings (errors are stable).
      - c33-routes empty, 5 -> 30 MHz: rails +0.01, links +0.16, rails_rev +0.41, links_rev
        +1.69 pF (links offset 3.6 pF = B/D buses). The falls only appear with the magnetic in:
        the droop is the part's leakage through unequal board paths.
      - Clamp-plane compensation (fixture-compensation, now on USER OSL): 2-wire open 0.2-0.6 pF,
        shorts 25-230 mohm / 25-230 nH, steady to 30 MHz; Kelvin shorts 15-140 mohm / 40-160 nH.
        Kelvin OPEN needs force and sense joined in each clamp (wire stubs): empty Kelvin clamps
        float the sense (3-200 kohm "opens", discarded). Kelvin open is noise below ~3 MHz.
        Every short reads -3..-50 ohm at 50 MHz (calibration, problem 2). Standards now carry
        validity bands (FixtureCompensation.VALID_BAND*: short and open <= 30 MHz, Kelvin open
        >= 3 MHz), continued outside as R + jwL / G + jwC. Short bar = solder wire, 0 nH declared
        (its own L is then subtracted from DUTs: slight over-correction).
      - Applied to the magnetic's 2-wire C33 sweeps: ~0.2-0.3 pF of clamp stray comes off
        (C33 ~15.3-15.4 pF, not 15.59) and the series-L rise of cfg 16 goes; both directions
        then fall (cfg 7 / 16 at 20 MHz: 13.87 / 15.16 pF).
- [ ] Known C0G across clamps A-C (`hf-standards --label c0g`): which reading is right above 30 MHz.
  2026-12-07: no small C on hand; a 10 uF 50 V electrolytic across A-C instead (`bench_hf_standards_cap.csv`,
  `_c0g.csv` is the solder short left in: compensates to 0 +- 10 mohm / 0.3 nH, i.e. compensation reproducible).
  Compensated ESR 2.24-2.29 ohm at 1 MHz, 1.9-2.1 ohm at 10 MHz in all four paths (2-wire/Kelvin x fwd/rev);
  series L disagrees by up to 30 nH between paths: the short spanned all 8 contacts, the part only A-C, so the
  short is not at the DUT's plane -- compensate a two-terminal part with a short at the same two clamps. Above
  30 MHz R goes negative (-3..-75 ohm) in every path: the OSL-plane problem again, independent of the DUT.
  Still open: a small (4.7-100 pF) capacitor for the C question.
- [x] Offline 2026-12-07: can the on-board check standards correct > 30 MHz? No.
  - The column readings (COLUMN, 10 pF, 1R) are systematic: equal to ~0.1 pF across 5 runs over 3 days, any
    clamp content, -10/-20 dBm.
  - But no correction referenced to them is physical: a constant lumped model of the standards paths runs to its
    bounds (negative L/C), and per frequency the OPEN/SHORT the OSL "used", referred to the column, come out
    inductive / 20-40 ohm resistive at 50 MHz; Kelvin does not fit at all (13-16 % residual).
  - Raw OSL data (the FullRange OPEN/SHORT/LOAD inside every .mcalx): in 2-wire all 16 paths share an in-band
    resonance near 50 MHz (raw open ~ 1/(1-(f/49.5 MHz)^2), raw LOAD phase swings to -30 deg at 47-50 MHz);
    the separation |short-open|/|load-open| collapses 38 -> 1.0-1.4. LOAD is the only standard taken with the
    standards column connected, so near the resonance it sees a different error network from OPEN/SHORT/DUT --
    no impedance offset describes that. Fix candidates: move/damp the ~50 MHz resonance (hardware), or take the
    LOAD in the DUT's own path (clamp-plane open/short/LOAD compensation, Keysight handbook 4.3).
  - Kelvin: raw LOAD phase lags 22 deg at 10 MHz and 116 deg at 50 MHz vs 9 / 43 deg in simulate_frontend.py;
    and each standard is sensed in a different topology (OPEN tie closed, SHORT on a bus, LOAD at the column
    pads, DUT at the clamps).
  - Kelvin SHORT is not an exact zero on HI=C paths: 0.13 ohm / 21 nH vs 5 mohm / 0.75 nH on HI=A paths
    (raw short/load 750 vs 20000 at 1 MHz, all HI=C -K paths). Matches the 1R check (+14 nH cfg7, -7 nH cfg16).
    Clamp-plane compensation removes it from measurements; check bus C's sense route.
- [x] Clamp-plane LOAD (2026-12-07): open/short/load compensation in FixtureCompensation.py; a resistor of unknown
  value across A-C (`fixture-compensation --state load [--kelvin] --pair AC`), read as R parallel C in 1-10 MHz.
  It is 1000.3-1007 ohm, 0.1-0.7 pF in all 12 paths. Checked on sweeps from earlier days (not the resistor):
  2-wire C33 of REVC_DUT 15.3 / 15.5 / 15.3 / 15.0 / 14.3 / 13.4 pF at 10/20/30/40/45/50 MHz (open/short only:
  14.9 ... 4.2); reverse 15.3 ... 14.5 at 40 MHz. Electrolytic ESR stays positive to 50 MHz, L flat 85-88 nH to
  45 MHz; empty clamps 0.04 pF at 50 MHz. 2-wire is now good to ~40 MHz. Most of the "problem 1" fwd/rev C33
  split (13.87 vs 15.16 pF at 20 MHz) was this residual k: now 15.51 vs 15.35.
  Kelvin only partly: AB-CD-K flat to 45 MHz, CD-AB-K still falls (11.9 pF at 50 MHz).
- [ ] Load placements AB, CD, AD (`--pair`), both modes: the four cover all 16 paths; only AC is stored.
- [ ] Re-run combine_modes with 2-wire above the split now that 2-wire is better than Kelvin at HF.
- [x] Full Kelvin characterization (REVC_DUT_K_20261204) and 2-wire < 5 MHz + Kelvin above
      (combine_modes.py -> REVC_DUT_COMB_20261204): the modes agree within 0.3-3 % at 5 MHz on
      every config with both rails (ground states 17-19 float in Kelvin: 2-wire only).
      C33 15.59 pF (reverse 15.63), C13 -8.36 +- 0.16, C23 7.80 +- 0.45 pF, AC-BD -0.47 pF.
      Kelvin noise at -10 dBm: USER-OSL LOAD re-reads 0.4-0.6 % (2-wire < 0.1 %); tolerances
      are mode-dependent (USER 1 %, FULL load check 0.5 %).

## STATUS 2026-10-13 (3) -- routed on two layers, DRC clean, no via in a pad, fab + JLC files generated

Every net is routed by our own router, **tracks on F.Cu and B.Cu only**. DRC: 0 unconnected,
0 clearance, 0 shorts, 0 dangling tracks, 0 dangling vias. `parasitic_report.py`: all budgets met.
No via sits in an SMD pad. Layout ready to order; the firmware build (open items) is not.
`export_fab.py` (DRC gate passed), `generate_bom.py`, `export_jlcpcb.py` have run; the JLC
placement file is verified pad for pad against JLC's library footprints (119 placements).

Rebuild from source (KiCad 10 interpreter, from hardware/relay-board-revC; ~80 min here):

    python generate_schematic.py && python verify_board.py && python generate_firmware_map.py
    K="C:/Program Files/KiCad/10.0/bin/python.exe"
    $K generate_pcb.py && $K maze_route.py && $K maze_route.py --fine && $K maze_route.py --fine --polish
    $K route_pcb.py --no-freerouting && $K fix_boxed_pads.py && $K route_pcb.py --stage-fill
    $K parasitic_report.py
    python generate_bom.py && python export_fab.py && python export_jlcpcb.py

`route_pcb.py --no-freerouting` now does, in order: close track-to-pad gaps, sweep dead copper
(`cleanup_dangling.py`), open the planes under the floating nodes (with ground bridges through
rings), GND fan-out and stitching, zone fill, make T-junctions explicit, remove what DRC still
flags as dangling, DRC.

Decided with the user 2026-10-13:
- Inner layers carry no tracks. They are solid GND except openings that follow the copper of the
  floating nodes (terminal buses, arms, clips; 0.75 mm margin), with a 1 mm ground bridge through
  every ring of openings so no ground is left as an island (13 bridges, ~0.1 pF each).
- East mirrors west: column order A B E D C, link relays K18 (B-D) under D and K17 (B-C) under C.
- No open stubs: none left in DRC or in Faraday.
- Force-arm budget 26 mm for A and C (the far iso relay), 16 mm for B and D.
- VBUS TVS D9 on the VBUS run beside the receptacle; 100 nF C37 at the coil switch IN pin.
- Clip holes stay 4.0 mm (solder the plugs); 10 pF standard +/-2 %, yellow-green PWR/RUN LEDs,
  yellow BUSY LED accepted. BNC positions kept. "Kelvin" removed from the board title.
- Assembly at JLCPCB.

`fix_boxed_pads.py` is a patch of this routed board (it names tracks by their coordinates and
stops, leaving the file alone, on a board routed differently): after a new full route the pads
it handles have to be looked at again.

Faraday (d73ca92) on this board: 98 findings, none of them an open stub. What is left and why:
- plane-crossing (2 grouped, high) + sparse-reference: the openings under the floating nodes, on
  purpose. Other nets cross them for 778 mm in total (was 1923 mm before the bridges and the
  0.75 mm margin). Faraday's 1682 / 439 mm figures sum whole segments.
- esd-clamp-distance (high): D9 is 9 mm of track from the VBUS pin. The VBUS trunk under the
  receptacle sets that on a single-sided assembly; the USBLC6 (D2) also clamps VBUS ~4 mm from
  the pin and Faraday does not count it.
- coupled-bundle / 3W / coupled-run (68): relay-drive lanes, coil returns, LED and strap lines --
  static during a measurement and river-routed as bundles on purpose; and the standards-column
  nets, of which one is in use at a time.
- decoupling-distance (6): the bulk capacitors; every IC has its own 100 nF at the pin.
- via-stub (23 GHz), diff-skew (1 mm, 6 ps), connector-ground-spread (BNCs follow the end-fed
  rails, continuous plane between them): not relevant at <= 50 MHz / accepted.
Tickets for the cases where Faraday is wrong or has no way to be told are filed with the tool's
maintainer (9 tickets, 2026-10-13); FARADAY_FEEDBACK.md has the notes.

Open before ordering:
- [ ] Firmware not built against the regenerated relay map (relay pins changed: PF1 -> PC13,
      PA0..PA2 order mirrored).
- [ ] /TB is 194 mm long (B reaches the cross-bay link relays K17/K18 around the standards
      column); calibrated per configuration, but it is the longest floating node.
- [x] Vias in SMD pads: the router left 88 (63 on the 2026-10-12 handoff board). `vias_out_of_pads.py`
      (run by `route_pcb.py --no-freerouting`) moves 84 beside their pad; the 4 boxed in by a
      neighbour's track (U4.14 /K17_COIL, R3.2 /NRST, R40.1 /COIL_EN, R25.2 /FE_AMP) are fixed by
      `fix_boxed_pads.py`, which moves the neighbour (R40 itself by 0.1 mm). 0 left.
- [x] Architecture reviewed after N. Rosano's remark (2026-10-13: "the Kelvin lines should be 100 %
      coaxial"). Decision: keep it as it is -- relays, plane openings under the floating nodes, no
      driven guard. `simulate_guard.py`: a guard island leaves ~2 pF below 1 MHz but puts a negative
      conductance across the winding (-53 kohm at 3 MHz, -5.4 kohm at 10 MHz, -250 ohm at 50 MHz),
      which reads as extra Q at self-resonance and can oscillate. The force/sense coupling of a rigid
      board is constant and goes with the stored clip-plane short.
- [ ] On the first rev C boards, measure the real ground capacitance of each terminal (configs
      17-19, DUT absent and present) against the estimate (~6 / 15 / 8 / 8 pF for A / B / C / D).
      Reopen the guard question only if that number limits the accuracy.
- [ ] Store the clip-plane open/short compensation per path in the MCU flash, so the board carries
      it and the user only ever clamps the DUT.
- [ ] `optimize_tracks.py` leaves the board worse and restores it: not used.
- [ ] Silkscreen warnings: 5 LED labels at 0.9 mm (rule 1.0), 'CH2' / 'USB' / '5VIN' text over pads.
- [ ] Return-path stitching has no room beside 53 signal vias.

## BOOT0 has no way to be driven high (blank boards cannot be flashed over USB)

**Found on:** first revB board bring-up, 2026-10-01.

**Problem.** BOOT0 (U1 pin 44) is only tied to GND through R4 (10k). A blank
STM32F072 does **not** fall back to the system bootloader when its flash is
empty (no empty-check on this part, confirmed on hardware), so a fresh board
runs nothing and never enumerates on USB. The first board was flashed by
hand-soldering wires to the left pads of R4 (BOOT0) and R3 (+3V3) and touching
them together while plugging USB in. J8 (SWD) is the only other entry point and
needs an ST-Link; it is not populated by JLC.

**Fix (unchanged in revC so far):** `generate_schematic.py:436-439`
(R4 pull-down), placement at `generate_pcb.py:139`.

1. Add a tactile switch **SW1 between BOOT0 and +3V3**, next to the USB-C
   connector so it can be held while plugging in. Keep R4 10k to GND. Optionally,
   add a series 1k on the button side so a stuck/shorted switch can't fight a
   future GPIO.
2. Also bring BOOT0 and +3V3 out to two adjacent **test pads** (or a 2-pad
   solder jumper) as a no-BOM fallback.
3. Optional: add a **RESET button** (NRST to GND) so entering DFU doesn't need
   replugging: hold BOOT, tap RESET.
4. Choose a JLC basic/extended SMD tact switch so it's assembled, then update
   `verify_board.py`, the BOM, and re-run generate_schematic → generate_pcb →
   route_pcb → verify_board → export_fab.

**Related firmware item (done, firmware 1.1.0):** `SYST:DFU` reboots a flashed
board into the ROM DFU bootloader (`RelayBoardController.enter_dfu()`), so
updates need no strap; verified on hardware 2026-10-01. The button is only
needed for first flash / recovery.

## Status LED is too bright

D1 is fed through R10 = 1k (~1.4 mA). Firmware 1.1.1 dims it with 2 % software
PWM (10 kHz SysTick); raise R10 (e.g. 4.7k–10k) in revC so it isn't distracting without PWM.

## Measurement-path fixes from the rev B bench bring-up (2026-10-10/11)

Measured on the rev B board with two DUTs (T26 3C90 toroid, RM concentric); numbers are
reproducible with `python scripts/bench.py column-map`, `consistency`, `fixture-paths`.
Everything below is outside the per-path OSL plane, so it lands in the DUT result.

### 1. Column paths are asymmetric because both rails are fed near the middle  — IN PROGRESS
**Measured:** HI→column→LO relative to column A: **B −39.3 nH, C −32.7 nH, D +4.1 nH**
(repeatable to 0.04 nH). **Cause:** the HI rail is fed at x = 87 (DESCENT_HI_X) and the LO
rail at x = 111 (DESCENT_LO_X); per column the rail length HI+LO is A 88 mm, B 44 mm,
C 44 mm, D 88 mm (~0.8 nH/mm). This is what put the reciprocity check 7.5 % off and biased
Lsc by ~5 % (now corrected in software from `fixture_paths.json`).
**Fix:** feed the HI rail from the WEST end (west of column A) and the LO rail from the EAST
end (east of column D): HI(t) + LO(t) is then the same for every column. The common
extra length sits inside every path's OSL, so it calibrates out.

### 2. LINK net: ~14.5 pF to ground and 39–94 nH loops through two column buses
**Measured:** the series-aiding identity 4·Y(Lcum) = Y(BC open) leaves −19 pF on both DUTs →
LINK net (rail + two linked columns + their relays) ≈ **14.5 pF to board ground**; it sits
at V/2 in Lcum/Ldif and the bridge (current sensed in LO only) sees −Cg/4.
LINK loops A→t: **B +39 nH, C +53 nH, D +94 nH** (111–198 mΩ).
**Likely cause:** ~12 relays hang on the LINK net when two columns are linked (4 LINK relays
+ 3 matrix relays and an iso relay per linked column); their contact-to-coil capacitance goes
to AC ground through the drivers. The planes are already voided under the signal region
(PLANE_VOID), so it is not plane capacitance.
**Fix (needs a decision — changes firmware/driver tables):** replace the LINK rail and the
four column LINK relays (K3, K6, K9, K12) by **dedicated link relays directly between the
terminal nodes** at the iso plane: A-B, C-D (winding shorts) and B-C, B-D (series aiding /
opposing). Same relay count; links become a few mm long, symmetric, with one contact and no
column bus. All LINK uses today are A+B, C+D, B+C, B+D (configs 2, 4, 5, 6, 18, 19).

### 3. Isolated clamp still couples ~2 pF to ground, ~0.1 pF to HI
**Measured:** guarded-model fit of the open-link family on both DUTs (clamp→GND 1.95/2.26 pF,
clamp→HI 0.13/0.09 pF). A floating terminal is isolated, but its clamp, arm and the iso
relay's open NC contact (plus that relay's coil) remain on the DUT node.
**Fix:** shorten the arm/NC stub, keep copper and the coil-drive traces away from the clamp
bay, and route the iso relay coil feed on the far side of the relay.

### 4. SHORT standard does not follow the DUT path
The OSL SHORT closes the first HI terminal's LO relay, skipping the LO terminal's column and
contact that the DUT path includes. With fix 1 the residual is symmetric; a dedicated
per-pair short at the iso COM side would remove it entirely.

### 5. (unchanged) Kelvin force/sense to the clamps; populate G6K-2F-RF-S (lower open-contact
capacitance than the -Y used on the prototype). See ../relay-board-revB/TODO_revC.md.

## Rev C implementation status (2026-10-11)

Architecture, the review response (N. Rosano) and the reasoning are in `ARCHITECTURE.md`.

### Done in the generators (schematic ERC 0, `verify_board.py` passes)
- [x] BOOT0 button SW1 (+ R17 1k series), RESET button SW2, BOOT0/+3V3 strap pads TP1/TP2, R10 4.7k.
- [x] End-fed rails: HI fed west of column A (SOURCE), LO fed east of column D (shunt + CH2).
- [x] Direct link relays K15..K18 (A-B, C-D, B-C, B-D); LINK rail and K3/K6/K9/K12 removed.
- [x] SHORT: four SHORT relays were designed, simulated and dropped (ARCHITECTURE.md section 3): same-size
      residual, extra Cps error; replaced by clamp-plane fixture compensation (`bench.py fixture-compensation`).
- [x] Standards column: K19..K21 select 100R LOAD, 1R and 10 pF check standards (Kelvin-sensed), verified
      after every OSL.
- [x] Full Kelvin: clamp pad 1 force / pad 2 sense, pole 2 of every signal relay switches sense,
      2-wire tie K22, CH1 select K23, OPA356 front-end (`simulate_frontend.py`: CMRR 60 dB with
      0.1 % mismatch; flat 11 Hz-12.5 MHz into CH1 at 1 Mohm, 240 Hz-12 MHz at 50 R).
- [x] Kelvin LOAD: R5 sensed at its pads through net ties NT1/NT2.
- [x] Unified ground (AGND island + R11 removed), 4-layer JLC04161H-7628 SIG/GND/GND/SIG (stackup in
      the board file), all cable connectors on the bottom edge, VBUS ferrite, USB CM choke, stitching vias
      <= 4 mm, return-path vias at every signal via, decoupler vias at 90 degrees beside the pads.
- [x] MCU per AN4325: 100 nF at every VDD/VDDIO2/VBAT pin, VDDA ferrite + 1 uF + 10 nF, 4.7 uF bulk;
      Cortex 2x5 SWD header next to the MCU; MCU rotated so USB/SWD pins face their connectors.
- [x] Status LEDs: PWR (hardwired), RUN (PC13: 1 Hz blink until the USB host configures the
      board, then on), BUSY (PB6: relays switching), KELVIN (PB7), PROG (PB8: set before the ROM
      DFU jump, lit through a firmware update).
- [x] Firmware 2.0.0: `make BOARD=revC` (generated `relay_map_revc.h`), staggered coil switching,
      16-relay USB budget, unused pins analog, `CONF:KELV`. Driver picks the map from `*IDN?`.

- [x] DUT interface: 8 banana jacks (Kelvin F/S pairs, 19.05 mm) for Grayhill 02-1 clips / Kelvin leads /
      adapter boards; iso relays between the jack rows; arms F.Cu, no vias.
- [x] TMP117 fixture temperature (calibration re-acquired on > 2 C drift), UID serial, relay counters,
      test pads, TPS2051C coil switch (enabled after enumeration), SMF5.0A VBUS TVS, USB shield RC option,
      10 uF per driver, plated GND mounting holes + cable-edge bonding strip.

### JLC rules used from the start (jlcpcb.com capabilities, 2026-10)
0.15 mm min track (0.25 default), 0.18-0.2 mm clearance, vias 0.3/0.6 mm, 0.5 mm copper to edge,
parts >= 2.5 mm from the edge (no rails needed), silk 0.15 mm / 1.0 mm text, 3 fiducials
(1 mm, 2 mm mask, >= 3.35 mm from the edge); no via-in-pad (a paid option on 4 layers).

### Still to verify before ordering
- [x] Route + DRC clean (2026-10-12); `parasitic_report.py` runs (see STATUS for its two arm-budget failures).
- [x] CM choke pinout (2026-10-12): TDK ACM2012 windings are 1-4 and 2-3 (TDK equivalent-circuit
      library), not 1-2 / 3-4 -- the first netlist swapped D+/D- at the connector (USB would never
      have enumerated). Netlist fixed, footprint turned 180 deg so the pair reaches D2 uncrossed.
- [x] LCSC numbers for every JLC BOM line, live stock checked 2026-10-12 (export_jlcpcb.JLC_BASIC).
- [x] Prototype relays: G6K-2F-Y-TR (C47190, JLC stock) -- decided 2026-10-11; RF-S only if the measured
      open-contact capacitance floor demands it.
- [ ] Bode 100 SCPI for the CH1 1 Mohm input in Kelvin mode; Kelvin recipe + calibration in
      MagneticCharacterizer; one-time 2-wire fixture compensation (open/short at the clamps).
- [x] `simulate_calibration.py` (ngspice DLL) and `kelvin_coupling.py` for the SHORT decision.
- [x] `export_fab.py` for 4 layers (ran 2026-10-12).
- [ ] Shorting-bar accessory for the fixture compensation (a 4-clamp bar or dummy header); declare its
      inductance with `--short-bar-nh`.
- [ ] LCSC for R18 (1R 0.5 % 1206), C30 (10 pF C0G +/-0.1 pF 0603), TMP117AIDRV, TPS2051CDBV,
      SMF5.0A, banana jacks (hand-fit; Cinch/Johnson 108-0740-001 or Keystone 575-4) and Grayhill 02-1 (accessory).
- [x] Decided 2026-10-11: rev C jacks routed as they are (no bleed resistors, no ESD diodes); treat them as
      measurement terminals for ESD and confirm with the lab.
- [x] `RelayBoardController._reconnect`: a USB drop during switching reopens the port (auto-detect if
      the COM number moved), refuses a different board serial, re-drives the word (bench-tested on rev B).
      Firmware 2.0.0: IWDG 1 s + relay state restored after a watchdog reset.
- [ ] MagneticCharacterizer: repeat a Bode sweep interrupted by a relay-board drop.
- [ ] Pre-compliance run per EMC_COMPLIANCE.md section 5 (CM current < 2-3 uA on USB and BNC cables).
- [x] Decided 2026-10-11: 4 Kelvin terminals for rev C (6 terminals for CT / 3-winding parts planned for rev D:
      ~10 more relays, LQFP-64 MCU); no USB isolator for now (Kelvin front-end rejects the ground loop).

## Future (not rev C)
- [ ] DUT-jack ESD: 10 Mohm bleed per jack + 0.2 pF ESD-diode footprints (DNP) if pre-compliance needs them
      (EMC_COMPLIANCE.md section 4).
- [ ] 3-winding / centre-tapped magnetics. Until rev D's 6 terminals: measure as three pairs
      (W1-W2, W1-W3, W2-W3; unused winding shorted on itself) and merge with
      `scripts/combine_windings.py` (3x3 inductance matrix, couplings, both-others-shorted
      inductances; written and self-tested, not yet bench-validated). Capacitances to the third
      winding need the 6-terminal board.
