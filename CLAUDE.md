# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

An automated magnetics characterization lab. Three coupled parts:

- `scripts/` — Python that drives an **Omicron Bode 100** VNA and a custom **relay switching board** to measure transformers/inductors without manually re-wiring the DUT between measurements. `TransformerModel.py` holds the paper-exact math (Cogitore/Kéradec coupled-inductor model, Blache six-capacitance network, resonance detection, reciprocity/linearity checks) with a real test suite.
- `hardware/relay-board-revB/` — the current KiCad 9 board: 18-relay switching matrix, STM32F072 USB/SCPI controller, and an **integrated B-WIC measurement bridge** (three BNCs straight to the Bode 100 — no external adapter). Generated programmatically by Python, routed by freerouting with locked pre-routes.
- `firmware/` — STM32F072 firmware (libopencm3, USB CDC-ACM, SCPI parser). Crystal-less USB via HSI48 + CRS.

`hardware/relay-board-revC/` is the next board (KiCad 10, 4 layers, JLC04161H-7628 stackup written into the board file), a redesign answering an external review: Kelvin force/sense through every relay (pole 1 force, pole 2 sense), direct link relays, a standards column (100R LOAD, 1R and 10 pF check standards), a Kelvin op-amp front-end switched onto CH1, end-fed rails, unified ground with all cables on the bottom edge. `ARCHITECTURE.md` there is the design intent (incl. why the SHORT relays were dropped); `LEARNINGS.md` the hard-won placement/routing lessons (read before changing placement, pins or maze_route.py); `devtools/` inspection + router-debug scripts and new-PC setup; `EMC_COMPLIANCE.md` the EU EMC plan (EN 61326-1); `TODO.md` the open items; `REV_D_NOTES.md` the bench lessons for the next board; `FARADAY_FEEDBACK.md` notes on the EMC review tool. `hardware/B-WIC-Adapter/` is the abandoned rev A (kept for reference; its DRC never closed, the relay COM/NC pins were swapped, and its scripts hardcode another user's paths).

## Commands

```bash
pip install -r scripts/requirements.txt   # generate_schematic.py also needs kicad-sch-api (not listed)

# Math/model tests (no instruments needed). Plain script, NOT pytest: check() doesn't
# assert, so pytest would report false passes. Exits 1 on failure.
python scripts/test_model.py

# Calibration flow against fake instruments (relay check, MEAS restore, sidecar reuse, cold start)
python scripts/test_calibration.py

# Global capacitance fit recovers a known synthetic DUT (~1 min)
python scripts/test_capacitance_fit.py

# Synthetic end-to-end pipeline check: builds a known DUT (reference SYNTHETIC), writes its CSVs
python scripts/make_synthetic_dut.py
python scripts/MagneticCharacterizer.py SYNTHETIC --cache

# Relay board self-test: connects, sweeps configs, prints relay states
python scripts/RelayBoardController.py

# Main entry point (argparse): reference [--cache] [--port ASRLn::INSTR] [--bode-ip IP]
#   [--ac-resistance [--gaps ...]] [--no-auto-calibrate]
python scripts/MagneticCharacterizer.py <reference>
```

Hardware scripts that `import pcbnew` **must** run under KiCad's bundled interpreter, not the system Python:

```bash
# Schematic (kicad-sch-api, system Python) — writes relay_board.kicad_sch, runs ERC
python hardware/relay-board-revB/generate_schematic.py

# Netlist truth-table check (graph-simulates all 15 configs + OPEN/SHORT/LOAD)
python hardware/relay-board-revB/verify_board.py

# Board build: placement + all locked pre-routes + zones, then routing
"C:\Program Files\KiCad\9.0\bin\python.exe" hardware/relay-board-revB/generate_pcb.py
"C:\Program Files\KiCad\9.0\bin\python.exe" hardware/relay-board-revB/route_pcb.py

# Post-route audits and outputs
"C:\Program Files\KiCad\9.0\bin\python.exe" hardware/relay-board-revB/parasitic_report.py
python hardware/relay-board-revB/generate_bom.py
python hardware/relay-board-revB/export_fab.py      # DRC-gated Gerber/drill/pos bundle (hardcoded kicad-cli path)
python hardware/relay-board-revB/export_jlcpcb.py   # JLC BOM/CPL xlsx; needs export_fab.py's fab/relay_board_pos.csv
python hardware/relay-board-revB/simulate_calibration.py   # needs ngspice; geometry comes from generate_pcb.py constants

# Firmware (arm-none-eabi + libopencm3 at $OPENCM3_DIR, default ../libopencm3,
# built with: make -C libopencm3 TARGETS=stm32/f0)
make -C firmware
make -C firmware update  # normal path: SYST:DFU over USB + STM32CubeProgrammer (scripts/update_firmware.py)
make -C firmware flash   # st-flash over SWD (J8)
make -C firmware dfu     # dfu-util; hold BOOT0 while plugging USB
# Blank boards: STM32F072 has no empty-flash DFU fallback; first flash needs BOOT0 high at
# power-up (revB: bridge left pads of R4 and R3). Windows needs WinUSB on 0483:DF11 once (Zadig).
```

## Architecture

Three layers, bottom-up:

1. **`Bode100Analyzer.MagneticMeasurer`** — SCPI over TCP to the Bode 100 (`TCPIP::<ip>::5025::SOCKET`; IP is a default argument, override with `--bode-ip`). Measurement primitives (IAD impedance method, long-form pandas DataFrames indexed by `measurement_index` + `frequency`): `take_Rs_Ls_measurement`, `take_Z_phase_measurement`, `take_Cs_measurement`. `calibrate()` requires an explicit calibration group; it loads an existing `.mcalx`, otherwise falls back to an interactive manual OSL. It never touches the relay board.
2. **`RelayBoardController`** — SCPI over serial (115200) to the STM32, auto-detected by scanning `ASRL*` resources for an `*IDN?` starting with `OpenMagnetics,RelayBoard`. Exposes 15 configs (`CONF:MEAS n`), `signal_path()` naming, `calibration_overlay()`, and `set_calibration_mode()` (`CAL:MODE OPEN|SHORT|LOAD|MEAS`). `MATRIX_BITS`/`LOAD_HI_BIT`/`ISOLATE_BITS` mirror `firmware/include/relay_map.h` — **keeping the two in sync is manual**: `verify_board.py` checks `MATRIX_BITS` against the netlist but nothing reads `relay_map.h` (despite comments claiming otherwise).
3. **`MagneticCharacterizer`** — orchestration. Recipes (`measure`, `verify_switching`, `verify_linearity`, `characterize_inductance/resistances/capacitance/ac_resistance`, `characterize_all`): switch config → (re)calibrate if the signal path changed → measure → derive a parameter via `TransformerModel` → plot.

### Calibration is per signal path, at the isolation-relay contact plane

The OSL plane sits at the isolation relay contacts: OPEN = all four iso relays energized, SHORT = additionally close the first HI terminal's LO relay, LOAD = a fifth DUT-less matrix column with an on-board 100 Ω 0.1 % standard (R5, K13/K14). The automatic sequence lives in `MagneticCharacterizer._ensure_calibrated` (drives `set_calibration_mode`, skipped with `--no-auto-calibrate`) and writes per-path `relay_board_{signal_path}.mcalx` under `scripts/calibrations/` (`isi_board.mcalx`/`small_board.mcalx` there are rev A leftovers). Never call `relay_board.set_config()` directly from characterization code — use `MagneticCharacterizer._set_config()`, which handles recalibration on path changes. Each `.mcalx` has a `.json` provenance sidecar (re-acquired after 24 h or when board, analyzer or drive level change); on the first path of a session the raw relay check runs through the fresh OSL because IAD will not sweep uncorrected.

### Relay driving and the SCPI server (bench notes)

- `RelayBoardController.set_config()` sets every relay with `RELAY n,s` and reads the word back; it does not use `CONF:MEAS`, so the Python `CONFIGS` table is authoritative regardless of the flashed firmware. `measurement_word()` also energizes the isolation relay of every FLOATING terminal (otherwise its column bus loads the DUT with uncalibrated pF). Configs 16-19 are electrostatic-only states (windings shorted on themselves) that exist only in the Python table.
- The Bode 100 over USB needs OMICRON's `ScpiRunner.exe` (`C:\Program Files\OMICRON\BodeAnalyzerSuite`); it exits on stdin EOF, so keep stdin open (`tail -f /dev/null | ScpiRunner.exe -i 127.0.0.1 -p 5025 -s <serial>`) and pass `--bode-ip 127.0.0.1`. It drops writes sent before the instrument is initialized (the driver warms up with a query) and, in IAD mode, will not sweep without an active correction (the data query just hangs).

### The bridge measures a guarded transfer admittance

Current is sensed only in the LO rail (RC1 shunt), so strays from DUT/fixture nodes to board ground return unmeasured: a stray Cg at relative potential v contributes Cg*v*(v-1) (zero at 0/1 V, negative at 1/2). `CapacitanceFit` models HI=1 V, LO=0 V and ground separately and returns I_LO/V_HI. Configs with an empty LO rail (17-19) see only coupling into the LO rail. The LINK net has ~14 pF to ground, which is why LINK-linked states (5, 6, 2, 4) read low. Board paths outside the OSL are measured automatically with the DUT isolated (`characterize_fixture_paths`, cached in `calibrations/fixture_paths.json` per board identity) and subtracted from configs 2 and 4.

### Capacitance analysis

`characterize_capacitance` takes dense `Zhd` sweeps (10 kHz-50 MHz, 801 pts x 4 cycles) and runs `CapacitanceFit.differential_summary`: C33 direct (7, 16), ground (17-19), core-free open-link differences, and leakage-cancelling short pairs for C13/C23. The [BLA94] resonance solve is kept as `characterize_capacitance_resonance`. `CapacitanceFit.fit` is a global nodal fit (variable projection, core free per frequency) validated by `test_capacitance_fit.py`; on ferrite parts whose self-capacitance is dispersive it does not fit, and its C11/C12/C22 must not be reported. `fit(..., magnetics="free")` leaves the two-port free per frequency (no leakage model): it checks the board model on any part and gives C33/C13/C23 only. `make_report.py <reference>` builds the PDF report from cache.

### One entry point: `scripts/bench.py`

Every measurement, check, model and report is reproducible from `python scripts/bench.py <command>` (see its docstring): `check`, `characterize REF [--describe ...] [--offline]`, `report`, `spice`, `fixture-paths`, `column-map`, `drive`, `accuracy`, `link-cal`, `consistency`, `manual-check`, `firmware [--flash]`, `gui`, `tests`. Instrument commands start OMICRON's ScpiRunner themselves when nothing answers on port 5025. `BenchExperiments.py` holds the bring-up experiments as functions. `MagneticCharacterizer` refuses to write new sweeps under an existing reference when the clamped DUT's open-circuit |Z| differs from the cached one (wrong DUT on the bench); `--offline` replays without connecting.

### Measurement settings that matter (bench-verified 2026-10-11)

- Inductance: open states at the small-signal drive picked by `verify_linearity` (amplitude-permeability sweep -20..13 dBm; few-turn MnZn parts move 16 %), shorted states and winding resistances at 0 dBm (SNR), leakage read at 100 kHz (at 10 kHz the short is resistive and Im(Z)/w is noise; leakage also falls with frequency: proximity effect). RL caches at a non-default drive carry `_RL_<dBm>dBm` in the name.
- Calibration is drive- and RBW-independent (LOAD within 0.01 % at >= 0 dBm, 0.09 % at -20 dBm; 30 Hz vs 300 Hz equal). Noise falls ~1/sqrt(RBW); electrostatic states (7, 16-19, ~1 Mohm below 1 MHz) use segmented RBW 30/100/300 Hz (`Bode100Analyzer.take_Z_phase_segmented`), the rest 300 Hz. Cycles are averaged as complex values after per-point MAD outlier rejection (`CapacitanceFit.reject_outliers`).

### SPICE, GUI, report

`SpiceModel.py REF` writes `output/REF.lib` with a small-signal subcircuit (coupled L, k, r1, r2, Rp, six branch caps) and a broadband one (Foster leakage ladder; RL + Debye RC shunt network fitted by NNLS to the open-circuit admittance -- the self-capacitance of ferrite parts is a lossy, relaxing dielectric; ideal transformer; interwinding caps) and simulates every relay configuration in ngspice (KiCad's `ngspice.dll`, in-process via ctypes) against the data. `scripts/gui/app.py` (Streamlit + Plotly; `bench.py gui`) browses results, sweeps, models, capacitance and fixture data, compares DUTs, and drives the bench. `make_report.py` produces an ISO/IEC 17025-style PDF (cover, traceability, uncertainty, model vs data, appendix with checksums and the netlist).

### Cache and offline mode

Raw sweeps go to `scripts/output/{reference}_cfg{NN}_{configname}_{RL|Z|Cs}.csv` (plus `{reference}_acr_{label}_RL.csv`, `{reference}_ac_resistance.csv`, `{reference}_results.json`); `allow_use_cache=True` / `--cache` reads an existing CSV instead of re-measuring. Always use the cache when working on math/plotting rather than measurement. If either instrument fails to connect, the constructor silently sets `self.offline = True` and only cached data works.

### Rev C flow (KiCad 10 interpreter for pcbnew scripts)

`generate_schematic.py` (ERC) -> `verify_board.py` (simulates every config in 2-wire and Kelvin
mode plus OPEN/SHORT/LOAD/CHECK using `scripts/RelayMapRevC.py`) -> `generate_firmware_map.py`
(writes `firmware/include/relay_map_revc.h`; build with `make BOARD=revC`) -> `generate_pcb.py`
(placement, locked arms/rails/feeds/+5V coil tree, GND fanout, guard strips, stitching) ->
`maze_route.py` (deterministic A* routing of the measurement nets, supplies and coil returns, locked; measurement nets outer layers only, inner layers inside the void only for the +5V coil feed/returns, crosstalk-weighted cost against coil/supply/digital copper incl. broadside across the 0.21 mm prepreg) -> `route_pcb.py` -> `optimize_tracks.py` (pulls every outer-layer chain taut with exact clearance checks, drops redundant vias; skips rails/GND/USB; keeps the result only if DRC is no worse) -> `parasitic_report.py` (Kelvin arm budgets, equal HI+LO rail length per column)
-> `faraday_review.py` (OpenConverters Faraday EMC review; needs a KiCad-9-shaped copy, which it
writes). Analyses: `simulate_frontend.py` (Kelvin front-end), `simulate_calibration.py` and
`kelvin_coupling.py` (SHORT-standard residuals). The driver picks the relay map from `*IDN?`
(`revC`); calibration adds post-OSL check standards and clamp-plane fixture compensation
(`scripts/FixtureCompensation.py`, `bench.py fixture-compensation`; open/short, plus a clamp-plane load of
unknown value, `--state load --pair AC|AB|CD|AD`, which removes the on-board LOAD's residual above ~30 MHz). Keep `RelayMapRevC.py`,
`verify_board.py`, `generate_firmware_map.py` and the schematic in step.

### Hardware generation flow (rev B)

`generate_schematic.py` → `relay_board.kicad_sch` + ERC. `generate_pcb.py` (pcbnew) is the source of truth for the layout, including **every measurement-critical net as locked pre-routed copper**. 4-layer stackup: F.Cu signals, In1.Cu +5 V, In2.Cu GND, B.Cu coil returns/AGND island/USB. `verify_board.py` checks the exported `relay_board.xml` netlist against a per-relay pin→net truth table and simulates every config — update it alongside any schematic change. `DESIGN_NOTES.md` records the parasitic/calibration reasoning.

`route_pcb.py` automates the freerouting `.dsn`/`.ses` round trip for the non-critical nets only, then repairs freerouting's clearance blindness near locked copper, sweeps dangling fragments, drops fanout vias for plane nets, fills zones, runs DRC, and loops until nothing is unconnected. Do not hand-route in the GUI; change `generate_pcb.py` and re-run.

Exception: revB's `fix_usb_orientation.py`, `fix_usb_cleanup.py`, `fix_usblc6_led.py` are one-shot patches applied directly to the fab `relay_board.kicad_pcb` (run with cwd = the board dir; they write `relay_board_backup_*`). The fab master therefore differs from a fresh `generate_pcb.py` run — don't regenerate revB over it.

`relay_board_BOM.*`, `relay_board_JLC_*.xlsx`, `fab/`, `relay_board_fab.zip`, parasitic output, and `*_erc.txt` / `*_drc.txt` are generated — regenerate, don't hand-edit.

`tools/` (freerouting 1.9.0 jar + JRE, kicad-happy skills) is gitignored and not in the repo — obtain it separately; `route_pcb.py` falls back to `java` on PATH.

### Known KiCad 9 pitfalls (hard-won)

- `ZONE.SetLayer()` silently no-ops — use `LSET` + `SetLayerSet` (see `zone_layer()` in generate_pcb.py); `GetLayerName()` on zones lies, verify in the saved file.
- freerouting ignores clearance to locked ("fix") copper — hence the repair/cull/re-route loop in route_pcb.py. DSN keepouts and net-withdrawal make it worse; "(type power)" inner layers stop inner routing but strand plane pads (hence the deterministic fanout).
- pcbnew `Flip()` needs `Add()` first; scripts here avoid flipping entirely (single-sided assembly).
