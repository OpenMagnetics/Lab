# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Bench automation for characterizing magnetic components (inductors, transformers) with an
Omicron Bode 100 vector network analyzer. It drives the instrument over SCPI/VISA, sweeps
impedance, and solves for equivalent-circuit parameters: magnetizing and leakage inductance,
coupling coefficient, turns ratio, the stray-capacitance matrix, and AC winding/core resistance.

`hardware/B-WIC-Adapter/` is a KiCad 8 project for a B-WIC test-fixture adapter used in the
leakage measurements. It is unrelated to the Python and has no build step.

## Running things

```sh
pip install -r scripts/requirements.txt
python scripts/MagneticCharacterizer.py
```

`requirements.txt` is incomplete — the code also imports `pandas`, `scipy`, and `numpy`.
Install those too.

There is no test suite, linter, or build. The entry point is the `if __name__ == "__main__"`
block at the bottom of `MagneticCharacterizer.py`, which is a scratchpad of commented-out
lines: you pick a DUT reference string and uncomment the one characterization you want to run.
Editing that block is the normal way to run something, not a smell to clean up.

**These scripts cannot run unattended.** Every characterization calls `input()` between
measurements to have a human rewire the DUT ("place secondary in short circuit…", "connect
output of primary with input of secondary…"), and constructing `MagneticCharacterizer` opens a
TCP socket to the instrument and calibrates as a side effect. Never launch them to "verify" a
change — there is no instrument at the far end of your session, and it will block on the first
prompt. Verify by reasoning, or with cached data (below).

## Working without the instrument

Every characterization method takes `allow_use_cache`. With `True`, each measurement step reads
a previously saved CSV from `scripts/output/` instead of prompting and sweeping. This is the
only way to iterate on the analysis math offline, and it is how you should test changes to any
of the solver code. The cache is keyed by filename:

```
scripts/output/{reference}_{characterization}_{quantity}.csv
```

where `reference` is the string passed to `MagneticCharacterizer(...)` (a part number like
`750315213`, or a label like `Flyback_2`). If you add a measurement step to an existing method,
add a matching `_filepath` variable and the `if allow_use_cache and os.path.exists(...)` /
`else` pair, or every cached run will start prompting again. Existing cached data is untracked
and only covers some references — check `scripts/output/` before assuming a run is replayable.

## Architecture

Two layers, and the split matters:

**`Bode100Analyzer.MagneticMeasurer`** — the instrument driver. Owns the pyvisa session
(`TCPIP::<ip>::5025::SOCKET`, IP hardcoded as a constructor default), calibration, three
measurement primitives, and the matplotlib helpers. It knows SCPI and nothing about magnetics.

**`MagneticCharacterizer.MagneticCharacterizer`** — the experiment layer. Each
`characterize_*` method is one full bench procedure: a fixed sequence of operator prompts and
sweeps, then the algebra that turns those sweeps into component parameters. It knows magnetics
and nothing about SCPI.

The `basic` / `medium` / `advanced` suffixes are increasing measurement counts and model
fidelity for the same quantity, not refactors of each other — `characterize_inductance_basic`
takes 2 sweeps and reads values off directly; `_advanced` takes 5 (open/short from both sides
plus cumulative and differential flux) and solves for the full T-model. Each is independently
useful; don't consolidate them.

### Measurement primitives

The three primitives differ mainly in the SCPI display-format preamble they write, and each
returns a different set of columns:

| Method | SCPI format | Returned columns |
| --- | --- | --- |
| `take_Rs_Ls_measurement` | `:CALC:FORM SCOM` (complex) | `resistance`, `inductance` |
| `take_Z_phase_measurement` | `:CALC:FORM SLIN` | `magnitude`, `phase` |
| `take_Cp_measurement` | `:CALC:FORM REAL` + `:CALC:ZPAR:DEF Cs` | `capacitance` |

All three return a long-format DataFrame with `measurement_index` and `frequency`, one row per
point per cycle, so a 2-cycle 201-point sweep is 402 rows. Nothing deduplicates that — analysis
code is expected to `groupby('frequency').mean()` first (`average_measurements`, or the
`plot_*` helpers which do it internally). A new primitive should follow the same shape: write
the full sweep/format preamble (they do not rely on each other's leftover state), trigger with
`:TRIG:SING` + `*OPC?`, then split the flat comma-separated `:CALC:DATA:SDAT?` response at
`number_of_measurement_points` into its two interleaved halves.

The inductance column is derived, not measured: imaginary part divided by ω. Below the first
resonance that is a real inductance; above it, it is whatever the reactance implies, which is
why the resonance-based methods sweep to 40 MHz and the inductance ones stop at 1 MHz.

### Calibration

Open/short/load fixture calibration, gated on `:SENS:CORR:FULL:ACT?`. `calibrate()` prefers
loading a stored `.mcalx` from `scripts/calibrations/`; with `force_calibration=True` it walks
the operator through the three standards and then stores the result to that path. Both paths
end with a sanity sweep — the load branch asserts the measured resistance matches
`calibration_load` to 0.01%, so pass the *actual* measured resistance of your load board
(e.g. `100.3`), not its nominal value. `MagneticCharacterizer.__init__` unconditionally loads
`calibrations/isi_board.mcalx`; `small_board.mcalx` is the alternative fixture and switching
means editing that line.

### Analysis conventions

Parameters are extracted at a single frequency (10 kHz throughout) via
`extract_value_at_frequency`, then fed to `scipy.optimize.fsolve` / `least_squares`. Note that
this helper returns the *nearest* swept point unconditionally — it never raises when the
requested frequency is outside the sweep, it silently returns an endpoint. Asking for 100 Hz on
a 10 kHz–400 kHz sweep gets you the 10 kHz sample, quietly.

`characterize_capacitance_advanced` builds its equation system as **Python source strings** and
`eval`s them inside the residual function, because which equations exist depends on how many
resonances `detect_zero_crossing` actually found in each sweep. Measured values are baked into
the strings by f-string interpolation while `C11`/`C12`/`C13`/`C22`/`C23` stay as free names
bound by the closure. If you touch these, keep the unknowns as bare identifiers matching the
tuple unpacked in `func`.

Resonances come from `scipy.signal.find_peaks` with `prominence=2` on the impedance magnitude,
classified as `"local maximum"` (parallel) or `"local minimum"` (series). The capacitance
solvers `assert` on both the count and the type of the resonances they find, so a noisy or
under-ranged sweep fails as an `AssertionError` deep in the analysis rather than at measurement
time.

The capacitance and AC-resistance methods implement specific papers, cited by URL in comments
above each — read the cited paper before changing that algebra.

## Known-broken code

Pre-existing, unrelated to any change you make; do not treat as regressions you caused:

- `MagneticMeasurer.is_calibrated()` references an undefined global `visa_session`. Dead code;
  callers use the inline `:SENS:CORR:FULL:ACT?` query instead.
- `characterize_capacitance_medium` uses a bare `Lsc` in its second solver where every other
  reference is `Lsc_at_10kHz` — `NameError` if that path runs.
- `characterize_inductance` (no suffix) takes four sweeps and then computes nothing.
- One commented-out line in the `__main__` block calls `characterizer.extract_resonances`, a
  method that does not exist — uncommenting it will not work.
