"""
Clamp-plane open/short fixture compensation (Keysight / Voltech practice).

The automatic OSL sits at the isolation-relay plane: everything between it
and the DUT leads -- the arms, the clamps, and whatever the on-board SHORT
path differs from the DUT path by -- is not in it. Commercial practice
removes that with a one-time compensation at the DUT plane:

  Keysight Impedance Measurement Handbook 4.3: open/short compensation,
      Zdut = (Zm - Zs) / (1 - (Zm - Zs) * Yo),   Yo = 1 / (Zo - Zs)
  "Short measurement is performed by connecting the test fixture terminals
  directly together"; "the compensation must be performed with the same
  conditions" as the DUT measurement.
  Voltech AT series: a dummy header whose windings are replaced by shorting
  links, compensation stored per test.

Here: OPEN = nothing clamped, SHORT = one shorting bar (or a dummy header)
across all four clamps, both force and sense positions. Both are measured
through the normal per-path OSL for every signal path the configuration
table uses and stored per board identity in calibrations/fixture_compensation.json.
The shorting bar's own inductance can be declared (Keysight 4.7.5, "define
the short bar's inductance") and is added back to Zs.
"""

import datetime
import json
import pathlib

import numpy

FILE_NAME = "fixture_compensation.json"
#: Sweep grid of the compensation measurements (log), shared by every path.
BAND = (1e4, 5e7)    # USER OSL on this grid; Kelvin at -10 dBm is too noisy for it below 10 kHz
POINTS = 201
#: Where each standard is trustworthy (bench 2026-12-04, rev C). Above ~30 MHz
#: the on-board OSL itself is wrong away from 100 ohm (10 pF and 1R check
#: standards, and the clamp-plane short reads -3..-50 ohm at 50 MHz); the
#: Kelvin open is noise below ~3 MHz at -10 dBm. Outside its band each
#: standard is continued from the band edge as what it physically is: the
#: short as R + jwL, the open as G + jwC.
VALID_BAND = {"short": (1e4, 3e7), "open": (1e4, 3e7)}
VALID_BAND_KELVIN = {"short": (1e4, 3e7), "open": (3e6, 3e7)}


def complex_z(data):
    """Complex Z from a Z/phase or an Rs/Ls sweep (long-form, averaged)."""
    f = data["frequency"].to_numpy()
    if "magnitude" in data:
        return f, data["magnitude"].to_numpy() * numpy.exp(1j * numpy.radians(data["phase"].to_numpy()))
    return f, data["resistance"].to_numpy() + 1j * 2 * numpy.pi * f * data["inductance"].to_numpy()


def _interp(f_target, f, z):
    """Complex log-frequency interpolation (outside the band: nearest value)."""
    x, xt = numpy.log10(f), numpy.log10(numpy.clip(f_target, f.min(), f.max()))
    return numpy.interp(xt, x, z.real) + 1j * numpy.interp(xt, x, z.imag)


def _standard(f, entry, state):
    """Stored open/short impedance at f, continued physically outside its band."""
    ff = numpy.asarray(entry["frequency"])
    z = numpy.asarray(entry[f"{state}_re"]) + 1j * numpy.asarray(entry[f"{state}_im"])
    low, high = entry.get(f"{state}_band", (ff.min(), ff.max()))
    keep = (ff >= low) & (ff <= high)
    ff, z = ff[keep], z[keep]
    out = _interp(f, ff, z)
    w, w_edge = 2 * numpy.pi * numpy.asarray(f, dtype=float), 2 * numpy.pi * ff[[0, -1]]
    for side, mask in ((0, f < ff[0]), (1, f > ff[-1])):
        if not numpy.any(mask):
            continue
        edge = z[0] if side == 0 else z[-1]
        if state == "short":     # R + jwL
            out[mask] = edge.real + 1j * w[mask] * edge.imag / w_edge[side]
        else:                    # G + jwC
            y = 1.0 / edge
            out[mask] = 1.0 / (y.real + 1j * w[mask] * y.imag / w_edge[side])
    return out


def compensate(f, zm, entry):
    """Keysight open/short compensation of a measured Z at frequencies f."""
    zo = _standard(f, entry, "open")
    zs = _standard(f, entry, "short")
    zs = zs + 1j * 2 * numpy.pi * f * entry.get("short_bar_h", 0.0)
    yo = 1.0 / (zo - zs)
    return (zm - zs) / (1.0 - (zm - zs) * yo)


def apply(data, entry):
    """Return a copy of a Z/phase or Rs/Ls sweep with the compensation applied."""
    if entry is None:
        return data
    f, z = complex_z(data)
    z = compensate(f, z, entry)
    data = data.copy()
    if "magnitude" in data:
        data["magnitude"] = numpy.abs(z)
        data["phase"] = numpy.degrees(numpy.angle(z))
    else:
        data["resistance"] = z.real
        data["inductance"] = z.imag / (2 * numpy.pi * f)
    return data


class Store:
    """calibrations/fixture_compensation.json: {board, acquired, paths: {key: entry}}."""

    def __init__(self, calibrations_path, board_identity):
        self.path = pathlib.Path(calibrations_path) / FILE_NAME
        self.board = board_identity
        self.data = {"relay_board": board_identity, "paths": {}}
        if self.path.exists():
            stored = json.loads(self.path.read_text())
            if board_identity is None or stored.get("relay_board") == board_identity:
                self.data = stored

    def entry(self, key):
        return self.data.get("paths", {}).get(key)

    def put(self, key, state, f, z, short_bar_h=0.0, kelvin=False):
        entry = self.data.setdefault("paths", {}).setdefault(key, {"frequency": list(map(float, f))})
        if not numpy.allclose(entry["frequency"], f):
            entry.clear()
            entry["frequency"] = list(map(float, f))
        entry[f"{state}_re"] = list(map(float, z.real))
        entry[f"{state}_im"] = list(map(float, z.imag))
        entry[f"{state}_band"] = list((VALID_BAND_KELVIN if kelvin else VALID_BAND)[state])
        if state == "short":
            entry["short_bar_h"] = float(short_bar_h)
        entry[f"{state}_acquired"] = datetime.datetime.now().isoformat(timespec="seconds")

    def save(self):
        self.data["relay_board"] = self.board
        self.path.write_text(json.dumps(self.data))
        return self.path


def _self_test():
    """A known DUT behind a known fixture comes back exactly."""
    f = numpy.logspace(3, 7.5, 50)
    w = 2 * numpy.pi * f
    z_series = 0.1 + 1j * w * 30e-9          # arms + SHORT residual
    y_shunt = 1j * w * 2e-12                 # clamp strays
    def fixture(z_dut):
        return z_series + 1.0 / (1.0 / z_dut + y_shunt) if numpy.all(z_dut != 0) else z_series
    z_open = z_series + 1.0 / y_shunt
    entry = {"frequency": f, "open_re": z_open.real, "open_im": z_open.imag,
             "short_re": numpy.full_like(f, 0.1), "short_im": w * 30e-9}
    for z_dut in (1e-6 * 1j * w + 0.02, 1.0 + 0 * w, 1 / (1j * w * 10e-12)):
        recovered = compensate(f, fixture(z_dut), entry)
        assert numpy.allclose(recovered, z_dut, rtol=1e-9), "compensation does not invert the fixture"
    banded = dict(entry, open_band=(1e4, 1e6), short_band=(1e4, 1e6))
    for z_dut in (1e-6 * 1j * w + 0.02, 1.0 + 0 * w, 1 / (1j * w * 10e-12)):
        recovered = compensate(f, fixture(z_dut), banded)
        # The open here is 2 pF BEHIND the 30 nH series path, so G + jwC is
        # exact only to second order (w^2 LC): 5e-4 at the top of the band.
        assert numpy.allclose(recovered, z_dut, rtol=1e-3), "band continuation is not physical"
    print("FixtureCompensation self-test: 3 DUTs recovered exactly through a series+shunt fixture, "
          "also with the standards continued outside their band")


if __name__ == "__main__":
    _self_test()
