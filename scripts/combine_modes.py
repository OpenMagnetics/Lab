"""
Rev C capacitance analysis from 2-wire below a split frequency and Kelvin above it.

Why: the 2-wire capacitance sweeps run at +13 dBm and are quiet at high
impedance below ~1 MHz, but above ~20 MHz the force path between the OSL plane
and the clamps bends them (C33 falls 21 % by 31 MHz on the first board).
Kelvin senses at the clamps (7 % at 31 MHz) but its front-end limits it to
-10 dBm, which is too little for kohm-Mohm states below ~1 MHz. Each mode is
used where it is good.

    python combine_modes.py TWO_WIRE_REF KELVIN_REF OUT_REF [--split 1e6] [--swap-cd]
                            [--fit [parametric|free]] [--fit-top 2e7]

--fit free leaves the magnetic two-port free at every frequency: it checks the
board model and gives C33/C13/C23 on parts whose leakage the parametric model
cannot follow (the trimmed RM part, bench 2026-12-04), but no C11/C22/C12.

Writes OUT_REF_cfgNN_<name>_Zhd.csv (same format as a measured sweep, so every
tool reads it), prints the step between the modes at the split for every
configuration, the differential capacitances, and optionally the global fit.
"""

import argparse
import json
import pathlib

import numpy
import pandas

import CapacitanceFit as cf
import RelayBoardController as rbc

OUTPUT = pathlib.Path(__file__).parent / "output"


def combine(two_wire, kelvin, out, split):
    steps = {}
    for number, config in sorted(rbc.CONFIGS.items()):
        name = config["name"]
        low = OUTPUT / f"{two_wire}_cfg{number:02d}_{name}_Zhd.csv"
        high = OUTPUT / f"{kelvin}_cfg{number:02d}_{name}_Zhd_K.csv"
        if not (low.exists() and high.exists()):
            print(f"  cfg{number:02d} {name}: missing {'2-wire' if not low.exists() else 'Kelvin'} sweep, skipped")
            continue
        a, b = pandas.read_csv(low), pandas.read_csv(high)
        cycles = min(a.measurement_index.nunique(), b.measurement_index.nunique())
        a, b = a[a.measurement_index < cycles], b[b.measurement_index < cycles]
        if not config["HI"] or not config["LO"]:
            # Ground states (17-19): an empty rail leaves that sense rail
            # floating in Kelvin mode, so they come from 2-wire throughout.
            a.to_csv(OUTPUT / f"{out}_cfg{number:02d}_{name}_Zhd.csv", index=False)
            print(f"  cfg{number:02d} {name:20s} empty rail: 2-wire over the whole band")
            continue
        merged = pandas.concat([a[a.frequency < split], b[b.frequency >= split]], ignore_index=True)
        merged.sort_values(["measurement_index", "frequency"]).to_csv(
            OUTPUT / f"{out}_cfg{number:02d}_{name}_Zhd.csv", index=False)

        # Agreement of the two modes around the split (cycle means, +-1/3 decade).
        def mean_z(frame):
            g = frame.assign(z=frame.magnitude * numpy.exp(1j * numpy.radians(frame.phase)))
            return g.groupby("frequency").z.mean()
        za, zb = mean_z(a), mean_z(b)
        band = lambda s: s[(s.index > split / 2.15) & (s.index < split * 2.15)]
        common = numpy.interp(numpy.log(band(zb).index), numpy.log(band(za).index), band(za).to_numpy().real) \
            + 1j * numpy.interp(numpy.log(band(zb).index), numpy.log(band(za).index), band(za).to_numpy().imag)
        step = numpy.median(numpy.abs(band(zb).to_numpy() / common - 1))
        steps[number] = float(step)
        print(f"  cfg{number:02d} {name:20s} Kelvin vs 2-wire around {split/1e6:g} MHz: {step:.2%}")
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("two_wire")
    parser.add_argument("kelvin")
    parser.add_argument("out")
    parser.add_argument("--split", type=float, default=1e6)
    parser.add_argument("--swap-cd", action="store_true", help="secondary clamped reversed")
    parser.add_argument("--fit", nargs="?", const="parametric", choices=("parametric", "free"),
                        help="also run the global nodal fit (minutes)")
    parser.add_argument("--fit-top", type=float, default=5e7, help="upper band edge of the fit, Hz")
    arguments = parser.parse_args()

    print(f"Combining {arguments.two_wire} (2-wire, < {arguments.split/1e6:g} MHz) and "
          f"{arguments.kelvin} (Kelvin, above) -> {arguments.out}")
    steps = combine(arguments.two_wire, arguments.kelvin, arguments.out, arguments.split)

    summary = cf.differential_summary(str(OUTPUT), arguments.out, swap_cd=arguments.swap_cd)
    summary.pop("open_spectra")
    print(f"\n  C33            {summary['C33']['forward_pf']:.2f} pF (reverse {summary['C33']['reverse_pf']:.2f})")
    print(f"  C13 / C23      {summary['C13']['value']:.2f} +- {summary['C13']['spread']:.2f} / "
          f"{summary['C23']['value']:.2f} +- {summary['C23']['spread']:.2f} pF")
    print(f"  C13+C23 open / shorts  {summary['u_open']['value']:.2f} / {summary['u_short']['value']:.2f} pF")
    print(f"  AC-BD (0 for a lumped DUT)  {summary['open_differences']['AC']['value']:.2f} pF")
    print(f"  C11 / C22 / C12  {summary['C11']['value']:.2f} / {summary['C22']['value']:.2f} / "
          f"{summary['C12']['value']:.2f} pF")
    result = {"two_wire": arguments.two_wire, "kelvin": arguments.kelvin, "split_hz": arguments.split,
              "swap_cd": arguments.swap_cd, "mode_step_at_split": steps, "differential": summary}

    if arguments.fit:
        dataset = cf.Dataset.from_csv(str(OUTPUT), arguments.out, board="revC", swap_cd=arguments.swap_cd,
                                      band=(2e5, arguments.fit_top))
        fit = cf.fit(dataset, magnetics=arguments.fit)
        print(f"\n  global fit ({arguments.fit} magnetics, <= {arguments.fit_top/1e6:g} MHz) "
              f"chi2 {fit['chi2_reduced']:.1f}")
        print("  Blache: " + ", ".join(f"{k} {v:.2f}+-{fit['blache_sigma_pf'][k]:.2f}"
                                       for k, v in fit["blache_pf"].items()))
        print("  per-config rms %: " + ", ".join(f"{n}:{v['rms_relative']*100:.1f}"
                                                 for n, v in fit["per_config"].items()))
        result["global_fit"] = {"magnetics": arguments.fit, "band_top_hz": arguments.fit_top,
                                "chi2_reduced": fit["chi2_reduced"], "blache_pf": fit["blache_pf"],
                                "blache_sigma_pf": fit["blache_sigma_pf"], "parameters": fit["parameters"],
                                "per_config_rms_percent": {n: v["rms_relative"] * 100
                                                           for n, v in fit["per_config"].items()}}

    target = OUTPUT / f"{arguments.out}_capacitance.json"
    target.write_text(json.dumps(result, indent=2, default=float))
    print(f"\n  written {target.name}")


if __name__ == "__main__":
    main()
