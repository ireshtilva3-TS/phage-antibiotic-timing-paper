"""Command-line interface: ``phagetiming window | law | simulate``.

Examples
--------
    phagetiming window --example
    phagetiming law --example --delays 0,2,4,8
    phagetiming simulate --example --delays 0,4 --wells 100 --seed 1
    phagetiming window --conditions my_conditions.csv --out windows.csv

A condition is given either with ``--example``, with one option per parameter
(``--kmax 2.5 --t-half 3 ...``), or as a CSV file with one condition per row and the
parameter names as column headers. Results are written as CSV (to standard output by default).
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import asdict, fields

from . import __version__
from .law import clearance_law
from .parameters import EXAMPLE, Condition
from .stochastic import simulate_wells
from .window import window_rule

_FIELDS = [f.name for f in fields(Condition)]


def _conditions(a) -> list[Condition]:
    if a.conditions:
        with open(a.conditions, newline="") as fh:
            return [Condition.from_mapping(r) for r in csv.DictReader(fh)]
    if a.example:
        return [EXAMPLE]
    given = {k: getattr(a, k) for k in _FIELDS}
    missing = [k for k, v in given.items() if v is None]
    if missing:
        sys.exit("missing parameters: " + ", ".join("--" + m.replace("_", "-") for m in missing)
                 + " (or use --example / --conditions FILE)")
    return [Condition.from_mapping(given)]


def _delays(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def _write(rows, out):
    if not rows:
        return
    fh = open(out, "w", newline="") if out else sys.stdout
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if out:
        fh.close()


def main(argv=None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    g = common.add_argument_group("condition")
    g.add_argument("--example", action="store_true", help="use the built-in example condition")
    g.add_argument("--conditions", metavar="CSV", help="CSV file with one condition per row")
    for k in _FIELDS:
        g.add_argument("--" + k.replace("_", "-"), dest=k, type=float, default=None)
    common.add_argument("--tmax", type=float, default=72.0, help="end time in hours (default 72)")
    common.add_argument("--out", help="output CSV file (default: standard output)")

    ap = argparse.ArgumentParser(prog="phagetiming", description="Phage-antibiotic timing models.")
    ap.add_argument("--version", action="version", version=f"phagetiming {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("window", parents=[common], help="dosing window and recommended antibiotic delay")
    p = sub.add_parser("law", parents=[common], help="predicted clearing probability per delay")
    p.add_argument("--delays", type=_delays, required=True, help="comma-separated delays in hours")
    p = sub.add_parser("simulate", parents=[common], help="stochastic simulation of independent wells")
    p.add_argument("--delays", type=_delays, required=True, help="comma-separated delays in hours")
    p.add_argument("--wells", type=int, default=100)
    p.add_argument("--seed", type=int, required=True, help="random seed (required, for reproducibility)")
    p.add_argument("--tau", type=float, default=0.005, help="time step in hours (default 0.005)")
    a = ap.parse_args(argv)

    rows = []
    for i, c in enumerate(_conditions(a)):
        base = dict(condition=i, **asdict(c))
        if a.cmd == "window":
            rows.append(dict(base, **asdict(window_rule(c, T=a.tmax))))
        elif a.cmd == "law":
            rows += [dict(base, **asdict(r)) for r in clearance_law(c, a.delays, T=a.tmax)]
        else:
            for r in simulate_wells(c, a.delays, wells=a.wells, seed=a.seed + i, t_max=a.tmax, tau=a.tau):
                lo, hi = r.interval()
                rows.append(dict(base, delay_h=r.delay_h, wells=r.wells, cleared=r.cleared, fraction=r.fraction,
                                 ci_low=lo, ci_high=hi, seed=a.seed + i))
    _write(rows, a.out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
