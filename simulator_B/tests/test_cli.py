"""Command-line interface."""
import csv
import io
from contextlib import redirect_stdout

import pytest

from phagetiming.cli import main

SMALL = ["--kmax", "2.5", "--t-half", "3", "--dose-xMIC", "3", "--sigma", "2", "--g", "0.9", "--hill", "2",
         "--founders", "5", "--vol-mL", "1", "--B0-per-mL", "1e5", "--moi", "1e-3", "--mu", "1e-7"]


def run(args):
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert main(args) == 0
    return list(csv.DictReader(io.StringIO(buf.getvalue())))


def test_window_example():
    rows = run(["window", "--example"])
    assert len(rows) == 1 and "recommended_delay_h" in rows[0]


def test_law_and_simulate_with_explicit_parameters(tmp_path):
    rows = run(["law", *SMALL, "--delays", "0.5,2", "--tmax", "12"])
    assert [float(r["delay_h"]) for r in rows] == [0.5, 2.0]
    rows = run(["simulate", *SMALL, "--delays", "1", "--wells", "4", "--seed", "3", "--tmax", "2"])
    assert rows[0]["wells"] == "4"


def test_conditions_file(tmp_path):
    f = tmp_path / "c.csv"
    run(["window", *SMALL, "--out", str(f)])
    rows = run(["window", "--conditions", str(f)])
    assert len(rows) == 1


def test_missing_parameter_exits():
    with pytest.raises(SystemExit):
        main(["window", "--kmax", "2"])
