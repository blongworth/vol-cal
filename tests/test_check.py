"""`vol-cal check` against the simulated balance."""

import builtins
import os
import sys
import threading
from itertools import cycle
from pathlib import Path

import polars as pl
import pytest

from vol_cal.balance import reference_dry_weights

pytest.importorskip("serial")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from fake_balance import open_port, serve

from vol_cal.cli import main

SHEET = (
    "flask_id,replicate,m_empty_g,m_full_g,notes\n"
    "A-13,1,113.6040,250.0,\n"
    "A-13,2,113.6042,250.0,\n"
    "A-13,3,113.6100,,tare = mean of 3 earlier dry readings\n"
    "A-14,1,115.3746,,\n"
)


def test_reference_skips_noted_rows(tmp_path):
    p = tmp_path / "sheet.csv"
    p.write_text(SHEET)
    ref = reference_dry_weights(p)
    assert ref["A-13"] == pytest.approx(113.6041)
    assert ref["A-14"] == pytest.approx(115.3746)


def test_check_logs_readings_and_offsets(tmp_path, monkeypatch, capsys):
    sheet, out = tmp_path / "sheet.csv", tmp_path / "checks.csv"
    sheet.write_text(SHEET)
    master, slave, port = open_port()
    # A-13 stable, A-14 unstable (skipped), A-15 skipped by the operator
    threading.Thread(
        target=serve,
        args=(master, cycle(["113.6069", "I"]), 0.0, lambda s: None),
        daemon=True,
    ).start()
    answers = iter(["", "", "s"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(answers))
    try:
        argv = ["check", str(out), "--port", port, "--datasheet", str(sheet)]
        assert main([*argv, "--operator", "BL", "--condition", "after oven dry"]) == 0
    finally:
        os.close(slave)
    df = pl.read_csv(out, infer_schema=False)
    assert df["flask_id"].to_list() == ["A-13"]
    assert df["reading_g"][0] == "113.6069"
    assert df["condition"][0] == "after oven dry"
    assert df["balance_id"][0] == "B912345678"
    text = capsys.readouterr().out
    assert "+2.8 mg" in text and "A-14:" in text
