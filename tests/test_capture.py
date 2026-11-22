"""End-to-end `vol-cal capture` against the simulated balance on a pty."""

import builtins
import os
import sys
import threading
from itertools import cycle
from pathlib import Path

import polars as pl
import pytest

pytest.importorskip("serial")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from fake_balance import open_port, serve

from vol_cal.cli import main


def _run(monkeypatch, csv, stage, replies, answers):
    master, slave, port = open_port()
    threading.Thread(
        target=serve, args=(master, cycle(replies), 0.0, lambda s: None), daemon=True
    ).start()
    it = iter(answers)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(it))
    try:
        assert main(["capture", str(csv), "--port", port, "--stage", stage]) == 0
    finally:
        os.close(slave)
    assert next(it, None) is None, "not all scripted answers were used"


def test_capture_round_trip(tmp_path, monkeypatch):
    csv = tmp_path / "s.csv"
    # empty: A-02's first reading is unstable (S I) and is retried
    _run(
        monkeypatch,
        csv,
        "empty",
        ["158.4120", "I", "162.0871"],
        ["A-01", "1", "", "A-02", "", "", "A-02", "", "", ""],
    )
    # full: water temperature must be typed for every flask (blank and junk refused)
    _run(
        monkeypatch,
        csv,
        "full",
        ["299.8217", "303.5390"],
        ["21.8", "1027.3", "40",
         "A-01", "1", "21.95", "",
         "A-02", "", "", "x", "22.10", "", ""],
    )  # fmt: skip
    df = pl.read_csv(csv, infer_schema=False)
    assert df["m_empty_g"].to_list() == ["158.4120", "162.0871"]
    assert df["m_full_g"].to_list() == ["299.8217", "303.5390"]
    assert df["t_water_c"].to_list() == ["21.95", "22.10"]
    assert df["balance_id"].to_list() == ["B912345678"] * 2
