"""End-to-end `vol-cal capture` against the simulated balance and air logger."""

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
import fake_env
from fake_balance import open_port, serve

from vol_cal.cli import main


def _run(monkeypatch, csv, stage, replies, answers, env=None, extra=()):
    """Run capture with scripted keyboard answers; ``env`` = logger readings."""
    master, slave, port = open_port()
    threading.Thread(
        target=serve, args=(master, cycle(replies), 0.0, lambda s: None), daemon=True
    ).start()
    argv = ["capture", str(csv), "--port", port, "--stage", stage, *extra]
    slaves, shown = [slave], []
    if env is not None:
        e_master, e_slave, e_port = open_port()
        threading.Thread(
            target=fake_env.serve,
            args=(e_master, cycle(env), lambda s: None, shown),
            daemon=True,
        ).start()
        argv += ["--env-port", e_port]
        slaves.append(e_slave)
    it = iter(answers)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(it))
    try:
        assert main(argv) == 0
    finally:
        for s in slaves:
            os.close(s)
    assert next(it, None) is None, "not all scripted answers were used"
    return shown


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


def test_capture_reads_air_from_logger(tmp_path, monkeypatch):
    csv = tmp_path / "s.csv"
    shown = _run(
        monkeypatch,
        csv,
        "full",
        ["299.8217", "303.5390"],
        # no T/P prompts: only flask, replicate, water T, Enter
        ["A-01", "1", "21.95", "", "A-02", "", "22.10", "", ""],
        env=["21.83,1027.31", "21.90,1027.20"],
        extra=["--rh-pct", "40"],
    )
    df = pl.read_csv(csv, infer_schema=False)
    assert df["t_air_c"].to_list() == ["21.83", "21.90"]
    assert df["p_air_hpa"].to_list() == ["1027.31", "1027.20"]
    assert df["rh_pct"].to_list() == ["40", "40"]
    assert shown == ["A-01 r1 299.8217 g", "A-02 r1 303.5390 g"]


def test_capture_logger_error_falls_back_to_typing(tmp_path, monkeypatch):
    csv = tmp_path / "s.csv"
    _run(
        monkeypatch,
        csv,
        "full",
        ["299.8217"],
        # logger says not_ready -> T and P typed by hand; RH prompted once
        ["40", "A-01", "1", "21.95", "", "21.7", "1027.0", ""],
        env=["E"],
    )
    row = pl.read_csv(csv, infer_schema=False).row(0, named=True)
    assert (row["t_air_c"], row["p_air_hpa"], row["rh_pct"]) == ("21.7", "1027.0", "40")
    assert row["m_full_g"] == "299.8217"


def test_restart_current_flask(tmp_path, monkeypatch):
    csv = tmp_path / "s.csv"
    _run(
        monkeypatch,
        csv,
        "full",
        ["299.8217"],
        ["21.8", "1027.3", "40",
         "A-01", "1", "21.95", "r",  # restart at "place on pan": nothing weighed
         "22.05", "",  # restarted A-01 rep 1: water T again, then weigh
         ""],
    )  # fmt: skip
    row = pl.read_csv(csv, infer_schema=False).row(0, named=True)
    assert (row["t_water_c"], row["m_full_g"]) == ("22.05", "299.8217")


def test_restart_at_replicate_prompt_reenters_flask(tmp_path, monkeypatch):
    csv = tmp_path / "s.csv"
    _run(
        monkeypatch,
        csv,
        "empty",
        ["158.4120"],
        ["A-0l", "r", "A-01", "x", "1", "", ""],  # typo'd ID; bad replicate refused
    )
    df = pl.read_csv(csv, infer_schema=False)
    assert df["flask_id"].to_list() == ["A-01"]


def test_redo_last_flask_replaces_reading(tmp_path, monkeypatch):
    csv = tmp_path / "s.csv"
    _run(
        monkeypatch,
        csv,
        "empty",
        ["158.4120", "158.4131"],
        ["A-01", "1", "", "r", "", ""],  # weigh, then redo the last flask
    )
    df = pl.read_csv(csv, infer_schema=False)
    assert df.height == 1
    assert df["m_empty_g"][0] == "158.4131"


def test_overwrite_needs_confirmation(tmp_path, monkeypatch):
    csv = tmp_path / "s.csv"
    _run(monkeypatch, csv, "empty", ["158.4120"], ["A-01", "1", "", ""])
    # same flask/replicate again: declined, then accepted
    _run(
        monkeypatch,
        csv,
        "empty",
        ["158.5000"],
        ["A-01", "1", "n", "A-01", "1", "y", "", ""],
    )
    assert pl.read_csv(csv, infer_schema=False)["m_empty_g"][0] == "158.5000"


@pytest.mark.parametrize(("exc", "code"), [(KeyboardInterrupt, 130), (EOFError, 0)])
def test_interrupt_keeps_saved_readings(tmp_path, monkeypatch, capsys, exc, code):
    csv = tmp_path / "s.csv"
    master, slave, port = open_port()
    threading.Thread(
        target=serve,
        args=(master, cycle(["158.4120"]), 0.0, lambda s: None),
        daemon=True,
    ).start()
    answers = iter(["A-01", "1", "", "A-02", "1"])

    def fake_input(prompt=""):
        try:
            return next(answers)
        except StopIteration:
            raise exc from None  # Ctrl-C / Ctrl-D at the "place on pan" prompt

    monkeypatch.setattr(builtins, "input", fake_input)
    try:
        assert main(["capture", str(csv), "--port", port, "--stage", "empty"]) == code
    finally:
        os.close(slave)
    assert "1 reading(s) saved" in capsys.readouterr().out
    df = pl.read_csv(csv, infer_schema=False)
    assert df["flask_id"].to_list() == ["A-01"]
    assert not (tmp_path / "s.csv.tmp").exists()


class _FakeTag:
    """Stands in for vol_cal.ruuvi.RuuviTag (no Bluetooth needed)."""

    provides_rh = True

    def __init__(self, readings):
        self._readings = iter(readings)
        self.closed = False

    def ident(self):
        return "RuuviTag CB:B8:33:4C:88:4F (format 5)"

    def read(self):
        from vol_cal.envsensor import EnvReading, EnvSensorError

        r = next(self._readings)
        if r == "E":
            raise EnvSensorError("only 0 reading(s)")
        t, p, rh = r.split(",")
        return EnvReading(t, p, 30, 30, rh)

    def close(self):
        self.closed = True


def _fake_ruuvi(monkeypatch, readings):
    import vol_cal.ruuvi

    tags = []

    def make(mac, window_s=30.0):
        tags.append(_FakeTag(readings))
        tags[-1].mac = mac
        return tags[-1]

    monkeypatch.setattr(vol_cal.ruuvi, "RuuviTag", make)
    return tags


def test_capture_reads_air_and_rh_from_ruuvi(tmp_path, monkeypatch):
    csv = tmp_path / "s.csv"
    tags = _fake_ruuvi(monkeypatch, ["21.83,1027.31,41.2", "E"])
    _run(
        monkeypatch,
        csv,
        "full",
        ["299.8217", "303.5390"],
        # no T/P/RH session prompts; second flask: tag has no data -> typed
        ["A-01", "1", "21.95", "",
         "A-02", "", "22.10", "", "21.9", "1027.2", "43", ""],
        extra=["--ruuvi", "CB:B8:33:4C:88:4F"],
    )  # fmt: skip
    df = pl.read_csv(csv, infer_schema=False)
    assert df["t_air_c"].to_list() == ["21.83", "21.9"]
    assert df["p_air_hpa"].to_list() == ["1027.31", "1027.2"]
    assert df["rh_pct"].to_list() == ["41.2", "43"]
    assert tags[0].closed


def test_ruuvi_and_env_port_are_exclusive():
    with pytest.raises(SystemExit):
        main(["capture", "x.csv", "--port", "p", "--stage", "full",
              "--env-port", "q", "--ruuvi", "CB:B8:33:4C:88:4F"])  # fmt: skip


def test_ruuvi_rejects_rh_pct(tmp_path):
    argv = ["capture", str(tmp_path / "x.csv"), "--port", "p", "--stage", "full",
            "--ruuvi", "CB:B8:33:4C:88:4F", "--rh-pct", "40"]  # fmt: skip
    assert main(argv) == 2


def test_capture_autodetects_single_ruuvi(tmp_path, monkeypatch):
    monkeypatch.setattr(
        _FakeTag,
        "autodetect",
        lambda self: setattr(self, "mac", "F6:70:E3:89:EC:9F"),
        raising=False,
    )
    csv = tmp_path / "s.csv"
    tags = _fake_ruuvi(monkeypatch, ["21.83,1027.31,41.2"])
    _run(monkeypatch, csv, "full", ["299.8217"], ["A-01", "1", "21.95", "", ""],
         extra=["--ruuvi"])  # fmt: skip
    assert tags[0].mac == "F6:70:E3:89:EC:9F"
    assert pl.read_csv(csv, infer_schema=False)["rh_pct"].to_list() == ["41.2"]
