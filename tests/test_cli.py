from pathlib import Path

import polars as pl

from vol_cal.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "data" / "example_input.csv"


def test_compute_example(tmp_path, capsys):
    assert main(["compute", str(EXAMPLE), "-o", str(tmp_path)]) == 0
    fl = pl.read_csv(tmp_path / "example_input_flasks.csv")
    assert fl.height == 20
    assert fl["v20_mean_ml"].is_between(124.5, 125.5).all()
    flagged = fl.filter(~pl.col("qc_pass"))["flask_id"].to_list()
    assert flagged == ["W007"]  # the planted outlier, and only it
    assert (tmp_path / "example_input_replicates.parquet").exists()
    ses = pl.read_csv(tmp_path / "example_input_sessions.csv")
    # the planted thermometer fault, and only it
    assert ses.filter(pl.col("status") == "action")["session"].to_list() == [
        "2026-11-05"
    ]
    assert "out of control" in capsys.readouterr().out


def test_exclude_session(tmp_path, capsys):
    args = [
        "compute",
        str(EXAMPLE),
        "-o",
        str(tmp_path),
        "--exclude-session",
        "2026-11-05",
    ]
    assert main(args) == 0
    ses = pl.read_csv(tmp_path / "example_input_sessions.csv")
    assert "2026-11-05" not in ses["session"].to_list()
    assert (ses["status"] != "action").all()
    rep = pl.read_csv(tmp_path / "example_input_replicates.csv")
    assert rep.filter(pl.col("session_excluded")).height == 10


def test_compute_reports_errors(tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_text("flask_id,replicate,m_empty_g\nF1,1,100\n")
    assert main(["compute", str(bad), "-o", str(tmp_path / "o")]) == 1
    assert "missing required column" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_template_refuses_overwrite(tmp_path):
    p = tmp_path / "t.csv"
    assert main(["template", str(p)]) == 0
    assert main(["template", str(p)]) == 1


def test_template_prefilled(tmp_path):
    p = tmp_path / "t.csv"
    assert (
        main(["template", str(p), "--flasks", "A-01", "A-02", "--replicates", "3"]) == 0
    )
    df = pl.read_csv(p, infer_schema=False)
    assert df.height == 6
    # grouped by round: all flasks for replicate 1 first
    assert df["flask_id"].to_list()[:2] == ["A-01", "A-02"]
    assert df["replicate"].to_list() == ["1", "1", "2", "2", "3", "3"]
