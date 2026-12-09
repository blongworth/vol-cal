import polars as pl
import pytest

from vol_cal.io import COLUMNS, ValidationError, read_input, template

GOOD = (
    "flask_id,replicate,session,m_empty_g,m_full_g,t_water_c,t_air_c,p_air_hpa,rh_pct\n"
    "F1,1,A,100.000,224.610,20.0,20.2,1013,50\n"
    ",,,,,,,,\n"
    "F1,2,B,100.001,224.612,20.1,20.2,1013,50\n"
)


def test_template(tmp_path):
    p = template(tmp_path / "t.csv")
    assert pl.read_csv(p).columns == COLUMNS


def test_reads_and_drops_blank_rows(tmp_path):
    p = tmp_path / "in.csv"
    p.write_text(GOOD)
    df, issues = read_input(p)
    assert df.height == 2
    assert df["sheet_row"].to_list() == [2, 4]
    assert issues == []


def test_reports_bad_values_with_sheet_rows(tmp_path):
    p = tmp_path / "in.csv"
    p.write_text(
        GOOD
        + "F2,1,A,100.0,22a.6,20,20,1013,50\n"  # row 5: unparseable
        + "F3,1,A,100.0,224.6,20,20,101.3,50\n"  # row 6: kPa not hPa
        + "F1,2,A,100.0,224.6,20,20,1013,50\n"  # row 7: duplicate
    )
    with pytest.raises(ValidationError) as e:
        read_input(p)
    msg = str(e.value)
    assert "row 5" in msg and "'22a.6'" in msg
    assert "row 6" in msg and "hPa" in msg
    assert "row 7" in msg and "duplicate" in msg


def test_warns_on_temperature_disequilibrium(tmp_path):
    p = tmp_path / "in.csv"
    p.write_text(GOOD.replace("20.0,20.2", "18.5,20.2"))
    _, issues = read_input(p)
    assert any("equilibrated" in i.message and i.row == 2 for i in issues)


def test_missing_column(tmp_path):
    p = tmp_path / "in.csv"
    p.write_text("flask_id,replicate\nF1,1\n")
    with pytest.raises(ValidationError, match="m_empty_g"):
        read_input(p)


def test_warns_without_session_or_datetime(tmp_path):
    p = tmp_path / "in.csv"
    p.write_text(GOOD.replace(",B,", ",,"))
    _, issues = read_input(p)
    assert [i.row for i in issues if "session" in i.message] == [4]


def test_skips_unfilled_template_rows(tmp_path):
    p = tmp_path / "in.csv"
    p.write_text(GOOD + "F2,1,,,,,,,\nF2,2,,,,,,,\n")
    df, issues = read_input(p)
    assert df.height == 2
    assert any("skipped 2 row(s) with no readings" in i.message for i in issues)


def test_skips_tared_rows_not_filled_yet(tmp_path):
    p = tmp_path / "in.csv"
    p.write_text(GOOD + "F2,1,,100.0,,,,,\nF2,2,,100.0,,,,,\n")
    df, issues = read_input(p)
    assert df.height == 2
    assert any("skipped 2 tared row(s) not filled yet" in i.message for i in issues)


def test_partly_filled_row_is_still_an_error(tmp_path):
    p = tmp_path / "in.csv"
    p.write_text(GOOD + "F2,1,C,100.0,224.6,,,,\n")
    with pytest.raises(ValidationError, match="missing t_water_c"):
        read_input(p)


def test_summarize_issues_groups_row_warnings_by_date(tmp_path):
    from vol_cal.io import summarize_issues

    p = tmp_path / "in.csv"
    p.write_text(
        "flask_id,replicate,datetime_utc,m_empty_g,m_full_g,t_water_c,t_air_c,"
        "p_air_hpa,rh_pct,bogus\n"
        "F1,1,2026-11-24T18:00:00Z,100.000,224.610,18.5,20.2,1013,50,\n"
        "F1,2,2026-11-24T18:10:00Z,100.001,224.612,20.1,20.2,1013,50,\n"
        "F2,1,2026-11-24T18:20:00Z,100.000,224.610,18.5,20.2,1013,50,\n"
        "F2,2,2026-11-24T18:30:00Z,100.000,224.610,18.5,20.2,1013,50,\n"
        "F1,3,2026-11-25T18:00:00Z,100.000,224.610,18.5,20.2,1013,50,\n"
    )
    df, issues = read_input(p)
    assert summarize_issues(issues, df) == [
        "WARNING: ignoring unknown column(s): bogus",
        (
            "WARNING: water and air differ by >1.0 degC; flask/water may not be "
            "equilibrated (4 row(s)):"
        ),
        "  2026-11-24: F1 (r1), F2",
        "  2026-11-25: F1",
    ]
