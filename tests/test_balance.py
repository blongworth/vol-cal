import pytest

from vol_cal.balance import (
    BalanceError,
    parse_serial_number,
    parse_weight,
    upsert_reading,
)


@pytest.mark.parametrize(
    "line,value",
    [
        ("S S     125.1234 g\r\n", 125.1234),
        ("S S 98.765 g", 98.765),
        ("S S  -0.002 g", -0.002),
    ],
)
def test_parse_stable(line, value):
    r = parse_weight(line)
    assert r.value == value and r.unit == "g"


def test_parse_keeps_balance_text():
    assert parse_weight("S S    303.5390 g").text == "303.5390"


@pytest.mark.parametrize(
    "line", ["S I", "S +", "S -", "ES", "ET", "EL", "S D 12.3 g", "junk"]
)
def test_parse_rejects(line):
    with pytest.raises(BalanceError):
        parse_weight(line)


def test_serial_number():
    assert parse_serial_number('I4 A "B021002593"\r\n') == "B021002593"


def test_upsert(tmp_path):
    p = tmp_path / "c.csv"
    upsert_reading(p, ("F1", 1), {"m_empty_g": "100.001"})
    upsert_reading(p, ("F2", 1), {"m_empty_g": "101.5"})
    df = upsert_reading(p, ("F1", 1), {"m_full_g": "224.61", "t_water_c": "20.1"})
    row = df.filter(df["flask_id"] == "F1").row(0, named=True)
    assert (row["m_empty_g"], row["m_full_g"], row["t_water_c"]) == (
        "100.001",
        "224.61",
        "20.1",
    )
    assert df.height == 2
