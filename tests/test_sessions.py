import numpy as np
import polars as pl
import pytest

from vol_cal.pipeline import Config, calibrate
from vol_cal.uncertainty import session_effects


def _rep(design, true_v, offsets, noise=0.0, seed=0):
    """Replicate table with V20 = true flask volume + session offset (+ noise)."""
    rng = np.random.default_rng(seed)
    rows = [
        {
            "flask_id": f,
            "session_key": s,
            "datetime_utc": None,
            "v20_ml": true_v[f] + offsets[s] + rng.normal(0, noise),
        }
        for f, sessions in design.items()
        for s in sessions
    ]
    return pl.DataFrame(
        rows, schema_overrides={"datetime_utc": pl.Datetime("us", "UTC")}
    )


DESIGN = {
    "A": ["d1", "d2", "d3"],
    "B": ["d1", "d2", "d4"],
    "C": ["d2", "d3", "d4"],
    "D": ["d1", "d3", "d4"],
    "E": ["d1", "d2", "d3"],
}
TRUE_V = {"A": 125.01, "B": 124.95, "C": 125.10, "D": 124.88, "E": 125.00}


def test_recovers_offsets_without_check_flask():
    offsets = {"d1": 0.0, "d2": 0.0, "d3": -0.006, "d4": 0.0}
    sa = session_effects(_rep(DESIGN, TRUE_V, offsets, noise=0.0002))
    got = dict(sa.effects.select("session", "offset_ml").iter_rows())
    # centred on in-control sessions: d3 alone carries the shift
    assert got["d3"] == pytest.approx(-0.006, abs=0.0005)
    for s in ("d1", "d2", "d4"):
        assert got[s] == pytest.approx(0.0, abs=0.0005)
    status = dict(sa.effects.select("session", "status").iter_rows())
    assert status["d3"] == "action"
    assert sa.f_p_value < 1e-6
    assert sa.s_repeat_ml == pytest.approx(0.0002, rel=0.6)


def test_no_session_effect():
    offsets = dict.fromkeys(["d1", "d2", "d3", "d4"], 0.0)
    sa = session_effects(_rep(DESIGN, TRUE_V, offsets, noise=0.001, seed=4))
    assert sa.f_p_value > 0.01
    assert (sa.effects["status"] != "action").all()


def test_disconnected_sessions_are_reported():
    design = dict(DESIGN) | {"X": ["e1", "e2"], "Y": ["e1", "e2"]}
    true_v = TRUE_V | {"X": 125.0, "Y": 125.2}
    offsets = dict.fromkeys(["d1", "d2", "d3", "d4", "e1", "e2"], 0.0)
    sa = session_effects(_rep(design, true_v, offsets, noise=0.001))
    assert sa.n_components == 2
    assert sa.dropped_sessions == ["e1", "e2"]
    assert set(sa.effects["session"]) == {"d1", "d2", "d3", "d4"}


def test_single_session_returns_none():
    sa = session_effects(_rep({"A": ["d1", "d1"]}, TRUE_V, {"d1": 0.0}, noise=0.001))
    assert sa is None


def _input(full_by_session):
    """Minimal calibrate() input: one flask per key, readings per session."""
    rows = []
    for (fid, ses), full in full_by_session.items():
        rows.append(
            {
                "flask_id": fid,
                "replicate": int(ses[-1]),
                "session": ses,
                "datetime_utc": None,
                "operator": None,
                "m_empty_g": 100.0,
                "m_full_g": full,
                "t_water_c": 20.0,
                "t_air_c": 20.0,
                "p_air_hpa": 1013.25,
                "rh_pct": 50.0,
                "check_mass_cert_g": None,
                "check_mass_reading_g": None,
                "alpha_per_c": None,
            }
        )
    return pl.DataFrame(
        rows,
        schema_overrides={
            "datetime_utc": pl.Datetime("us", "UTC"),
            "operator": pl.String,
            "check_mass_cert_g": pl.Float64,
            "check_mass_reading_g": pl.Float64,
            "alpha_per_c": pl.Float64,
        },
    )


def test_same_session_replicates_carry_session_uncertainty():
    # F1 measured in 3 sessions, F2 three times in one session: F2's mean is
    # exposed to the whole between-session spread, so its Type A is larger.
    base = {"F1": 224.600, "F2": 224.700, "F3": 224.650}
    shift = {"s1": 0.000, "s2": 0.004, "s3": -0.003}
    data = {}
    for k, ses in enumerate(["s1", "s2", "s3"]):
        data[("F1", ses)] = base["F1"] + shift[ses] + 0.0005 * (k - 1)
        data[("F3", ses)] = base["F3"] + shift[ses] - 0.0004 * (k - 1)
    df = _input(data)
    f2 = (
        _input({("F2", "s1"): 224.700})
        .vstack(_input({("F2", "s2"): 224.7004}).with_columns(session=pl.lit("s1")))
        .vstack(_input({("F2", "s3"): 224.6996}).with_columns(session=pl.lit("s1")))
    )
    _, fl = calibrate(pl.concat([df, f2]), Config())
    f = {r["flask_id"]: r for r in fl.iter_rows(named=True)}
    assert f["F2"]["n_sessions"] == 1 and f["F1"]["n_sessions"] == 3
    assert f["F2"]["u_session_ml"] > f["F1"]["u_session_ml"]
    assert f["F2"]["u_typeA_ml"] > f["F1"]["u_typeA_ml"]
