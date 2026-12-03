import polars as pl
import pytest

from vol_cal.pipeline import Config, calibrate
from vol_cal.volume import v20_from_inputs, volume_20, volume_at, volume_tc


def test_volume_hand_worked():
    # 124.610 g net, rho_w 998.2043, rho_a 1.1993 kg/m3, rho_s 8000
    # V = 124.610 * (1 - 1.1993/8000) / (998.2043 - 1.1993) * 1000
    expected = 124.610 * (1 - 1.1993 / 8000) / (998.2043 - 1.1993) * 1000
    assert volume_tc(124.610, 998.2043, 1.1993) == pytest.approx(expected, rel=1e-12)
    assert expected == pytest.approx(124.96559, abs=1e-5)


def test_buoyancy_is_about_0p1_percent():
    no_air = volume_tc(124.61, 998.2043, 0.0)
    with_air = volume_tc(124.61, 998.2043, 1.2)
    exact = (1 - 1.2 / 8000) * 998.2043 / (998.2043 - 1.2) - 1
    assert (with_air / no_air - 1) == pytest.approx(exact, rel=1e-9)
    assert 0.0010 < exact < 0.0011  # ~0.105 %: not negligible


def test_thermal_correction_roundtrip():
    v = volume_20(125.0, 25.0, alpha=1e-5)
    assert v == pytest.approx(125.0 * (1 - 5e-5))
    assert volume_at(v, 25.0, alpha=1e-5) == pytest.approx(125.0, abs=1e-6)


def test_v20_at_reference_conditions():
    v = v20_from_inputs(100.0, 224.61, 20.0, 20.0, 1013.25, 50.0)
    assert v == pytest.approx(
        124.61 * (1 - 1.1993 / 8000) / (998.2043 - 1.1993) * 1000, abs=2e-4
    )


def _frame(full_masses, fid="F1"):
    n = len(full_masses)
    return pl.DataFrame(
        {
            "flask_id": [fid] * n,
            "replicate": list(range(1, n + 1)),
            "datetime_utc": [None] * n,
            "operator": ["X"] * n,
            "m_empty_g": [100.0] * n,
            "m_full_g": full_masses,
            "t_water_c": [20.0] * n,
            "t_air_c": [20.0] * n,
            "p_air_hpa": [1013.25] * n,
            "rh_pct": [50.0] * n,
            "check_mass_cert_g": [None] * n,
            "check_mass_reading_g": [None] * n,
            "alpha_per_c": [None] * n,
        },
        schema_overrides={
            "datetime_utc": pl.Datetime("us", "UTC"),
            "check_mass_cert_g": pl.Float64,
            "check_mass_reading_g": pl.Float64,
            "alpha_per_c": pl.Float64,
        },
    )


def test_qc_flags():
    good = _frame([224.610, 224.612, 224.611], "GOOD")
    more = [_frame([224.610, 224.612, 224.611], f"G{i}") for i in range(3)]
    # range 0.090 mL > 3.31 * 0.01 % * 224.6 mL = 0.074 mL (n=3, SOP 13 spec)
    bad = _frame([224.610, 224.700, 224.611], "BAD")
    single = _frame([224.610], "ONE")
    # BAD is 1 of 6 flasks: a minority, so it is excluded from the pool
    _rep, fl = calibrate(pl.concat([good, *more, bad, single]), Config())
    f = {r["flask_id"]: r for r in fl.iter_rows(named=True)}
    assert f["GOOD"]["qc_pass"]
    assert "range" in f["BAD"]["qc_flags"]
    assert "needs replicate" in f["ONE"]["qc_flags"]
    # BAD excluded from pooled repeatability
    assert fl["pooled_excludes"][0] == "BAD"
    assert fl["pooled_sd_ml"][0] == pytest.approx(0.001 * 1.003, rel=1e-2)


def test_qc_limits_scale_with_volume_and_n():
    from vol_cal.pipeline import range_limit_ml, u_limit_ml

    # SOP 13: 0.01 % RSD -> sigma 0.014 mL at 140 mL
    assert range_limit_ml(140.0, 2) == pytest.approx(2.772 * 0.014, rel=1e-3)
    assert range_limit_ml(140.0, 5) == pytest.approx(3.858 * 0.014, rel=1e-3)
    assert u_limit_ml(140.0) == pytest.approx(0.028)
    cfg = Config(max_range_ml=0.010, max_expanded_u_ml=0.010)
    assert range_limit_ml(140.0, 2, cfg) == u_limit_ml(140.0, cfg) == 0.010


def test_check_weight_scales_mass():
    d = _frame([224.610, 224.611]).with_columns(
        check_mass_cert_g=pl.lit(200.0), check_mass_reading_g=pl.lit(200.002)
    )
    rep, _ = calibrate(d)
    base, _ = calibrate(_frame([224.610, 224.611]))
    assert (rep["v20_ml"] / base["v20_ml"]).to_list() == pytest.approx(
        [200 / 200.002] * 2
    )


def test_widespread_scatter_is_pooled_not_excluded():
    good = _frame([224.610, 224.611], "G1")
    bads = [_frame([224.610, 224.700], f"B{i}") for i in range(3)]
    _, fl = calibrate(pl.concat([good, *bads]), Config())
    # 3 of 4 flasks fail range: too many to call outliers, so pool everything
    assert fl["pooled_excludes"][0] == ""
    assert fl["pooled_sd_ml"][0] > 0.015
