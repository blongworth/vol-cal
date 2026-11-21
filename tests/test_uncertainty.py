import numpy as np
import pytest

from vol_cal.uncertainty import combined_type_b, monte_carlo, sensitivity_budget

INP = {
    "m_empty_g": 110.0,
    "m_full_g": 234.6,
    "t_water_c": 21.0,
    "t_air_c": 21.0,
    "p_air_hpa": 1010.0,
    "rh_pct": 45.0,
}


def test_monte_carlo_matches_gum():
    mc = monte_carlo(INP, n=20_000, seed=3)
    assert np.std(mc, ddof=1) == pytest.approx(combined_type_b(INP), rel=0.05)


def test_water_temperature_dominates_default_budget():
    b = sensitivity_budget(INP)
    assert b["input"][0] == "t_water_c"
    # d(rho_w)/dT ~ -0.21 kg m-3 / degC at 21 degC -> ~0.026 mL/degC
    assert b["sensitivity_ml_per_unit"][0] == pytest.approx(0.026, abs=0.002)
    assert b["variance_fraction"].sum() == pytest.approx(1.0)


def test_effect_test_uses_paired_t_for_two_levels():
    import polars as pl

    from vol_cal.uncertainty import effect_test

    rows = []
    for i, d in enumerate([0.004, -0.002, 0.003, -0.001, 0.002]):
        base = 125.0 + i
        rows += [
            {"flask_id": f"F{i}", "replicate": 1, "v20_ml": base},
            {"flask_id": f"F{i}", "replicate": 2, "v20_ml": base + d},
        ]
    rep = pl.DataFrame(rows).with_columns(
        dev_from_flask_mean_ml=pl.col("v20_ml")
        - pl.col("v20_ml").mean().over("flask_id")
    )
    r = effect_test(rep, "replicate", min_group=2)
    assert r["test"] == "paired t"
    from scipy import stats

    assert r["p_value"] == pytest.approx(
        stats.ttest_1samp([0.004, -0.002, 0.003, -0.001, 0.002], 0).pvalue
    )
