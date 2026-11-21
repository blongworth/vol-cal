"""Uncertainty analysis for gravimetric flask calibration.

Type B (systematic / instrument) components are propagated with GUM
first-order sensitivity coefficients obtained by central differences on the
full calculation chain, and cross-checked by Monte Carlo (GUM Supplement 1).
Type A (repeatability) comes from replicate fills, pooled across flasks.
"""

from dataclasses import asdict, dataclass

import numpy as np
import polars as pl
from scipy import stats

from vol_cal.volume import ALPHA_BOROSILICATE, RHO_S_DEFAULT, v20_from_inputs


@dataclass(frozen=True)
class TypeB:
    """Standard uncertainties (k=1) of each input. Edit to match your lab.

    Defaults assume a 0.001 g readability balance, a calibrated digital
    thermometer in the fill water, and a lab barometer/hygrometer.
    """

    m_empty_g: float = 0.0007  # readability (0.001/sqrt(12)) + linearity, per reading
    m_full_g: float = 0.0007
    k_bal_rel: float = 5e-6  # balance calibration / check weight (relative)
    t_water_c: float = 0.10  # thermometer calibration + water-vs-glass gradient
    t_air_c: float = 0.20
    p_air_hpa: float = 0.5
    rh_pct: float = 5.0
    rho_s: float = 70.0  # kg m-3, density of balance calibration weights
    alpha: float = 1.0e-6  # degC-1, ~10 % of borosilicate value
    rho_w_offset: float = 0.001  # kg m-3, Tanaka formula + DI water purity
    rho_a_rel: float = 2.2e-5  # CIPM-2007 formula (relative)


COMPONENT_LABELS = {
    "m_empty_g": "balance: empty reading",
    "m_full_g": "balance: full reading",
    "k_bal_rel": "balance calibration",
    "t_water_c": "water temperature",
    "t_air_c": "air temperature",
    "p_air_hpa": "air pressure",
    "rh_pct": "relative humidity",
    "rho_s": "density of weights",
    "alpha": "glass expansion coeff.",
    "rho_w_offset": "water density formula",
    "rho_a_rel": "air density formula",
}

# Map uncertainty names to v20_from_inputs argument names.
_ARG = {"k_bal_rel": "k_bal"}


def _point(inputs: dict) -> dict:
    """Fill perturbation hooks so every TypeB component has a nominal value."""
    p = {
        "rho_w_offset": 0.0,
        "rho_a_rel": 0.0,
        "k_bal": 1.0,
        "rho_s": RHO_S_DEFAULT,
        "alpha": ALPHA_BOROSILICATE,
    }
    p.update(inputs)
    return p


def sensitivity_budget(inputs: dict, typeb: TypeB = TypeB(), **kw) -> pl.DataFrame:
    """GUM budget for one set of nominal inputs.

    ``inputs`` holds keyword arguments for :func:`v20_from_inputs`
    (m_empty_g, m_full_g, t_water_c, t_air_c, p_air_hpa, rh_pct, alpha, k_bal, rho_s).
    Returns one row per component with sensitivity c_i [mL per unit] and
    contribution |c_i| u_i [mL].
    """
    x0 = _point(inputs)
    rows = []
    for name, u in asdict(typeb).items():
        arg = _ARG.get(name, name)
        u_abs = u * x0[arg] if name == "k_bal_rel" else u
        h = u_abs if u_abs > 0 else 1e-9
        hi = dict(x0, **{arg: x0[arg] + h})
        lo = dict(x0, **{arg: x0[arg] - h})
        c = (v20_from_inputs(**hi, **kw) - v20_from_inputs(**lo, **kw)) / (2 * h)
        rows.append(
            {
                "component": COMPONENT_LABELS[name],
                "input": name,
                "u_input": u_abs,
                "sensitivity_ml_per_unit": float(c),
                "contribution_ml": abs(float(c)) * u_abs,
            }
        )
    df = pl.DataFrame(rows)
    total = float(np.sqrt((df["contribution_ml"] ** 2).sum()))
    return df.with_columns(
        variance_fraction=pl.col("contribution_ml") ** 2 / total**2
    ).sort("contribution_ml", descending=True)


def combined_type_b(inputs: dict, typeb: TypeB = TypeB(), **kw) -> float:
    """Root-sum-square of Type B contributions [mL]."""
    b = sensitivity_budget(inputs, typeb, **kw)
    return float(np.sqrt((b["contribution_ml"] ** 2).sum()))


def monte_carlo(
    inputs: dict, typeb: TypeB = TypeB(), n: int = 10_000, seed: int = 1, **kw
) -> np.ndarray:
    """Draw ``n`` V_20 values with every Type B input perturbed (normal, k=1)."""
    rng = np.random.default_rng(seed)
    x0 = _point(inputs)
    draws = {}
    for name, u in asdict(typeb).items():
        arg = _ARG.get(name, name)
        u_abs = u * x0[arg] if name == "k_bal_rel" else u
        draws[arg] = x0[arg] + rng.normal(0.0, u_abs, n)
    return v20_from_inputs(**draws, **kw)


def pooled_sd(
    replicates: pl.DataFrame, value: str = "v20_ml", exclude: list[str] | None = None
) -> tuple[float, int]:
    """Pooled within-flask standard deviation and its degrees of freedom.

    ``exclude`` lists flask_ids (e.g. ones failing the range check) left out
    of the pool so a single bad fill does not inflate every flask's Type A.
    """
    g = (
        replicates.filter(~pl.col("flask_id").is_in(exclude or []))
        .group_by("flask_id")
        .agg(n=pl.len(), var=pl.col(value).var())
        .filter(pl.col("n") >= 2)
    )
    dof = int((g["n"] - 1).sum())
    if dof == 0:
        return float("nan"), 0
    ss = float(((g["n"] - 1) * g["var"]).sum())
    return float(np.sqrt(ss / dof)), dof


def f_test_p(s: float, n: int, s_pooled: float, dof_pooled: int) -> float:
    """One-sided p-value that a flask's variance exceeds the pooled variance."""
    if n < 2 or not np.isfinite(s) or dof_pooled == 0 or s_pooled == 0:
        return float("nan")
    return float(stats.f.sf(s**2 / s_pooled**2, n - 1, dof_pooled))


def effect_test(replicates: pl.DataFrame, by: str, min_group: int = 3) -> dict:
    """Screen for a systematic effect (e.g. replicate order, operator).

    Uses deviations from each flask's mean, grouped by ``by``, in a one-way
    ANOVA. Deviations within a flask are not strictly independent, so treat
    the p-value as a screening indicator, not a formal test. Groups with
    fewer than ``min_group`` rows are dropped.
    """
    d = replicates.filter(pl.col(by).is_not_null())
    # drop sparse groups (e.g. replicate 4..n that only the check flask has)
    d = d.filter(pl.len().over(by) >= min_group)
    groups = [g["dev_from_flask_mean_ml"].to_numpy() for _, g in d.group_by(by)]
    groups = [g for g in groups if len(g) > 0]
    means = (
        d.group_by(by)
        .agg(
            n=pl.len(),
            mean_dev_ml=pl.col("dev_from_flask_mean_ml").mean(),
            sd_dev_ml=pl.col("dev_from_flask_mean_ml").std(),
        )
        .sort(by)
    )
    if len(groups) < 2:
        return {"by": by, "p_value": float("nan"), "groups": means}
    p = float(stats.f_oneway(*groups).pvalue)
    return {"by": by, "p_value": p, "groups": means}


def control_chart(replicates: pl.DataFrame, flask_id: str) -> pl.DataFrame:
    """Check-flask control chart table with 2s warning / 3s action limits."""
    d = replicates.filter(pl.col("flask_id") == flask_id).with_row_index("seq", 1)
    mean = d["v20_ml"].mean()
    sd = d["v20_ml"].std()
    return d.select(
        "seq", "replicate", "datetime_utc", "operator", "v20_ml"
    ).with_columns(
        mean_ml=pl.lit(mean),
        sd_ml=pl.lit(sd),
        status=pl.when((pl.col("v20_ml") - mean).abs() > 3 * sd)
        .then(pl.lit("action"))
        .when((pl.col("v20_ml") - mean).abs() > 2 * sd)
        .then(pl.lit("warning"))
        .otherwise(pl.lit("ok")),
    )
