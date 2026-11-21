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
    ANOVA; with exactly two levels a paired t-test on per-flask differences. Deviations within a flask are not strictly independent, so treat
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
        return {"by": by, "p_value": float("nan"), "groups": means, "test": None}
    if len(groups) == 2:
        # Two levels with each flask seen once at each: deviations are mirror
        # images, so ANOVA overstates significance. Use a paired t-test.
        levels = means[by].to_list()
        w = d.group_by("flask_id", by).agg(pl.col("v20_ml").mean())
        w = w.pivot(on=by, index="flask_id", values="v20_ml").drop_nulls()
        if w.height >= 3:
            diff = w[str(levels[1])] - w[str(levels[0])]
            p = float(stats.ttest_1samp(diff.to_numpy(), 0.0).pvalue)
            return {"by": by, "p_value": p, "groups": means, "test": "paired t"}
    p = float(stats.f_oneway(*groups).pvalue)
    return {"by": by, "p_value": p, "groups": means, "test": "one-way ANOVA"}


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


@dataclass
class SessionAnalysis:
    """Result of the flask + session fixed-effects fit.

    ``effects`` has one row per session: offset_ml (relative to the in-control mean),
    se_ml, z = offset/se, and a control status (|z| > 2 warning, > 3 action).
    """

    effects: pl.DataFrame
    s_repeat_ml: float  # within-session repeatability (residual SD)
    dof_repeat: int
    s_session_ml: float  # between-session reproducibility SD (random-effect estimate)
    f_p_value: float  # H0: no session effect
    n_components: int  # >1 means some sessions share no flasks with others
    dropped_sessions: list[str]  # sessions outside the largest connected group


def _components(pairs: list[tuple[str, str]]) -> list[set[str]]:
    """Connected groups of sessions, linked when they share a flask."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for f, s in pairs:
        parent[find("F:" + f)] = find("S:" + s)
    groups: dict[str, set[str]] = {}
    for node in list(parent):
        if node.startswith("S:"):
            groups.setdefault(find(node), set()).add(node[2:])
    return sorted(groups.values(), key=len, reverse=True)


def session_effects(
    replicates: pl.DataFrame,
    session_col: str = "session_key",
    exclude: list[str] | None = None,
) -> SessionAnalysis | None:
    """Estimate per-session offsets from repeat fills of *different* flasks.

    Fits V20 = flask_i + session_j + error by least squares. Each offset is
    "this session relative to the average in-control session": offsets are
    first centred on all sessions, then re-centred on those within 3 SE of
    the median session. It works without a dedicated check flask
    as long as sessions are linked through flasks measured in more than one of
    them; only the largest linked group of sessions is used.

    Returns None when fewer than two linked sessions or no residual dof.
    """
    d = replicates.filter(
        pl.col(session_col).is_not_null() & ~pl.col("flask_id").is_in(exclude or [])
    )
    comps = _components(list(d.select("flask_id", session_col).unique().iter_rows()))
    if not comps or len(comps[0]) < 2:
        return None
    keep = comps[0]
    dropped = sorted(set().union(*comps[1:])) if len(comps) > 1 else []
    d = d.filter(pl.col(session_col).is_in(sorted(keep)))

    flasks = sorted(d["flask_id"].unique().to_list())
    sessions = sorted(d[session_col].unique().to_list())
    fi = {f: i for i, f in enumerate(flasks)}
    si = {s: i for i, s in enumerate(sessions)}
    n, nf, ns = d.height, len(flasks), len(sessions)
    dof = n - nf - (ns - 1)
    if dof <= 0:
        return None

    y = d["v20_ml"].to_numpy()
    x = np.zeros((n, nf + ns - 1))
    for row, (f, s) in enumerate(d.select("flask_id", session_col).iter_rows()):
        x[row, fi[f]] = 1.0
        j = si[s]
        if j < ns - 1:
            x[row, nf + j] = 1.0
        else:  # sum-to-zero coding: last session = -(sum of the others)
            x[row, nf:] = -1.0
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    rss = float(np.sum((y - x @ coef) ** 2))
    sigma2 = rss / dof
    cov = sigma2 * np.linalg.pinv(x.T @ x)

    lmat = np.vstack([np.eye(ns - 1), -np.ones((1, ns - 1))])
    cov_s = cov[nf:, nf:]

    def centred(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # offsets relative to the mean of the sessions in ``mask``
        w = mask / mask.sum()
        a = (np.eye(ns) - np.outer(np.ones(ns), w)) @ lmat
        return a @ coef[nf:], np.sqrt(np.diag(a @ cov_s @ a.T))

    # Centre on all sessions, then re-centre on the in-control ones (within 3 SE
    # of the median session) so one bad session does not drag the others.
    offsets, se = centred(np.ones(ns))
    in_control = np.abs(offsets - np.median(offsets)) <= 3 * se
    if 0 < in_control.sum() < ns:
        offsets, se = centred(in_control.astype(float))

    # F-test against the flask-only model
    rss0 = float(
        d.select(
            ((pl.col("v20_ml") - pl.col("v20_ml").mean().over("flask_id")) ** 2).sum()
        ).item()
    )
    f_stat = ((rss0 - rss) / (ns - 1)) / sigma2 if sigma2 > 0 else np.inf
    p = float(stats.f.sf(f_stat, ns - 1, dof))

    # Method-of-moments between-session SD: spread of offsets beyond their noise
    s_session = float(np.sqrt(max(0.0, np.var(offsets, ddof=1) - np.mean(se**2))))

    counts = d.group_by(session_col).agg(
        n_rows=pl.len(),
        n_flasks=pl.col("flask_id").n_unique(),
        first_utc=pl.col("datetime_utc").min(),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, offsets / se, np.nan)
    effects = (
        pl.DataFrame(
            {
                "session": sessions,
                "offset_ml": offsets,
                "se_ml": se,
                "z": z,
                "status": np.where(
                    np.abs(z) > 3, "action", np.where(np.abs(z) > 2, "warning", "ok")
                ),
            }
        )
        .join(counts.rename({session_col: "session"}), on="session")
        .sort("first_utc", "session", nulls_last=True)
    )
    return SessionAnalysis(
        effects=effects,
        s_repeat_ml=float(np.sqrt(sigma2)),
        dof_repeat=dof,
        s_session_ml=s_session,
        f_p_value=p,
        n_components=len(comps),
        dropped_sessions=dropped,
    )
