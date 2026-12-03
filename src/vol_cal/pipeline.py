"""Compute per-replicate volumes and per-flask summaries with QC."""

from dataclasses import dataclass, field
from functools import cache

import numpy as np
import polars as pl
from scipy import stats

from vol_cal.density import air_density, water_density
from vol_cal.uncertainty import (
    SessionAnalysis,
    TypeB,
    combined_type_b,
    f_test_p,
    pooled_sd,
    session_effects,
)
from vol_cal.volume import (
    ALPHA_BOROSILICATE,
    RHO_S_DEFAULT,
    buoyancy_factor,
    volume_20,
    volume_tc,
)


@dataclass(frozen=True)
class Config:
    alpha_default: float = ALPHA_BOROSILICATE  # degC-1
    rho_s: float = RHO_S_DEFAULT  # kg m-3
    air_saturated: bool = True
    air_method: str = "cipm2007"
    coverage_k: float = 2.0
    # QC spec: DOE SOP 13 (Dickson et al. 2007) gravimetric calibration is
    # "capable of achieving a reproducibility of better than 0.01 % (1 RSD)".
    # A flask fails if its replicate range exceeds the 95 % critical range for
    # n fills at that SD, or if U = k * u_c exceeds k * 0.01 % of its volume.
    max_rsd_pct: float = 0.01
    # absolute overrides of those two limits, mL (None: use max_rsd_pct)
    max_range_ml: float | None = None
    max_expanded_u_ml: float | None = None
    f_test_alpha: float = 0.01  # ~1 false flag per 100 good flasks
    # Range-failing flasks are left out of pooled statistics only while they
    # are a minority; above this fraction the scatter is the process itself.
    max_outlier_fraction: float = 0.25
    # sessions to drop after investigation (e.g. a known thermometer fault)
    exclude_sessions: tuple[str, ...] = ()
    typeb: TypeB = field(default_factory=TypeB)


def compute_replicates(df: pl.DataFrame, cfg: Config = Config()) -> pl.DataFrame:
    """Add densities, buoyancy factor, V_t and V_20 to each input row."""
    if "session" not in df.columns:
        df = df.with_columns(session=pl.lit(None, dtype=pl.String))
    alpha = df["alpha_per_c"].fill_null(cfg.alpha_default).to_numpy()
    k_bal = (
        (df["check_mass_cert_g"] / df["check_mass_reading_g"]).fill_null(1.0).to_numpy()
    )
    tw = df["t_water_c"].to_numpy()
    rho_w = water_density(tw, air_saturated=cfg.air_saturated)
    rho_a = air_density(
        df["t_air_c"].to_numpy(),
        df["p_air_hpa"].to_numpy(),
        df["rh_pct"].to_numpy(),
        method=cfg.air_method,
    )
    net = (df["m_full_g"] - df["m_empty_g"]).to_numpy()
    v_t = volume_tc(net, rho_w, rho_a, rho_s=cfg.rho_s, k_bal=k_bal)
    v20 = volume_20(v_t, tw, alpha=alpha)
    out = df.with_columns(
        net_mass_g=pl.Series(net),
        k_bal=pl.Series(k_bal),
        alpha_used=pl.Series(alpha),
        rho_w_kgm3=pl.Series(rho_w),
        rho_a_kgm3=pl.Series(rho_a),
        buoyancy_factor=pl.Series(buoyancy_factor(rho_a, cfg.rho_s)),
        v_t_ml=pl.Series(v_t),
        v20_ml=pl.Series(v20),
    )
    return out.with_columns(
        # a session is the `session` label if given, else the UTC date
        session_key=pl.coalesce(
            pl.col("session"), pl.col("datetime_utc").dt.strftime("%Y-%m-%d")
        ),
        dev_from_flask_mean_ml=pl.col("v20_ml")
        - pl.col("v20_ml").mean().over("flask_id"),
    )


def range_outliers(rep: pl.DataFrame, cfg: Config = Config()) -> list[str]:
    """Flasks to leave out of pooled statistics: range failures, if a minority.

    When more than ``cfg.max_outlier_fraction`` of flasks fail the range check
    the scatter is systemic, so nothing is excluded (see widespread_scatter).
    """
    failing = range_failures(rep, cfg)
    n = rep["flask_id"].n_unique()
    return failing if len(failing) <= cfg.max_outlier_fraction * n else []


@cache
def critical_range_factor(n: int, p: float = 0.95) -> float:
    """f(n): the range of n normal values exceeds f(n)*sigma with prob 1-p.

    Studentized range quantile with infinite dof (ISO 5725-6): 2.77 for n=2,
    3.31 for n=3, 3.63 for n=4, 3.86 for n=5.
    """
    return float(stats.studentized_range.ppf(p, n, np.inf)) if n >= 2 else np.nan


def range_limit_ml(v_ml: float, n: int, cfg: Config = Config()) -> float:
    """Largest acceptable replicate range for n fills of a flask of v_ml."""
    if cfg.max_range_ml is not None:
        return cfg.max_range_ml
    return critical_range_factor(n) * cfg.max_rsd_pct / 100 * v_ml


def u_limit_ml(v_ml: float, cfg: Config = Config()) -> float:
    """Largest acceptable expanded uncertainty U for a flask of v_ml."""
    if cfg.max_expanded_u_ml is not None:
        return cfg.max_expanded_u_ml
    return cfg.coverage_k * cfg.max_rsd_pct / 100 * v_ml


def range_failures(rep: pl.DataFrame, cfg: Config = Config()) -> list[str]:
    """Flasks whose replicate range exceeds their limit (see range_limit_ml)."""
    ranges = rep.group_by("flask_id").agg(
        r=pl.col("v20_ml").max() - pl.col("v20_ml").min(),
        v=pl.col("v20_ml").mean(),
        n=pl.len(),
    )
    return sorted(
        r["flask_id"]
        for r in ranges.iter_rows(named=True)
        if r["n"] >= 2 and r["r"] > range_limit_ml(r["v"], r["n"], cfg)
    )


def analyze_sessions(
    rep: pl.DataFrame, cfg: Config = Config()
) -> SessionAnalysis | None:
    """Session offsets from repeat fills of different flasks (see session_effects)."""
    rep = (
        rep.filter(~pl.col("session_excluded"))
        if "session_excluded" in rep.columns
        else rep
    )
    return session_effects(rep, exclude=range_outliers(rep, cfg))


def summarize_flasks(rep: pl.DataFrame, cfg: Config = Config()) -> pl.DataFrame:
    """Per-flask mean V_20, repeatability, combined/expanded uncertainty and QC."""
    outliers = range_outliers(rep, cfg)
    s_p, dof_p = pooled_sd(rep, exclude=outliers)
    sa = session_effects(rep, exclude=outliers)
    bad_sessions = (
        set(sa.effects.filter(pl.col("status") == "action")["session"]) if sa else set()
    )
    g = (
        rep.group_by("flask_id", maintain_order=True)
        .agg(
            n=pl.len(),
            n_sessions=pl.col("session_key").n_unique(),
            sessions=pl.col("session_key").unique().sort(),
            v20_mean_ml=pl.col("v20_ml").mean(),
            sd_ml=pl.col("v20_ml").std(),
            range_ml=pl.col("v20_ml").max() - pl.col("v20_ml").min(),
            first_utc=pl.col("datetime_utc").min(),
            last_utc=pl.col("datetime_utc").max(),
            # nominal conditions for the Type B budget
            m_empty_g=pl.col("m_empty_g").mean(),
            m_full_g=pl.col("m_full_g").mean(),
            t_water_c=pl.col("t_water_c").mean(),
            t_air_c=pl.col("t_air_c").mean(),
            p_air_hpa=pl.col("p_air_hpa").mean(),
            rh_pct=pl.col("rh_pct").mean(),
            alpha=pl.col("alpha_used").mean(),
            k_bal=pl.col("k_bal").mean(),
        )
        .sort("flask_id")
    )
    kw = {"air_saturated": cfg.air_saturated, "air_method": cfg.air_method}
    nominal = [
        "m_empty_g",
        "m_full_g",
        "t_water_c",
        "t_air_c",
        "p_air_hpa",
        "rh_pct",
        "alpha",
        "k_bal",
    ]
    rows = []
    for r in g.iter_rows(named=True):
        inputs = {k: r[k] for k in nominal} | {"rho_s": cfg.rho_s}
        u_b = combined_type_b(inputs, cfg.typeb, **kw)
        # Type A from lab-wide pooled statistics (more dof than one flask).
        # With a session analysis: repeatability averages over all fills,
        # session-to-session reproducibility only over distinct sessions.
        if sa is not None:
            u_rep = sa.s_repeat_ml / np.sqrt(r["n"])
            u_ses = sa.s_session_ml / np.sqrt(max(r["n_sessions"], 1))
        else:
            s_rep = s_p if np.isfinite(s_p) else (r["sd_ml"] or np.nan)
            u_rep = s_rep / np.sqrt(r["n"]) if np.isfinite(s_rep) else np.nan
            u_ses = np.nan
        u_a = float(np.hypot(u_rep, u_ses)) if np.isfinite(u_ses) else u_rep
        u_c = float(np.hypot(u_a, u_b)) if np.isfinite(u_a) else np.nan
        p_f = f_test_p(r["sd_ml"] or np.nan, r["n"], s_p, dof_p)
        r_lim = range_limit_ml(r["v20_mean_ml"], r["n"], cfg)
        u_lim = u_limit_ml(r["v20_mean_ml"], cfg)
        flags = []
        if r["n"] < 2:
            flags.append("needs replicate")
        if r["n"] >= 2 and r["range_ml"] > r_lim:
            flags.append(f"range>{r_lim:.4f} mL")
        if np.isfinite(u_c) and cfg.coverage_k * u_c > u_lim:
            flags.append(f"U>{u_lim:.4f} mL")
        if np.isfinite(p_f) and p_f < cfg.f_test_alpha:
            flags.append("F-test: excess variance")
        rows.append(
            {
                "u_repeat_ml": u_rep,
                "u_session_ml": u_ses,
                "u_typeA_ml": u_a,
                "u_typeB_ml": u_b,
                "u_combined_ml": u_c,
                "U_expanded_ml": cfg.coverage_k * u_c,
                "coverage_k": cfg.coverage_k,
                "f_test_p_value": p_f,
                "range_limit_ml": r_lim if r["n"] >= 2 else None,
                "U_limit_ml": u_lim,
                "qc_pass": not flags,
                "qc_flags": "; ".join(flags),
                # not a QC failure: surfaced for investigation
                "session_notes": "; ".join(
                    f"measured in out-of-control session {x}"
                    for x in r["sessions"]
                    if x in bad_sessions
                ),
            }
        )
    out = pl.concat(
        [g.drop(*nominal, "sessions"), pl.DataFrame(rows)], how="horizontal"
    )
    return out.with_columns(
        U_expanded_pct=100 * pl.col("U_expanded_ml") / pl.col("v20_mean_ml"),
        pooled_sd_ml=pl.lit(s_p),
        pooled_dof=pl.lit(dof_p),
        pooled_excludes=pl.lit(", ".join(outliers)),
        s_repeat_ml=pl.lit(sa.s_repeat_ml if sa else None, dtype=pl.Float64),
        s_session_ml=pl.lit(sa.s_session_ml if sa else None, dtype=pl.Float64),
        session_f_p_value=pl.lit(sa.f_p_value if sa else None, dtype=pl.Float64),
    )


def calibrate(
    df: pl.DataFrame, cfg: Config = Config()
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (replicates, flasks).

    Replicates from ``cfg.exclude_sessions`` stay in the replicate table with
    ``session_excluded = true`` but are left out of every flask statistic.
    """
    rep = compute_replicates(df, cfg)
    excluded = pl.col("session_key").is_in(list(cfg.exclude_sessions)).fill_null(False)
    rep = rep.with_columns(session_excluded=excluded).with_columns(
        dev_from_flask_mean_ml=pl.when(~pl.col("session_excluded")).then(
            pl.col("v20_ml")
            - pl.col("v20_ml")
            .filter(~pl.col("session_excluded"))
            .mean()
            .over("flask_id")
        )
    )
    return rep, summarize_flasks(rep.filter(~pl.col("session_excluded")), cfg)
