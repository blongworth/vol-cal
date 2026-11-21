"""Compute per-replicate volumes and per-flask summaries with QC."""

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from vol_cal.density import air_density, water_density
from vol_cal.uncertainty import TypeB, combined_type_b, f_test_p, pooled_sd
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
    max_range_ml: float = 0.010  # QC: replicate range limit
    max_expanded_u_ml: float = 0.010  # QC: expanded uncertainty limit
    f_test_alpha: float = 0.01  # ~1 false flag per 100 good flasks
    typeb: TypeB = field(default_factory=TypeB)


def compute_replicates(df: pl.DataFrame, cfg: Config = Config()) -> pl.DataFrame:
    """Add densities, buoyancy factor, V_t and V_20 to each input row."""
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
        dev_from_flask_mean_ml=pl.col("v20_ml")
        - pl.col("v20_ml").mean().over("flask_id")
    )


def summarize_flasks(rep: pl.DataFrame, cfg: Config = Config()) -> pl.DataFrame:
    """Per-flask mean V_20, repeatability, combined/expanded uncertainty and QC."""
    ranges = rep.group_by("flask_id").agg(
        r=pl.col("v20_ml").max() - pl.col("v20_ml").min()
    )
    outliers = ranges.filter(pl.col("r") > cfg.max_range_ml)["flask_id"].to_list()
    s_p, dof_p = pooled_sd(rep, exclude=outliers)
    g = (
        rep.group_by("flask_id", maintain_order=True)
        .agg(
            n=pl.len(),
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
        # Type A: pooled repeatability (more degrees of freedom than one flask)
        s_rep = s_p if np.isfinite(s_p) else (r["sd_ml"] or np.nan)
        u_a = s_rep / np.sqrt(r["n"]) if np.isfinite(s_rep) else np.nan
        u_c = float(np.hypot(u_a, u_b)) if np.isfinite(u_a) else np.nan
        p_f = f_test_p(r["sd_ml"] or np.nan, r["n"], s_p, dof_p)
        flags = []
        if r["n"] < 2:
            flags.append("needs replicate")
        if r["range_ml"] is not None and r["range_ml"] > cfg.max_range_ml:
            flags.append(f"range>{cfg.max_range_ml} mL")
        if np.isfinite(u_c) and cfg.coverage_k * u_c > cfg.max_expanded_u_ml:
            flags.append(f"U>{cfg.max_expanded_u_ml} mL")
        if np.isfinite(p_f) and p_f < cfg.f_test_alpha:
            flags.append("F-test: excess variance")
        rows.append(
            {
                "u_typeA_ml": u_a,
                "u_typeB_ml": u_b,
                "u_combined_ml": u_c,
                "U_expanded_ml": cfg.coverage_k * u_c,
                "coverage_k": cfg.coverage_k,
                "f_test_p_value": p_f,
                "qc_pass": not flags,
                "qc_flags": "; ".join(flags),
            }
        )
    out = pl.concat([g.drop(nominal), pl.DataFrame(rows)], how="horizontal")
    return out.with_columns(
        U_expanded_pct=100 * pl.col("U_expanded_ml") / pl.col("v20_mean_ml"),
        pooled_sd_ml=pl.lit(s_p),
        pooled_dof=pl.lit(dof_p),
        pooled_excludes=pl.lit(", ".join(sorted(outliers))),
    )


def calibrate(
    df: pl.DataFrame, cfg: Config = Config()
) -> tuple[pl.DataFrame, pl.DataFrame]:
    rep = compute_replicates(df, cfg)
    return rep, summarize_flasks(rep, cfg)
