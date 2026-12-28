import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Winkler flask calibration")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    from vol_cal.density import (
        air_density_cipm2007,
        air_density_jones,
        air_saturation_correction,
        seawater_density_eos80,
        water_density,
        water_density_tanaka,
    )
    from vol_cal.io import ValidationError, read_input, summarize_issues
    from vol_cal.pipeline import Config, analyze_sessions, calibrate
    from vol_cal.uncertainty import (
        TypeB,
        combined_type_b,
        effect_test,
        monte_carlo,
        sensitivity_budget,
    )
    from vol_cal.volume import (
        ALPHA_BOROSILICATE,
        RHO_S_DEFAULT,
        volume_20,
        volume_at,
        volume_tc,
    )

    BLUE, ORANGE, GRAY, RED = "#2a78d6", "#eb6834", "#8a8a85", "#c62828"
    # Winkler O2: Carpenter's (1965) accuracy as quoted by Langdon (2010), %, and
    # the reagent volume (MnCl2 + NaI/NaOH) that displaces sample, mL
    O2_TARGET_PCT = 0.1
    REAGENT_ML = 2.0
    # Altair: chart height (px), and a filled 'x' marker for flagged points
    CHART_H = 380
    X_SHAPE = "M-1,-.6L-.6,-1L0,-.4L.6,-1L1,-.6L.4,0L1,.6L.6,1L0,.4L-.6,1L-1,.6L-.4,0Z"
    return (
        ALPHA_BOROSILICATE,
        BLUE,
        CHART_H,
        Config,
        GRAY,
        O2_TARGET_PCT,
        ORANGE,
        REAGENT_ML,
        RED,
        RHO_S_DEFAULT,
        TypeB,
        ValidationError,
        X_SHAPE,
        air_density_cipm2007,
        air_density_jones,
        air_saturation_correction,
        alt,
        analyze_sessions,
        calibrate,
        combined_type_b,
        effect_test,
        mo,
        monte_carlo,
        np,
        pl,
        read_input,
        seawater_density_eos80,
        sensitivity_budget,
        summarize_issues,
        volume_20,
        volume_at,
        volume_tc,
        water_density,
        water_density_tanaka,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Gravimetric calibration of Winkler oxygen flasks

    Flask volumes for dissolved-oxygen analysis, calibrated by weighing water
    (NIST SOP 14), with a full uncertainty budget, process control without a
    check flask, and the volume's share of the O₂ error.
    """)
    return


@app.cell(hide_code=True)
def _(cfg, csv_path, key, mo):
    if key is None:
        _out = mo.callout(
            mo.md("**No results:** the input file has errors (see section 2)."),
            kind="danger",
        )
    else:
        _r = key["repro"]
        _rows = (
            f"| repeatability, same day ($s_r$) | {_r['s_r_ml']:.4f} mL "
            f"({_r['rsd_r_pct']:.4f} % RSD) |\n"
            f"    | **reproducibility, another day** ($s_R$) | **{_r['s_R_ml']:.4f} mL "
            f"({_r['rsd_R_pct']:.4f} % RSD)** |"
            if _r is not None
            else f"| repeatability, pooled ($s_p$) | {key['s_p_ml']:.4f} mL |\n"
            "    | reproducibility, another day | not estimable: no flask was "
            "measured on two linked days |"
        )
        _findings = [
            (
                f"**Repeat fills limit the result.** Type A is {key['share_a_pct']:.0f} % "
                "of each flask's variance (median), and the fill-to-fill scatter is "
                f"{key['s_p_ml'] / key['u_b_ml']:.1f}× the Type B budget, so filling, "
                "stopper seating and wiping matter more than the instruments "
                "(section 5.6)."
            )
            if key["type_a_dominates"]
            else (
                f"**Instruments limit the result.** Type B is "
                f"{100 - key['share_a_pct']:.0f} % of each flask's variance (median), "
                "mostly water temperature (section 5.5)."
            ),
            (
                f"**Session(s) {', '.join(key['bad_sessions'])} out of control** "
                "(|z| > 3, section 6): find the cause before using these flasks."
            )
            if key["bad_sessions"]
            else "All linked sessions are in control (section 6)."
            if key["sessions_checked"]
            else "Day-to-day control not checked: it needs flasks measured on two "
            "or more days (section 6).",
        ]
        if key["unlinked"]:
            _findings.append(
                f"Session(s) {', '.join(key['unlinked'])} share no flask with other "
                "days, so they are not in the reproducibility estimate."
            )
        if key["excluded"]:
            _findings.append(f"Excluded by the settings: {', '.join(key['excluded'])}.")
        _list = "\n    ".join(f"* {f}" for f in _findings)
        _o2 = key["o2"]
        _of = " of passing flasks" if _o2["passing_only"] else ""
        _d = key["days"]
        _when = (
            f"on {len(_d)} days, {_d[0]} to {_d[-1]}"
            if len(_d) > 1
            else f"on {_d[0]}"
            if _d
            else "(no dates recorded)"
        )
        _out = mo.md(rf"""
    ## Summary

    **{key["n_flasks"]}** flasks were calibrated from **{key["n_fills"]}** fills
    {_when} (`{csv_path.split("/")[-1]}`).

    | | result |
    |---|---|
    | volume V₂₀ | {key["v_min"]:.2f} – {key["v_max"]:.2f} mL |
    | expanded uncertainty U (k=2), median{_of} | **{key["U_ml"]:.4f} mL** ({key["U_rel_pct"]:.4f} %) |
    {_rows}
    | flasks passing QC (DOE SOP 13: {cfg.max_rsd_pct} % RSD) | {key["n_pass"]} of {key["n_flasks"]} |
    | volume's share of the O₂ error budget, worst flask (section 7) | {_o2["share_sd_max"]:.1f}–{_o2["share_k_max"]:.1f} % |

    {_list}
    """)
    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Introduction

    In the Winkler method, the moles of O₂ titrated are divided by the **volume of
    seawater trapped in the flask**. Any error in that volume goes straight into the
    oxygen concentration as a relative error. Langdon (2010), in the GO-SHIP
    manual, quotes Carpenter's (1965) estimate of the method's accuracy, **< 0.1 %**
    (about ±0.3 µmol kg⁻¹), and says the flask volume can be known to
    **±0.003 mL** (0.0024 %) with a 0.001 g balance. Langdon cites
    **DOE SOP 13** (Dickson et al. 2007) for the method, and SOP 13 itself claims
    only a reproducibility "better than 0.01 % (1 relative standard deviation)",
    about 0.014 mL for a 140 mL flask: five times looser. No basis is given for
    ±0.003 mL, and a 0.1 °C water-temperature error alone is worth that much, so
    QC here uses the SOP 13 figure:

    * **range**: the replicate range must be within the 95 % critical range for
      n fills at 0.01 % RSD, $f(n)\,s$ with $f$ = 2.77, 3.31, 3.63, 3.86 for
      n = 2–5 (ISO 5725-6); 0.039 mL for two fills of a 140 mL flask;
    * **U**: the expanded uncertainty must be within $k \times 0.01\,\%$ of the
      volume, 0.028 mL at 140 mL;
    * **F-test**: the flask's replicate SD must not exceed the pooled SD
      (p < 0.01).

    The volume is found by weighing the water the flask holds, following
    **NIST SOP 14** (*Gravimetric calibration of volumetric ware using an electronic
    balance*, NISTIR 7383-2019), "to contain", Option A:

    1. Weigh the clean, dry flask **with its own stopper** → $m_E$
    2. Fill with DI water at room temperature (measure $t_w$), seat the stopper,
       wipe dry, and weigh → $m_F$
    3. Record the air temperature, pressure and RH for the buoyancy correction.
    4. Refill on other days, one fill per flask per day (at least 2, preferably
       3 days). The flask does not need re-drying: the dry mass holds to about
       1 mg from day to day, so $m_E$ is weighed once and a wet flask is simply
       refilled. Re-weigh it dry at the end as a check on the tare.

    Section 2 loads the data and sets the analysis options, section 3 derives the
    volume, section 4 gives the results, and sections 5–7 the uncertainty, the
    process control and the volume's share of the O₂ error. Section 8 covers
    using the volumes in the O₂ calculation.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Data and analysis settings

    The input is one row per fill (CSV; see the README for the columns). On the
    command line, `marimo edit notebooks/calibration_explained.py -- --csv
    path/to/input.csv` sets the default file; pick another below. Validation
    warnings are listed under it.
    """)
    return


@app.cell
def _(mo):
    # `marimo export html notebook.py -- --csv path/to/input.csv` overrides this
    default_csv = mo.cli_args().get("csv") or str(
        mo.notebook_dir().parent / "data" / "example_input.csv"
    )
    csv_browser = mo.ui.file_browser(
        initial_path=mo.notebook_dir().parent / "data",
        value=default_csv,
        filetypes=[".csv"],
        multiple=False,
        restrict_navigation=False,
        label="Input CSV",
    )
    csv_browser
    return csv_browser, default_csv


@app.cell
def _(csv_browser, default_csv):
    # the file picked in the browser, else the default (or --csv)
    csv_path = str(csv_browser.path() or default_csv)
    return (csv_path,)


@app.cell
def _(ValidationError, csv_path, mo, pl, read_input, summarize_issues):
    try:
        raw, issues = read_input(csv_path)
        load_msg = mo.md(
            f"Loaded **{raw.height}** replicate rows, "
            f"**{raw['flask_id'].n_unique()}** flasks."
            + (
                "\n\n**Warnings:**\n\n"
                + "\n".join(
                    f"    - {ln.strip()}" if ln.startswith("  ") else f"- {ln}"
                    for ln in summarize_issues(issues, raw)
                )
                if issues
                else " No validation warnings."
            )
        )
    except ValidationError as e:
        raw = None
        load_msg = mo.callout(
            mo.md(f"**Input errors**\n\n```\n{e}\n```"), kind="danger"
        )
    # a session is the `session` label if given, else the UTC date
    session_expr = pl.coalesce(
        pl.col("session"), pl.col("datetime_utc").dt.strftime("%Y-%m-%d")
    )
    is_synthetic = raw is not None and (raw["balance_id"] == "SYNTHETIC").any()
    # typical flask size in this file, for the illustrative numbers below
    net_nom = (
        float((raw["m_full_g"] - raw["m_empty_g"]).median())
        if raw is not None
        else 124.6
    )
    v_nom = round(net_nom * 1.003, 1)
    mo.vstack(
        [
            load_msg,
            mo.callout(
                "The default file holds **synthetic** data generated by "
                "`scripts/make_example_data.py`, not real measurements. Flask W007 "
                "replicate 2 has a planted outlier (mis-seated stopper), and the "
                "2026-11-05 session a planted thermometer fault.",
                kind="warn",
            )
            if is_synthetic
            else mo.md(""),
        ]
    )
    return net_nom, raw, session_expr, v_nom


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Analysis settings.** Defaults follow NIST and GO-SHIP. Raise u(pressure)
    and u(RH) when they were not measured at the balance (e.g. a nearby weather
    station, an assumed humidity). Excluding a session removes it from every
    result below.
    """)
    return


@app.cell
def _(mo, raw, session_expr):
    air_sat = mo.ui.checkbox(value=True, label="air-saturated water")
    air_method = mo.ui.dropdown(
        ["cipm2007", "jones"], value="cipm2007", label="air density"
    )
    max_rsd = mo.ui.number(
        0.002, 0.05, step=0.001, value=0.01, label="QC spec (% RSD, SOP 13: 0.01)"
    )
    _sessions = (
        sorted(raw.select(session_expr).to_series().drop_nulls().unique())
        if raw is not None
        else []
    )
    _args = mo.cli_args()
    # `-- --exclude "2026-11-21,2026-11-22"` preselects sessions to exclude
    _excl = [x.strip() for x in (_args.get("exclude") or "").split(",") if x.strip()]
    exclude = mo.ui.multiselect(
        _sessions,
        value=[x for x in _excl if x in _sessions],
        label="exclude sessions",
    )
    u_tw = mo.ui.number(
        0.01,
        1.0,
        step=0.01,
        value=float(_args.get("u-t-water", 0.10)),
        label="u(water T), °C",
    )
    u_p = mo.ui.number(
        0.1,
        20.0,
        step=0.1,
        value=float(_args.get("u-p", 0.5)),
        label="u(pressure), hPa",
    )
    u_rh = mo.ui.number(
        1.0,
        30.0,
        step=1.0,
        value=float(_args.get("u-rh", 5.0)),
        label="u(RH), %",
    )
    mo.vstack(
        [
            mo.hstack([air_sat, air_method, max_rsd, exclude], justify="start"),
            mo.hstack([u_tw, u_p, u_rh], justify="start"),
        ]
    )
    return air_method, air_sat, exclude, max_rsd, u_p, u_rh, u_tw


@app.cell
def _(
    Config,
    TypeB,
    air_method,
    air_sat,
    analyze_sessions,
    calibrate,
    exclude,
    max_rsd,
    raw,
    u_p,
    u_rh,
    u_tw,
):
    cfg = Config(
        typeb=TypeB(t_water_c=u_tw.value, p_air_hpa=u_p.value, rh_pct=u_rh.value),
        air_saturated=air_sat.value,
        air_method=air_method.value,
        max_rsd_pct=max_rsd.value,
        exclude_sessions=tuple(exclude.value),
    )
    rep, flasks = calibrate(raw, cfg) if raw is not None else (None, None)
    sa = analyze_sessions(rep, cfg) if rep is not None else None
    return cfg, flasks, rep, sa


@app.cell
def _(O2_TARGET_PCT, cfg, flasks, pl, raw, repro, sa, session_expr):
    # headline numbers, shared by the summary and section 7
    if flasks is None:
        key = None
    else:
        _u_a2 = flasks["u_typeA_ml"] ** 2
        _u_b2 = flasks["u_typeB_ml"] ** 2
        # results to quote: flasks passing QC (all, if none pass yet)
        _ok = flasks.filter(pl.col("qc_pass"))
        _use = _ok if _ok.height else flasks
        # Volume term in one O2 result, standard uncertainty in % of V: the
        # flask's calibration (fixed for that flask) plus the scatter of trapping
        # a sample (new on every fill: s_R, or pooled s_p without session analysis)
        _s_fill = (
            repro["s_R_ml"] if repro is not None else float(flasks["pooled_sd_ml"][0])
        )
        _v = _use["v20_mean_ml"]
        _u_cal = _use["U_expanded_ml"] / cfg.coverage_k
        _u_vol = 100 * (_u_cal**2 + _s_fill**2).sqrt() / _v
        _k, _T = cfg.coverage_k, O2_TARGET_PCT
        o2 = {
            "n": _use.height,
            "passing_only": _ok.height > 0,
            "u_cal_pct": float((100 * _u_cal / _v).median()),
            "s_fill_pct": float((100 * _s_fill / _v).median()),
            "u_med_pct": float(_u_vol.median()),
            "u_max_pct": float(_u_vol.max()),
            # share of the O2 variance, reading the target as an expanded
            # (k=2) accuracy, or as one standard deviation
            "share_k_med": 100 * (_k * float(_u_vol.median()) / _T) ** 2,
            "share_k_max": 100 * (_k * float(_u_vol.max()) / _T) ** 2,
            "share_sd_med": 100 * (float(_u_vol.median()) / _T) ** 2,
            "share_sd_max": 100 * (float(_u_vol.max()) / _T) ** 2,
        }
        # count only the fills used: excluded sessions are listed separately
        _used = raw.filter(
            ~session_expr.is_in(list(cfg.exclude_sessions)).fill_null(False)
        )
        _days = _used.select(session_expr).to_series().drop_nulls().unique().sort()
        key = {
            "n_fills": _used.height,
            "n_flasks": flasks.height,
            "days": _days.to_list(),
            "v_min": float(flasks["v20_mean_ml"].min()),
            "v_max": float(flasks["v20_mean_ml"].max()),
            "U_ml": float(_use["U_expanded_ml"].median()),
            "U_rel_pct": float(_use["U_expanded_pct"].median()),
            "o2": o2,
            "n_pass": int(flasks["qc_pass"].sum()),
            "s_p_ml": float(flasks["pooled_sd_ml"][0]),
            "u_b_ml": float(flasks["u_typeB_ml"].median()),
            "share_a_pct": float((100 * _u_a2 / (_u_a2 + _u_b2)).median()),
            "type_a_dominates": flasks["u_typeA_ml"].median()
            > flasks["u_typeB_ml"].median(),
            "bad_sessions": (
                sa.effects.filter(pl.col("status") == "action")["session"].to_list()
                if sa is not None
                else []
            ),
            "unlinked": sa.dropped_sessions if sa is not None else [],
            "sessions_checked": sa is not None,
            "excluded": list(cfg.exclude_sessions),
            "repro": repro,
        }
    return (key,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Method

    ### 3.1 The measurement equation

    $$
    V_{t} = (m_F - m_E)\; k_\text{bal}\;
            \frac{1 - \rho_a/\rho_s}{\rho_w - \rho_a}
    \qquad\qquad
    V_{20} = V_t\,[1 - \alpha\,(t_w - 20)]
    $$

    | symbol | meaning | source |
    |---|---|---|
    | $m_F - m_E$ | balance readings, full minus empty (g) | balance |
    | $k_\text{bal}$ | check-weight correction, certified / reading (≈ 1) | optional check weight |
    | $\rho_s$ | density of the weights the balance was adjusted with: **8000 kg m⁻³** (conventional mass) | NIST SOP 2 |
    | $\rho_w(t_w)$ | density of the water at its measured temperature | Tanaka 2001 |
    | $\rho_a$ | density of the moist air (t, p, RH) | CIPM-2007 |
    | $\alpha$ | cubical expansion of the glass, **1.0×10⁻⁵ °C⁻¹** for borosilicate | NIST SOP 14/16 |

    The balance reads in *conventional mass*: what a stainless steel weight of the
    same reading would weigh in air of 1.2 kg m⁻³. The factor
    $(1-\rho_a/\rho_s)/(\rho_w-\rho_a)$ converts that reading into the true volume
    of water. It accounts for air pushing up on the water (large, because water is
    light) and on the steel reference weights (small, because steel is dense).
    """)
    return


@app.cell(hide_code=True)
def _(air_saturation_correction, mo, v_nom, water_density_tanaka):
    _drho = (water_density_tanaka(20.05) - water_density_tanaka(19.95)) / 0.1
    mo.md(rf"""
    ### 3.2 Water density

    Tanaka et al. (2001), the formula NIST GLP 10 specifies, for air-free water:

    $$\rho_w = a_5\left[1 - \frac{{(t+a_1)^2\,(t+a_2)}}{{a_3\,(t+a_4)}}\right]$$

    with $a_1=-3.983035$ °C, $a_2=301.797$ °C, $a_3=522528.9$ °C²,
    $a_4=69.34881$ °C, $a_5=999.974950$ kg m⁻³. Check value at 20 °C: **998.2067**
    (computed: {water_density_tanaka(20.0):.4f}).

    DI water that has stood open in the lab is air-saturated, which lowers its
    density by $(-4.612 + 0.106\,t)\times10^{{-3}}$ kg m⁻³
    ({air_saturation_correction(20.0) * 1000:.2f} g m⁻³ at 20 °C, i.e. 2.5 ppm).
    This is tiny, but it is applied by default.

    **Why water temperature matters most:** at 20 °C,
    dρ_w/dt = {_drho:.3f} kg m⁻³ °C⁻¹, which is {-_drho / 998.2 * 1e6:.0f} ppm per °C, or
    **{-_drho / 998.2 * v_nom:.4f} mL per °C** on a {v_nom:.0f} mL flask. Reading the water
    temperature 0.1 °C wrong costs about {-_drho / 998.2 * v_nom * 0.1:.4f} mL, close to Langdon's whole
    ±0.003 mL. Use a calibrated thermometer with 0.01 °C resolution in the fill
    water, and let the water and flasks equilibrate to room temperature.
    """)
    return


@app.cell
def _(
    BLUE,
    CHART_H,
    GRAY,
    ORANGE,
    alt,
    np,
    pl,
    water_density,
    water_density_tanaka,
):
    _t = np.linspace(15, 30, 151)
    _kinds = ["air-free", "air-saturated"]
    _d = pl.concat(
        [
            pl.DataFrame(
                {"t": _t, "rho": water_density_tanaka(_t), "water": _kinds[0]}
            ),
            pl.DataFrame(
                {
                    "t": _t,
                    "rho": water_density(_t, air_saturated=True),
                    "water": _kinds[1],
                }
            ),
        ]
    )
    # hover anywhere: rule + tooltip at the nearest temperature
    _hover = alt.selection_point(
        fields=["t"], on="pointerover", nearest=True, empty=False
    )
    _base = alt.Chart(_d).encode(
        x=alt.X(
            "t:Q", title="Water temperature (°C)", scale=alt.Scale(zero=False)
        ),
        y=alt.Y("rho:Q", title="ρ_w (kg m⁻³)", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "water:N",
            scale=alt.Scale(domain=_kinds, range=[BLUE, ORANGE]),
            legend=alt.Legend(title=None, orient="bottom-left"),
        ),
    )
    _lines = _base.mark_line(strokeWidth=2).encode(
        strokeDash=alt.StrokeDash(
            "water:N",
            scale=alt.Scale(domain=_kinds, range=[[1, 0], [6, 4]]),
            legend=None,
        )
    )
    _pts = (
        _base.mark_circle(size=50)
        .encode(
            opacity=alt.condition(_hover, alt.value(1), alt.value(0)),
            tooltip=[
                alt.Tooltip("water:N"),
                alt.Tooltip("t:Q", title="°C", format=".1f"),
                alt.Tooltip("rho:Q", title="kg m⁻³", format=".3f"),
            ],
        )
        .add_params(_hover)
    )
    _rule = (
        alt.Chart(_d)
        .mark_rule(color=GRAY)
        .encode(x="t:Q")
        .transform_filter(_hover)
    )
    (
        alt.layer(_lines, _pts, _rule)
        .properties(
            width="container",
            height=CHART_H,
            title="Water density (Tanaka 2001)",
        )
        .configure_view(stroke=None)
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.3 Air density

    NIST SOP 2 prefers the **CIPM-2007** equation (Option B), which uses
    temperature, pressure, RH and CO₂ (420 ppm assumed). The simpler Jones (1978)
    form (Option A) is kept as a cross-check. The two agree to about 1×10⁻⁴ kg m⁻³,
    which is negligible here: an error of 0.01 kg m⁻³ in ρ_a changes V by only
    about 0.001 mL. Air density over a sensible range of lab conditions:
    """)
    return


@app.cell
def _(air_density_cipm2007, air_density_jones, pl):
    _cond = pl.DataFrame(
        {
            "t_air_c": [18.0, 20.0, 22.0, 20.0, 20.0],
            "p_air_hpa": [1013.25, 1013.25, 1013.25, 990.0, 1013.25],
            "rh_pct": [50.0, 50.0, 50.0, 50.0, 10.0],
        }
    )
    _cond = _cond.with_columns(
        cipm2007_kgm3=pl.Series(
            air_density_cipm2007(_cond["t_air_c"], _cond["p_air_hpa"], _cond["rh_pct"])
        ).round(5),
        jones_kgm3=pl.Series(
            air_density_jones(_cond["t_air_c"], _cond["p_air_hpa"], _cond["rh_pct"])
        ).round(5),
    )
    _cond
    return


@app.cell(hide_code=True)
def _(RHO_S_DEFAULT, mo, net_nom, volume_tc, water_density):
    _rho_w = float(water_density(20.0))
    _rho_a = 1.2
    _net = round(net_nom, 1)
    _v_true = float(volume_tc(_net, _rho_w, _rho_a))
    _v_nobuoy = _net / _rho_w * 1000
    _v_naive = _net / 1.0
    mo.md(rf"""
    ### 3.4 Size of the buoyancy correction

    Using {_net} g of water at 20 °C and ρ_a = 1.2 kg m⁻³:

    | approach | V (mL) | error (mL) |
    |---|---|---|
    | NIST SOP 14 (with buoyancy) | {_v_true:.4f} | — |
    | water density only, no air buoyancy | {_v_nobuoy:.4f} | {_v_nobuoy - _v_true:+.4f} |
    | "1 g = 1 mL" | {_v_naive:.4f} | {_v_naive - _v_true:+.4f} |

    Air buoyancy alone is $\rho_a(1/\rho_w - 1/\rho_s)$ ≈ **0.105 %**, roughly
    **{_v_true - _v_nobuoy:.3f} mL**. That is about as large as the whole 0.1 %
    O₂ accuracy target. The steel weights' density ρ_s = {RHO_S_DEFAULT:.0f} kg m⁻³
    is defined for conventional mass, so it carries no real uncertainty when the
    balance has been adjusted with stainless steel weights.
    """)
    return


@app.cell(hide_code=True)
def _(ALPHA_BOROSILICATE, mo, v_nom, volume_20, volume_at):
    mo.md(rf"""
    ### 3.5 Thermal expansion of the glass → V₂₀

    The flask holds slightly more when it is warm. Volumes are reported at 20 °C
    with $V_{{20}} = V_t[1-\alpha(t_w-20)]$, using α = {ALPHA_BOROSILICATE:.1e} °C⁻¹
    (borosilicate). On {v_nom:.0f} mL this is
    **{v_nom - float(volume_20(v_nom, 21.0)):.5f} mL per °C**. That is small, but it
    adds up: a sample pickled at 5 °C sits in a flask
    {v_nom - float(volume_at(v_nom, 5.0)):.4f} mL smaller than at 20 °C.

    > **Langdon (2010) typo.** §8.2 gives α(Pyrex) = 9.75×10⁻⁶ K⁻¹, but Eqns 6 and
    > 10 print 9.75×10⁻⁵. The 10⁻⁵ value is 10× too large for borosilicate; use
    > ~1×10⁻⁵. Soda-lime glass would be 2.5×10⁻⁵; set `alpha_per_c` in the input
    > sheet for any flask that is not borosilicate.

    **Using the result in the O₂ calculation** (Langdon Eqn 10):

    $$m_\text{{sample}} = \{{V_{{20}}[1 + \alpha(t_s - 20)] - 2\ \text{{mL}}\}}\;\rho_{{sw}}(t_s, S)$$

    where $t_s$ is the sample temperature at pickling and 2 mL is the volume of
    reagents displaced. `vol_cal.volume.volume_at(v20, t_s)` gives the first term.
    Section 8 shows how an error in $t_s$ carries into the O₂ result.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Results

    ### 4.1 Flask volumes

    This is the table written to `*_flasks.csv` (import it into Google Sheets as
    the results tab). `range_limit_ml` and `U_limit_ml` are each flask's QC
    limits at the SOP 13 spec (section 1). Flagged flasks should be re-dried and
    re-measured.
    """)
    return


@app.cell
def _(flasks, mo, pl):
    (
        flasks.select(
            "flask_id",
            "n",
            "n_sessions",
            pl.col("v20_mean_ml").round(4),
            pl.col("sd_ml").round(4),
            pl.col("range_ml").round(4),
            pl.col("range_limit_ml").round(4),
            pl.col("u_repeat_ml").round(4),
            pl.col("u_session_ml").round(4),
            pl.col("u_typeA_ml").round(4),
            pl.col("u_typeB_ml").round(4),
            pl.col("U_expanded_ml").round(4),
            pl.col("U_expanded_pct").round(4),
            pl.col("U_limit_ml").round(4),
            "qc_flags",
            "session_notes",
        )
        if flasks is not None
        else mo.md("")
    )
    return


@app.cell(hide_code=True)
def _(mo, rep):
    _r = rep.row(0, named=True)
    mo.md(rf"""
    ### 4.2 Worked example: {_r["flask_id"]}, replicate {_r["replicate"]}

    | step | value |
    |---|---|
    | net mass $m_F - m_E$ | {_r["m_full_g"]:.3f} − {_r["m_empty_g"]:.3f} = **{_r["net_mass_g"]:.3f} g** |
    | $k_\text{{bal}}$ | {_r["k_bal"]:.7f} |
    | $\rho_w$ at {_r["t_water_c"]} °C | {_r["rho_w_kgm3"]:.4f} kg m⁻³ |
    | $\rho_a$ at {_r["t_air_c"]} °C, {_r["p_air_hpa"]} hPa, {_r["rh_pct"]:.0f} % | {_r["rho_a_kgm3"]:.5f} kg m⁻³ |
    | buoyancy factor $1-\rho_a/\rho_s$ | {_r["buoyancy_factor"]:.7f} |
    | $V_t$ = net·k·factor/(ρ_w−ρ_a)·1000 | {_r["v_t_ml"]:.4f} mL |
    | $V_{{20}}$ = $V_t$[1 − α({_r["t_water_c"]} − 20)] | **{_r["v20_ml"]:.4f} mL** |
    """) if rep is not None and rep.height else mo.md("")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Uncertainty

    ### 5.1 Type A and Type B

    The uncertainty has two kinds of component:

    * **Type A (random)** comes from repeat fills. It has two parts, both
      estimated from all flasks together (section 6), because each flask has
      only 2–3 replicates:
        * **repeatability** $s_r$: fill-to-fill scatter within a session (how the
          stopper seats, bubbles, drying, wiping, balance repeatability);
        * **between-session SD** $s_s$: day-to-day shifts that hit every flask
          measured that day (thermometer, balance, water batch).

      Together they give the **reproducibility** $s_R = \sqrt{s_r^2 + s_s^2}$:
      the scatter expected when the same flask is calibrated again on another
      day (section 6).

      For a flask with $n$ fills spread over $k$ distinct sessions,
      $u_A^2 = s_r^2/n + s_s^2/k$. This is why replicates belong on
      **different days**: three fills in one session average down $s_r$ but not
      $s_s$. Flasks that fail the range check are left out of these lab-wide
      estimates, so one bad fill does not inflate everyone's uncertainty.
    * **Type B (systematic)** covers instrument calibration and the formulas
      themselves. Each input's standard uncertainty $u(x_i)$ is propagated through
      the full calculation with numerically evaluated sensitivity coefficients
      $c_i = \partial V_{20}/\partial x_i$ (GUM): $u_B^2 = \sum (c_i u(x_i))^2$.
      Edit `vol_cal.uncertainty.TypeB` to match your thermometer and balance
      certificates.

    $u_c = \sqrt{u_A^2 + u_B^2}$ and $U = 2u_c$ (about 95 %). This is slightly
    conservative: the random part of the temperature and balance errors is also
    seen in Type A.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.2 Repeatability

    The pooled repeatability $s_p$ is the scatter of each fill about its own
    flask's mean, pooled over all flasks. When replicates are on different days,
    it mixes fill-to-fill scatter with day-to-day shifts; section 6 separates the
    two.

    Each flask's variance is compared with the pooled variance by an F-test,
    as NIST SOP 14 does for its duplicate runs. A small p-value means that flask
    scatters more than the others, which points to a chipped ground joint, a
    stopper that does not seat consistently, or a handling error.
    """)
    return


@app.cell
def _(CHART_H, GRAY, X_SHAPE, alt, flasks, mo, pl, rep):
    _s_p = flasks["pooled_sd_ml"][0]
    _dof = flasks["pooled_dof"][0]
    _fl = flasks.select("flask_id", "qc_pass")
    _d = rep.join(_fl, on="flask_id").with_columns(
        date=pl.col("session_key").fill_null("no date")
    )
    # one discrete colour per date, cycling through six hues in date order, so
    # each date differs from the five dates either side of it (a box's fills
    # span neighbouring dates)
    _palette = [
        "#257de0",
        "#f47230",
        "#00b894",
        "#f2a600",
        "#ee7fac",
        "#008a17",
    ]
    _dates = sorted(_d["date"].unique())
    _label = {_x: _x[5:] if _x[:4].isdigit() else _x for _x in _dates}
    if len(set(_label.values())) < len(_label):  # same mm-dd in two years
        _label = {_x: _x for _x in _dates}
    _labels = [_label[_x] for _x in _dates]
    _qc = ["flask passes QC", "flask flagged"]
    _d = _d.select(
        "flask_id",
        "replicate",
        "operator",
        "date",
        pl.col("date").replace_strict(_label).alias("fill date"),
        pl.when(pl.col("qc_pass"))
        .then(pl.lit(_qc[0]))
        .otherwise(pl.lit(_qc[1]))
        .alias("qc"),
        pl.col("dev_from_flask_mean_ml").round(4).alias("dev"),
    )
    _pts = (
        alt.Chart(_d)
        .mark_point(
            filled=True, size=80, opacity=1, stroke="white", strokeWidth=1
        )
        .encode(
            x=alt.X(
                "flask_id:N", title=None, axis=alt.Axis(labelOverlap=True)
            ),
            y=alt.Y("dev:Q", title="V₂₀ − flask mean (mL)"),
            color=alt.Color(
                "fill date:N",
                scale=alt.Scale(
                    domain=_labels,
                    range=[
                        _palette[_i % len(_palette)]
                        for _i in range(len(_labels))
                    ],
                ),
                legend=alt.Legend(orient="bottom", columns=10),
            ),
            # shape key: circle = flask passes QC, x = flask flagged
            shape=alt.Shape(
                "qc:N",
                scale=alt.Scale(domain=_qc, range=["circle", X_SHAPE]),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("flask_id:N", title="flask"),
                alt.Tooltip("replicate:Q", title="rep"),
                alt.Tooltip("operator:N"),
                alt.Tooltip("date:N"),
                alt.Tooltip("dev:Q", title="mL", format="+.4f"),
            ],
        )
    )
    _lims = (
        alt.Chart(pl.DataFrame({"y": [-2 * _s_p, 2 * _s_p]}))
        .mark_rule(color=GRAY, strokeDash=[2, 3])
        .encode(y="y:Q")
    )
    _fig = (
        alt.layer(_lims, _pts)
        .properties(
            width="container",
            height=CHART_H,
            title="Replicate deviation from each flask's mean (dotted: ±2 s_p)",
        )
        .configure_view(stroke=None)
    )
    _v = rep["v20_ml"].mean()
    mo.vstack(
        [
            mo.md(
                f"Pooled repeatability **s_p = {_s_p:.4f} mL** "
                f"({100 * _s_p / _v:.4f} % RSD; {_dof} degrees of freedom; "
                f"excluded from the pool: {flasks['pooled_excludes'][0] or 'none'})."
            ),
            _fig,
        ]
    )
    return


@app.cell
def _(budget, flasks, np, pl, rep):
    # Within-flask deviations (works for any number of replicates per flask).
    # Each fill is compared with its own flask's mean, so flask-to-flask volume
    # differences drop out and only fill-to-fill variation remains.
    _excl = [x for x in flasks["pooled_excludes"][0].split(", ") if x]
    _k = float((rep["v20_ml"] / rep["net_mass_g"]).median())  # g -> mL-equivalent
    fill_dev = (
        rep.filter(~pl.col("flask_id").is_in(_excl) & ~pl.col("session_excluded"))
        .filter(pl.len().over("flask_id") >= 2)
        .with_columns(
            raw_ml=pl.col("net_mass_g") * _k,
        )
        .with_columns(
            d_tw=pl.col("t_water_c") - pl.col("t_water_c").mean().over("flask_id"),
            d_raw=pl.col("raw_ml") - pl.col("raw_ml").mean().over("flask_id"),
            d_v20=pl.col("v20_ml") - pl.col("v20_ml").mean().over("flask_id"),
        )
    )
    _dof = int(
        fill_dev.group_by("flask_id").len().select((pl.col("len") - 1).sum()).item()
    )
    c_t = float(
        budget.filter(pl.col("input") == "t_water_c")["sensitivity_ml_per_unit"][0]
    )

    def _slope(y, x):
        # regression through the origin on within-flask deviations
        _x, _y = fill_dev[x].to_numpy(), fill_dev[y].to_numpy()
        _b = float(_x @ _y / (_x @ _x)) if (_x @ _x) > 0 else float("nan")
        _rss = float(((_y - _b * _x) ** 2).sum())
        _se = (
            float(np.sqrt(_rss / max(_dof - 1, 1) / (_x @ _x)))
            if (_x @ _x) > 0
            else float("nan")
        )
        return _b, _se

    sd_raw = (
        float(np.sqrt((fill_dev["d_raw"] ** 2).sum() / _dof)) if _dof else float("nan")
    )
    sd_cor = (
        float(np.sqrt((fill_dev["d_v20"] ** 2).sum() / _dof)) if _dof else float("nan")
    )
    slope_raw = _slope("d_raw", "d_tw")
    slope_cor = _slope("d_v20", "d_tw")
    fill_dof = _dof
    return c_t, fill_dev, fill_dof, sd_cor, sd_raw, slope_cor, slope_raw


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.3 Filling vs temperature measurement

    How much of the fill-to-fill scatter comes from **filling** (meniscus,
    stopper seating, bubbles, wiping) and how much from **water-temperature
    measurement**? Each fill is compared with the mean of its own flask.
    """)
    return


@app.cell
def _(
    BLUE,
    CHART_H,
    GRAY,
    ORANGE,
    alt,
    c_t,
    fill_dev,
    fill_dof,
    mo,
    np,
    pl,
    sd_cor,
    sd_raw,
    slope_cor,
    slope_raw,
):
    if fill_dof < 3:
        _out = mo.md(
            "Not enough replicates to separate filling from temperature effects."
        )
    else:
        _removed = 1 - sd_cor**2 / sd_raw**2
        _t_needed = sd_cor / c_t
        _rows = [
            {
                "temperature error SD (°C)": _u,
                "V₂₀ error per fill (mL)": round(c_t * _u, 4),
                "share of remaining scatter": f"{min((c_t * _u) ** 2 / sd_cor**2, 1):.0%}",
            }
            for _u in (0.02, 0.05, 0.1, 0.2, 0.3)
        ]
        _tbl = pl.DataFrame(_rows)
        _share_01 = min((c_t * 0.1) ** 2 / sd_cor**2, 1)
        # can't tell 0 from c_t at ~3 SE: the slope test is not decisive
        _weak = slope_cor[1] > c_t / 3
        _trend = abs(slope_cor[0]) > 2 * slope_cor[1]
        _verdict = (
            "the rest is filling and handling"
            if _share_01 < 0.5
            else "temperature measurement could explain much of the scatter, so "
            "check the thermometer and where/when the water temperature is read"
        )
        _trend_note = (
            "* **The corrected volumes still trend with the recorded temperature**, "
            "so some temperature readings do not reflect the water in the flask "
            "(thermometer fault, or water warming/cooling between reading and "
            "stoppering). Compare with the session offsets in section 6."
            if _trend
            else ""
        )

        _x = np.linspace(fill_dev["d_tw"].min(), fill_dev["d_tw"].max(), 2)
        _n_raw = "raw net mass (mL-equiv.)"
        _n_cor = "V₂₀ after temperature correction"
        _n_phys = f"water density physics ({-c_t:.3f} mL/°C)"
        # fitted within-flask slopes (regression through the origin, as above)
        _n_fr = f"fit, raw ({slope_raw[0]:+.4f} ± {slope_raw[1]:.4f} mL/°C)"
        _n_fc = (
            f"fit, corrected ({slope_cor[0]:+.4f} ± {slope_cor[1]:.4f} mL/°C)"
        )
        _color = alt.Color(
            "series:N",
            scale=alt.Scale(
                domain=[_n_raw, _n_cor, _n_phys, _n_fr, _n_fc],
                range=[ORANGE, BLUE, GRAY, ORANGE, BLUE],
            ),
            legend=alt.Legend(
                title=None,
                orient="bottom-left",
                fillColor="rgba(255,255,255,0.7)",
                labelLimit=0,
            ),
        )
        _pts = pl.concat(
            [
                fill_dev.select(
                    "flask_id",
                    "replicate",
                    pl.col("d_tw").alias("x"),
                    pl.col(_c).alias("y"),
                    pl.lit(_n).alias("series"),
                )
                for _c, _n in [("d_raw", _n_raw), ("d_v20", _n_cor)]
            ]
        )
        _lines = pl.DataFrame(
            {
                "x": np.tile(_x, 3),
                "y": np.concatenate(
                    [-c_t * _x, slope_raw[0] * _x, slope_cor[0] * _x]
                ),
                "series": np.repeat([_n_phys, _n_fr, _n_fc], 2),
            }
        )
        _xe = alt.X("x:Q", title="water temperature − flask mean (°C)")
        _ye = alt.Y("y:Q", title="deviation from flask mean (mL)")
        _tip = [
            alt.Tooltip("flask_id:N", title="flask"),
            alt.Tooltip("replicate:Q", title="rep"),
            alt.Tooltip("x:Q", title="ΔT °C", format="+.2f"),
            alt.Tooltip("y:Q", title="mL", format="+.4f"),
            alt.Tooltip("series:N"),
        ]
        _pb = alt.Chart(_pts).encode(x=_xe, y=_ye, color=_color, tooltip=_tip)
        _fig = (
            alt.layer(
                _pb.transform_filter(alt.datum.series == _n_raw).mark_point(
                    filled=False, size=80, strokeWidth=1.5
                ),
                _pb.transform_filter(alt.datum.series == _n_cor).mark_circle(
                    size=80, opacity=1
                ),
                alt.Chart(_lines)
                .mark_line()
                .encode(
                    x="x:Q",
                    y="y:Q",
                    color=_color,
                    strokeDash=alt.StrokeDash(
                        "series:N",
                        scale=alt.Scale(
                            domain=[_n_phys, _n_fr, _n_fc],
                            range=[[6, 4], [1, 0], [1, 0]],
                        ),
                        legend=None,
                    ),
                    strokeWidth=alt.StrokeWidth(
                        "series:N",
                        scale=alt.Scale(
                            domain=[_n_phys, _n_fr, _n_fc], range=[1.5, 2, 2]
                        ),
                        legend=None,
                    ),
                ),
            )
            .properties(
                width="container",
                height=CHART_H,
                title="Fill-to-fill deviations vs water-temperature deviation "
                "(within flask)",
            )
            .configure_view(stroke=None)
        )
        _out = mo.vstack(
            [
                mo.md(rf"""
    Within-flask deviations, {fill_dof} degrees of freedom:

    | | SD per fill | share of raw variance |
    |---|---|---|
    | raw net mass, no temperature correction | {sd_raw:.4f} mL | 100 % |
    | removed by correcting for real water-temperature changes | — | **{_removed:.0%}** |
    | remaining after correction (Type A repeatability) | {sd_cor:.4f} mL | {1 - _removed:.0%} |

    **Are the temperature readings right?** If the recorded water temperatures
    are real, raw mass should fall with temperature at the water-density rate,
    {-c_t:.4f} mL/°C (dashed line), and the corrected V₂₀ should show no
    trend. Fitted within-flask slopes:

    * raw net mass vs water T: **{slope_raw[0]:+.4f} ± {slope_raw[1]:.4f} mL/°C**
      (expected {-c_t:+.4f})
    * corrected V₂₀ vs water T: **{slope_cor[0]:+.4f} ± {slope_cor[1]:.4f} mL/°C**
      (expected 0; spurious readings would give {c_t:+.4f})
    {"* With this few replicates the slope uncertainty is comparable to the effect being tested, so this check is suggestive, not conclusive." if _weak else ""}
    {_trend_note}

    **How large a temperature error would matter?** A reading error of
    $u_T$ adds $c_T u_T$ per fill, with $c_T$ = {c_t:.4f} mL/°C. To explain
    *all* of the remaining scatter, the water temperature would have to be
    wrong by **{_t_needed:.2f} °C** (SD) on every fill. A 0.1 °C reading error
    would account for **{_share_01:.0%}** of it; {_verdict}. A thermometer that is off by the same amount every time adds no
    scatter at all: it is a Type B term (section 5.5).
    """),
                _fig,
                _tbl,
            ]
        )
    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.4 Systematic effects (screening)

    Do later replicates, or one operator,
    read consistently high or low? The test is a one-way ANOVA of deviations from
    the flask mean (paired t-test when there are only two levels). Deviations
    within a flask are not independent, so treat p as an indicator, not a formal
    test. Outlier flasks excluded from the pooled statistics are left out.
    """)
    return


@app.cell
def _(BLUE, GRAY, alt, effect_test, flasks, mo, pl, rep):
    # leave out the same outlier flasks as the pooled statistics, so a known bad
    # fill does not masquerade as an order/operator effect
    _excl = [x for x in flasks["pooled_excludes"][0].split(", ") if x]
    _good = rep.filter(
        ~pl.col("flask_id").is_in(_excl) & ~pl.col("session_excluded")
    )
    _by_rep = effect_test(_good, "replicate")
    _by_op = effect_test(_good, "operator")
    # within flask: each flask's fills as deviations from its own mean, µL,
    # joined in fill order; mean ± 2 SE per fill number (≥ 3 fills)
    _w = (
        _good.filter(pl.len().over("flask_id") >= 2)
        .with_columns((pl.col("dev_from_flask_mean_ml") * 1000).alias("dev"))
        .sort("flask_id", "replicate")
    )
    _g = (
        _w.group_by("replicate")
        .agg(
            pl.len().alias("n"),
            pl.col("dev").mean().alias("mean"),
            (pl.col("dev").std() / pl.len().sqrt()).alias("se"),
        )
        .filter(pl.col("n") >= 3)
        .sort("replicate")
    )
    # within-flask change from one fill to the next
    _step = _w.with_columns(
        (pl.col("dev") - pl.col("dev").shift(1).over("flask_id")).alias("step")
    )["step"].drop_nulls()
    # Altair (Vega-Lite): hovering any fill highlights every fill of that flask
    _pts = _w.select(
        "flask_id",
        "replicate",
        "session_key",
        pl.col("dev").round(2),
    )
    _mean = _g.with_columns(
        (pl.col("mean") - 2 * pl.col("se")).alias("lo"),
        (pl.col("mean") + 2 * pl.col("se")).alias("hi"),
    )
    _hover = alt.selection_point(
        fields=["flask_id"], on="pointerover", nearest=True, empty=False
    )
    _x = alt.X(
        "replicate:Q",
        title="fill number (replicate)",
        axis=alt.Axis(tickMinStep=1, format="d"),
        scale=alt.Scale(nice=False, padding=12),
    )
    _y = alt.Y("dev:Q", title="V₂₀ − flask mean (µL)")
    _tip = [
        alt.Tooltip("flask_id:N", title="flask"),
        alt.Tooltip("replicate:Q", title="fill"),
        alt.Tooltip("session_key:N", title="date"),
        alt.Tooltip("dev:Q", title="µL", format="+.1f"),
    ]
    _base = alt.Chart(_pts).encode(x=_x, y=_y, detail="flask_id:N")
    _flasks = _base.mark_line(
        color=GRAY, strokeWidth=1, opacity=0.3
    ) + _base.mark_circle(color=GRAY, size=25, opacity=0.4).encode(
        tooltip=_tip
    ).add_params(_hover)
    _hi = _base.transform_filter(_hover)
    _highlight = _hi.mark_line(
        color="#eb6834", strokeWidth=2.5
    ) + _hi.mark_circle(
        color="#eb6834", size=80, stroke="white", strokeWidth=1.5
    ).encode(tooltip=_tip)
    _mb = alt.Chart(_mean).encode(x=_x)
    _mtip = [
        alt.Tooltip("replicate:Q", title="fill"),
        alt.Tooltip("mean:Q", title="mean µL", format="+.1f"),
        alt.Tooltip("se:Q", title="SE µL", format=".1f"),
        alt.Tooltip("n:Q", title="fills"),
    ]
    _means = (
        _mb.mark_rule(color=BLUE, strokeWidth=2).encode(y="lo:Q", y2="hi:Q")
        + _mb.mark_line(color=BLUE, strokeWidth=2).encode(y="mean:Q")
        + _mb.mark_circle(
            color=BLUE, size=120, opacity=1, stroke="white"
        ).encode(y="mean:Q", tooltip=_mtip)
    )
    _zero = alt.Chart().mark_rule(color=GRAY).encode(y=alt.datum(0))
    _fig = (
        alt.layer(_zero, _flasks, _means, _highlight)
        .properties(
            width="container",
            height=380,
            title="Within-flask deviation by fill number: hover a fill to "
            "highlight its flask (blue: mean ± 2 SE)",
        )
        .configure_view(stroke=None)
    )
    mo.vstack(
        [
            mo.md(
                f"- by replicate number: p = {_by_rep['p_value']:.3f} "
                f"({_by_rep['test'] or 'not testable'})\n"
                f"- by operator: p = {_by_op['p_value']:.3f} "
                f"({_by_op['test'] or 'not testable'})\n"
                f"- within flask, each fill differs from the previous one by "
                f"**{_step.mean():+.1f} ± {_step.std() / len(_step) ** 0.5:.1f} µL** "
                f"on average ({len(_step)} consecutive pairs)\n\n"
                "In a rolling schedule (fill 1 on a box's first day, fill 2 the "
                "next, …) fill number and date move together, so a steady "
                "decline here and a downward drift in the session offsets "
                "(section 6.1) can be the same thing. Re-filling flasks "
                "calibrated earlier, on a late day, separates them."
            ),
            _fig,
            mo.hstack([_by_rep["groups"], _by_op["groups"]], justify="start"),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.5 Type B budget (typical flask)

    Evaluated at the fill closest to the median V₂₀. The budget hardly changes
    between flasks: the sensitivities scale with the volume.
    """)
    return


@app.cell
def _(BLUE, CHART_H, alt, cfg, mo, pl, rep, sensitivity_budget):
    # a typical fill: the one closest to the median V20 among the fills in use
    _in = rep.filter(~pl.col("session_excluded"))
    _r = _in.sort((pl.col("v20_ml") - pl.col("v20_ml").median()).abs()).row(
        0, named=True
    )
    nominal_inputs = {
        "m_empty_g": _r["m_empty_g"],
        "m_full_g": _r["m_full_g"],
        "t_water_c": _r["t_water_c"],
        "t_air_c": _r["t_air_c"],
        "p_air_hpa": _r["p_air_hpa"],
        "rh_pct": _r["rh_pct"],
        "alpha": _r["alpha_used"],
    }
    budget_kw = {
        "air_saturated": cfg.air_saturated,
        "air_method": cfg.air_method,
    }
    budget = sensitivity_budget(nominal_inputs, cfg.typeb, **budget_kw)
    _fig = (
        alt.Chart(budget.select("component", "contribution_ml"))
        .mark_bar(color=BLUE)
        .encode(
            x=alt.X(
                "contribution_ml:Q",
                title="Standard uncertainty contribution (mL)",
            ),
            y=alt.Y("component:N", title=None, sort="-x"),
            tooltip=[
                alt.Tooltip("component:N"),
                alt.Tooltip("contribution_ml:Q", title="mL", format=".5f"),
            ],
        )
        .properties(
            width="container",
            height=CHART_H + 40,
            title="Type B budget: contribution |cᵢ|·u(xᵢ) per component",
        )
        .configure_view(stroke=None)
    )
    mo.vstack([budget, _fig])
    return budget, budget_kw, nominal_inputs


@app.cell
def _(
    BLUE,
    CHART_H,
    ORANGE,
    alt,
    budget_kw,
    cfg,
    combined_type_b,
    mo,
    monte_carlo,
    nominal_inputs,
    np,
    pl,
):
    _mc = monte_carlo(nominal_inputs, cfg.typeb, n=20_000, seed=1, **budget_kw)
    _u_gum = combined_type_b(nominal_inputs, cfg.typeb, **budget_kw)
    _x = np.linspace(_mc.min(), _mc.max(), 200)
    _pdf = np.exp(-0.5 * ((_x - _mc.mean()) / _u_gum) ** 2) / (
        _u_gum * np.sqrt(2 * np.pi)
    )
    # bin here: 20 000 raw draws are too many to send to the browser
    _dens, _edges = np.histogram(_mc, bins=60, density=True)
    _hist = pl.DataFrame(
        {
            "lo": _edges[:-1],
            "hi": _edges[1:],
            "density": _dens,
            "series": "Monte Carlo",
        }
    )
    _curve = pl.DataFrame({"v": _x, "density": _pdf, "series": "GUM normal"})
    _color = alt.Color(
        "series:N",
        scale=alt.Scale(
            domain=["Monte Carlo", "GUM normal"], range=[BLUE, ORANGE]
        ),
        legend=alt.Legend(title=None, orient="top-right"),
    )
    _bars = (
        alt.Chart(_hist)
        .mark_bar(stroke="white", strokeWidth=0.5)
        .encode(
            x=alt.X("lo:Q", title="V₂₀ (mL)", scale=alt.Scale(zero=False)),
            x2="hi:Q",
            y=alt.Y("density:Q", title="density"),
            color=_color,
            tooltip=[
                alt.Tooltip("lo:Q", title="from mL", format=".4f"),
                alt.Tooltip("hi:Q", title="to mL", format=".4f"),
                alt.Tooltip("density:Q", format=".1f"),
            ],
        )
    )
    _line = (
        alt.Chart(_curve)
        .mark_line(strokeWidth=2)
        .encode(x="v:Q", y="density:Q", color=_color)
    )
    _fig = (
        alt.layer(_bars, _line)
        .properties(
            width="container",
            height=CHART_H,
            title="Monte Carlo check of the GUM propagation (Type B only)",
        )
        .configure_view(stroke=None)
    )
    mo.vstack(
        [
            mo.md(
                f"Monte Carlo (20 000 draws): σ = **{_mc.std(ddof=1):.5f} mL**; "
                f"GUM first-order: **{_u_gum:.5f} mL**. They agree, so the "
                "linear propagation is adequate."
            ),
            _fig,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.6 Type A vs Type B

    **Which kind of error matters more?** Each flask's combined uncertainty is
    $u_c^2 = u_A^2 + u_B^2$, so $u_A^2/u_c^2$ and $u_B^2/u_c^2$ are the shares of
    its variance from repeat fills and from the instruments and formulas. A
    large Type A share means the fill technique and more replicates on more days
    will help; a large Type B share means better instruments will.

    **Could the instruments explain the scatter?** Compare the standard deviation
    $s$ of a flask's fills with $u_B$. If $s/u_B$ is about 1 or less, the
    fill-to-fill scatter is no more than the Type B budget allows. Above about 2,
    the scatter is larger than chance would give with 3–5 fills and comes from
    filling and handling (meniscus, stopper, bubbles, wiping), or from an error
    the budget is missing. Not every Type B component changes from fill to fill
    (a thermometer bias is the same every time), so $u_B$ is a generous
    yardstick: a large ratio is a firm result.
    """)
    return


@app.cell
def _(BLUE, ORANGE, alt, flasks, mo, pl, sa):
    _ab = (
        flasks.select("flask_id", "n", "sd_ml", "u_typeA_ml", "u_typeB_ml")
        .with_columns(
            share_a=100
            * pl.col("u_typeA_ml") ** 2
            / (pl.col("u_typeA_ml") ** 2 + pl.col("u_typeB_ml") ** 2),
        )
        .with_columns(
            share_b=100 - pl.col("share_a"),
            s_over_ub=pl.when(pl.col("n") >= 2).then(
                pl.col("sd_ml") / pl.col("u_typeB_ml")
            ),
        )
    )
    _u_b = float(flasks["u_typeB_ml"].median())
    _lab = [("pooled repeatability $s_p$", flasks["pooled_sd_ml"][0])]
    if sa is not None:
        _lab.append(("within-session $s_r$ (section 6)", sa.s_repeat_ml))
    _lab_rows = "\n    ".join(
        f"| {name} | {s_:.4f} mL | {s_ / _u_b:.1f} |" for name, s_ in _lab
    )

    _kinds = ["Type A (repeat fills)", "Type B (instruments, formulas)"]
    _long = _ab.unpivot(
        index="flask_id",
        on=["share_a", "share_b"],
        variable_name="kind",
        value_name="share",
    ).with_columns(
        pl.col("kind").replace_strict(
            {"share_a": _kinds[0], "share_b": _kinds[1]}
        ),
        pl.col("share").round(1),
    )
    _fig = (
        alt.Chart(_long)
        .mark_bar(stroke="white", strokeWidth=2)
        .encode(
            x=alt.X(
                "share:Q",
                title="% of u_c²",
                stack="zero",
                scale=alt.Scale(domain=[0, 100]),
            ),
            y=alt.Y("flask_id:N", title=None, sort="ascending"),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=_kinds, range=[BLUE, ORANGE]),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            order=alt.Order("kind:N"),  # Type A on the left
            tooltip=[
                alt.Tooltip("flask_id:N", title="flask"),
                alt.Tooltip("kind:N", title="type"),
                alt.Tooltip("share:Q", title="% of variance", format=".1f"),
            ],
        )
        .properties(
            width="container",
            height=max(180, 22 * _ab.height),
            title="Share of each flask's variance u_c²",
        )
        .configure_view(stroke=None)
    )
    mo.vstack(
        [
            mo.md(rf"""
    Median over flasks: Type A **{_ab["share_a"].median():.0f} %** of the
    variance, Type B **{_ab["share_b"].median():.0f} %**
    (median $u_B$ = {_u_b:.4f} mL).

    | lab-wide scatter | s | s / u_B |
    |---|---|---|
    {_lab_rows}
    """),
            _fig,
            _ab.sort("flask_id").select(
                "flask_id",
                "n",
                pl.col("u_typeA_ml").round(4),
                pl.col("u_typeB_ml").round(4),
                pl.col("share_a").round(1).alias("type_A_pct"),
                pl.col("share_b").round(1).alias("type_B_pct"),
                pl.col("sd_ml").round(4),
                pl.col("s_over_ub").round(1),
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Process control and reproducibility

    ### 6.1 Session effects without a check flask

    NIST SOP 14 recommends a **check standard**, one flask measured in every
    session, to show that the process stays in control from day to day. The
    same information comes from the flasks being calibrated, as long as each
    flask is filled in several sessions so that sessions share flasks. The fit is

    $$V_{20,ij} = \mu_i + \delta_j + \varepsilon_{ij}$$

    where $\mu_i$ is the volume of flask *i*, $\delta_j$ the offset of session *j*,
    and $\varepsilon$ the fill-to-fill scatter. It is solved by least squares.
    Each offset is reported relative to the mean of the in-control sessions,
    with its standard error. Because it is averaged over every flask filled that
    day, it is **more sensitive** than a single check-flask fill:
    $SE \approx s_r/\sqrt{n_\text{flasks}}$.

    * |z| = |offset/SE| > 2 is a **warning**; > 3 means **investigate** (stop and
      check the thermometer, balance and water). Flasks measured in such a
      session are listed in `session_notes`. They are not failed automatically:
      once you know the cause, exclude the session (settings in section 2, or
      `vol-cal compute --exclude-session`).
    * Sessions that share no flasks with the rest cannot be compared and are
      left out with a warning.
    * This does **not** detect a bias common to every session (e.g. a
      thermometer that always reads 0.1 °C high). That is covered by the
      Type B budget and by instrument calibration.
    * To link a new campaign to an old one, re-fill 2–3 previously calibrated
      flasks and include the old data in the input file.

    ### 6.2 Reproducibility

    The fit also gives the precision of the whole procedure. Each SD is for a
    single fill, and % RSD divides it by the mean V₂₀:

    * **repeatability** $s_r$: same day, fill to fill;
    * **reproducibility** $s_R = \sqrt{s_r^2 + s_s^2}$: a flask calibrated again
      on another day. It is only as good as the overlap between sessions: with
      one or two linked sessions per flask it rests on very few day-to-day
      comparisons.
    """)
    return


@app.cell
def _(np, pl, rep, sa):
    # precision of the procedure from the session fit, in mL and % RSD
    if sa is None:
        repro = None
    else:
        # mean over the sessions in the fit (not excluded, not left out)
        _v = rep.filter(
            ~pl.col("session_excluded")
            & ~pl.col("session_key").is_in(sa.dropped_sessions)
        )["v20_ml"].mean()
        _s_R = float(np.hypot(sa.s_repeat_ml, sa.s_session_ml))
        repro = {
            "v_mean_ml": _v,
            "s_r_ml": sa.s_repeat_ml,
            "s_s_ml": sa.s_session_ml,
            "s_R_ml": _s_R,
            "rsd_r_pct": 100 * sa.s_repeat_ml / _v,
            "rsd_s_pct": 100 * sa.s_session_ml / _v,
            "rsd_R_pct": 100 * _s_R / _v,
        }
    return (repro,)


@app.cell
def _(BLUE, CHART_H, GRAY, ORANGE, RED, X_SHAPE, alt, mo, pl, rep, repro, sa):
    if sa is None:
        _out = mo.callout(
            "Session analysis not possible: it needs at least two sessions linked "
            "by flasks measured in both.",
            kind="warn",
        )
    else:
        _e = sa.effects
        _st = ["ok", "warning", "action"]
        _p = _e.select(
            "session",
            "offset_ml",
            "se_ml",
            "z",
            "n_flasks",
            "status",
            (pl.col("offset_ml") - 2 * pl.col("se_ml")).alias("lo"),
            (pl.col("offset_ml") + 2 * pl.col("se_ml")).alias("hi"),
        )
        _base = alt.Chart(_p).encode(
            x=alt.X("session:N", title="session", sort=None),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=_st, range=[BLUE, ORANGE, RED]),
                legend=alt.Legend(title=None),
            ),
        )
        _fig = (
            alt.layer(
                alt.Chart().mark_rule(color=GRAY).encode(y=alt.datum(0)),
                _base.mark_rule(strokeWidth=1.5).encode(
                    y=alt.Y("lo:Q", title="offset (mL)"), y2="hi:Q"
                ),
                _base.mark_point(filled=True, size=110, opacity=1).encode(
                    y="offset_ml:Q",
                    shape=alt.Shape(
                        "status:N",
                        scale=alt.Scale(
                            domain=_st, range=["circle", "diamond", X_SHAPE]
                        ),
                        legend=alt.Legend(title=None),
                    ),
                    tooltip=[
                        alt.Tooltip("session:N"),
                        alt.Tooltip(
                            "offset_ml:Q", title="offset mL", format="+.4f"
                        ),
                        alt.Tooltip("se_ml:Q", title="SE mL", format=".4f"),
                        alt.Tooltip("z:Q", format=".1f"),
                        alt.Tooltip("n_flasks:Q", title="flasks"),
                    ],
                ),
            )
            .properties(
                width="container",
                height=CHART_H,
                title="Session offsets (error bars ±2 SE)",
            )
            .configure_view(stroke=None)
        )
        _bad = _e.filter(pl.col("status") == "action")["session"].to_list()
        _hint = (
            " For the synthetic example this is the planted thermometer fault "
            "(reading 0.2 °C low on 2026-11-05); try excluding it in section 2 and watch "
            "$s_s$ and U drop."
            if (rep["balance_id"] == "SYNTHETIC").any()
            else " Check the thermometer, balance and water for that day; if there "
            "is a cause, exclude the session in section 2."
        )
        _out = mo.vstack(
            [
                mo.md(
                    rf"""
    | | SD | % RSD |
    |---|---|---|
    | repeatability $s_r$ (within session, {sa.dof_repeat} dof) | {repro["s_r_ml"]:.4f} mL | {repro["rsd_r_pct"]:.4f} % |
    | between-session $s_s$ | {repro["s_s_ml"]:.4f} mL | {repro["rsd_s_pct"]:.4f} % |
    | **reproducibility** $s_R=\sqrt{{s_r^2+s_s^2}}$ | **{repro["s_R_ml"]:.4f} mL** | **{repro["rsd_R_pct"]:.4f} %** |

    Mean V₂₀ {repro["v_mean_ml"]:.2f} mL.

    | | |
    |---|---|
    | test for any session effect | p = {sa.f_p_value:.2g} |
    | sessions left out (not linked) | {", ".join(sa.dropped_sessions) or "none"} |
    """
                ),
                mo.callout(
                    mo.md(
                        f"Session(s) **{', '.join(_bad)}** out of control."
                        + _hint
                    ),
                    kind="danger",
                )
                if _bad
                else mo.md(""),
                _fig,
                _e.select(
                    "session",
                    "n_flasks",
                    pl.col("offset_ml").round(4),
                    pl.col("se_ml").round(4),
                    pl.col("z").round(1),
                    "status",
                ),
            ]
        )
    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6.3 Looking for the cause of session offsets

    A session offset is a shift shared by every fill that day. The candidates,
    and what each predicts:

    * **water thermometer**: offset tracks a thermometer change, not the room;
    * **room humidity**: static charge on full flasks wiped dry at low
      humidity makes them read wrong by milligrams;
    * **air temperature, pressure, water − air difference**: buoyancy and
      equilibration; the air-density term would need ~100 hPa to give 15 µL;
    * **time of day**: balance or bath warming over the day;
    * **fill number**: in a rolling schedule the mean fill number of a day
      is tied to its date (section 5.4);
    * **position in the day's run**: drift within a session.

    Each panel plots the session offset against that session's mean of one
    recorded quantity, with Pearson r and its p-value. With about a dozen
    sessions only a strong correlation (|r| ≳ 0.6) stands out, and
    correlation is not cause: several quantities drift together over the
    calendar. Use these to pick what to test, then test it directly.
    """)
    return


@app.cell
def _(BLUE, CHART_H, GRAY, ORANGE, RED, alt, mo, np, pl, rep, sa):
    from scipy import stats as _stats

    if sa is None:
        _out = mo.md("*Session analysis not possible (section 6.1).*")
    else:
        _r = rep.filter(~pl.col("session_excluded")).with_columns(
            pl.col("t_water_c", "t_air_c", "p_air_hpa", "rh_pct").cast(
                pl.Float64
            ),
        )
        _r = _r.with_columns(
            (pl.col("t_water_c") - pl.col("t_air_c")).alias("dT"),
            (
                pl.col("datetime_utc").dt.hour().cast(pl.Float64)
                + pl.col("datetime_utc").dt.minute() / 60
            ).alias("hour"),
        )
        _m = (
            _r.group_by("session_key")
            .agg(
                pl.col(
                    "t_water_c", "t_air_c", "p_air_hpa", "rh_pct", "dT", "hour"
                ).mean(),
                pl.col("replicate").mean().alias("fill_no"),
            )
            .join(
                sa.effects.select(
                    pl.col("session").alias("session_key"),
                    (pl.col("offset_ml") * 1000).alias("off"),
                    (pl.col("se_ml") * 1000).alias("se"),
                    "status",
                ),
                on="session_key",
            )
            .sort("session_key")
        )
        _panels = [
            ("rh_pct", "room RH (%)"),
            ("t_water_c", "water temperature (°C)"),
            ("t_air_c", "air temperature (°C)"),
            ("dT", "water − air (°C)"),
            ("p_air_hpa", "air pressure (hPa)"),
            ("hour", "time of day (h UTC)"),
            ("fill_no", "mean fill number"),
        ]
        _cols = 4
        _rows = -(-len(_panels) // _cols)
        _stat = {}
        for _c, _ in _panels:
            _ok = _m.filter(pl.col(_c).is_not_null() & pl.col(_c).is_not_nan())
            _stat[_c] = (
                _stats.pearsonr(_ok[_c], _ok["off"])
                if _ok.height >= 3 and _ok[_c].std() > 0
                else (np.nan, np.nan)
            )
        _color = {"ok": BLUE, "warning": ORANGE, "action": RED}
        _cs = alt.Color(
            "status:N",
            scale=alt.Scale(domain=list(_color), range=list(_color.values())),
            legend=alt.Legend(title=None, orient="bottom"),
        )
        # panel header: two lines, split at "|"
        _title = {
            _c: f"{_t}|r = {_stat[_c][0]:+.2f}, p = {_stat[_c][1]:.2g}"
            for _c, _t in _panels
        }
        _long = (
            _m.unpivot(
                index=["session_key", "off", "se", "status"],
                on=[_c for _c, _ in _panels],
                variable_name="var",
                value_name="value",
            )
            .filter(
                pl.col("value").is_not_null() & pl.col("value").is_not_nan()
            )
            .with_columns(
                pl.col("var").replace_strict(_title).alias("panel"),
                (pl.col("off") - 2 * pl.col("se")).alias("lo"),
                (pl.col("off") + 2 * pl.col("se")).alias("hi"),
            )
        )
        _base = alt.Chart().encode(
            x=alt.X("value:Q", title=None, scale=alt.Scale(zero=False)),
            color=_cs,
        )
        _fig = (
            alt.layer(
                alt.Chart().mark_rule(color=GRAY).encode(y=alt.datum(0)),
                _base.mark_rule(strokeWidth=1).encode(
                    y=alt.Y("lo:Q", title="session offset (µL)"), y2="hi:Q"
                ),
                _base.mark_circle(
                    size=70, opacity=1, stroke="white", strokeWidth=1
                ).encode(
                    y="off:Q",
                    tooltip=[
                        alt.Tooltip("session_key:N", title="session"),
                        alt.Tooltip("status:N"),
                        alt.Tooltip("value:Q", format=".2f"),
                        alt.Tooltip("off:Q", title="offset µL", format="+.1f"),
                    ],
                ),
                data=_long,
            )
            .properties(width=170, height=200)
            .facet(
                facet=alt.Facet(
                    "panel:N",
                    sort=[_title[_c] for _c, _ in _panels],
                    title=None,
                    header=alt.Header(
                        labelExpr="split(datum.value, '|')", labelFontSize=11
                    ),
                ),
                columns=4,
            )
            .resolve_scale(x="independent")
            .properties(
                title="Session offset vs session conditions (error bars ±2 SE)"
            )
            .configure_view(stroke=None)
        )

        # drift within a session: deviation, less that session's offset, vs
        # position in the day's run
        _d = (
            _r.join(
                sa.effects.select(
                    pl.col("session").alias("session_key"), "offset_ml"
                ),
                on="session_key",
            )
            .with_columns(
                pl.col("datetime_utc")
                .rank("ordinal")
                .over("session_key")
                .alias("pos"),
                (
                    (pl.col("dev_from_flask_mean_ml") - pl.col("offset_ml"))
                    * 1000
                ).alias("res"),
            )
            .drop_nulls(["pos", "res"])
        )
        _fit = _stats.linregress(_d["pos"], _d["res"])
        _b = (
            _d.with_columns(((pl.col("pos") - 1) // 6 * 6 + 3.5).alias("bin"))
            .group_by("bin")
            .agg(
                pl.col("res").mean().alias("mean"),
                (pl.col("res").std() / pl.len().sqrt()).alias("se"),
                pl.len().alias("n"),
            )
            .filter(pl.col("n") >= 5)
            .sort("bin")
        )
        _nf, _nm, _nl = "one fill", "mean of 6 fills ± 2 SE", "linear fit"
        _c2 = alt.Color(
            "series:N",
            scale=alt.Scale(domain=[_nf, _nm, _nl], range=[GRAY, BLUE, GRAY]),
            legend=alt.Legend(title=None, orient="top-left"),
        )
        _pd = _d.select(
            "flask_id",
            "session_key",
            "pos",
            pl.col("res").round(2),
            pl.lit(_nf).alias("series"),
        )
        _bd = _b.with_columns(
            (pl.col("mean") - 2 * pl.col("se")).alias("lo"),
            (pl.col("mean") + 2 * pl.col("se")).alias("hi"),
            pl.lit(_nm).alias("series"),
        )
        _x = np.array([_d["pos"].min(), _d["pos"].max()], dtype=float)
        _ld = pl.DataFrame(
            {"pos": _x, "res": _fit.intercept + _fit.slope * _x, "series": _nl}
        )
        _f2 = (
            alt.layer(
                alt.Chart().mark_rule(color=GRAY).encode(y=alt.datum(0)),
                alt.Chart(_pd)
                .mark_circle(size=30, opacity=0.4)
                .encode(
                    x=alt.X(
                        "pos:Q",
                        title="position in the day's run (fill number of the day)",
                    ),
                    y=alt.Y("res:Q", title="residual (µL)"),
                    color=_c2,
                    tooltip=[
                        alt.Tooltip("flask_id:N", title="flask"),
                        alt.Tooltip("session_key:N", title="session"),
                        alt.Tooltip("pos:Q", title="fill of the day"),
                        alt.Tooltip("res:Q", title="µL", format="+.1f"),
                    ],
                ),
                alt.Chart(_ld)
                .mark_line(strokeWidth=1.5, strokeDash=[6, 4])
                .encode(x="pos:Q", y="res:Q", color=_c2),
                alt.Chart(_bd)
                .mark_rule(strokeWidth=2)
                .encode(x="bin:Q", y="lo:Q", y2="hi:Q", color=_c2),
                alt.Chart(_bd)
                .mark_line(
                    strokeWidth=2,
                    point=alt.OverlayMarkDef(
                        size=100, filled=True, stroke="white", strokeWidth=2
                    ),
                )
                .encode(
                    x="bin:Q",
                    y="mean:Q",
                    color=_c2,
                    tooltip=[
                        alt.Tooltip("bin:Q", title="fill of the day"),
                        alt.Tooltip("mean:Q", title="mean µL", format="+.1f"),
                        alt.Tooltip("se:Q", title="SE µL", format=".1f"),
                        alt.Tooltip("n:Q", title="fills"),
                    ],
                ),
            )
            .properties(
                width="container",
                height=CHART_H,
                title="Drift within the day: deviation less the session offset",
            )
            .configure_view(stroke=None)
        )
        _out = mo.vstack(
            [
                _fig,
                mo.md(
                    f"**Within the day**, residuals change by "
                    f"**{_fit.slope:+.2f} ± {_fit.stderr:.2f} µL per fill** "
                    f"(p = {_fit.pvalue:.2g}), i.e. "
                    f"{_fit.slope * (_d['pos'].max() - 1):+.1f} µL from the first "
                    "to the last fill of a full run. A slope points to something "
                    "that changes during the run (bath or room warming, balance "
                    "drift, technique)."
                ),
                _f2,
            ]
        )
    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6.4 Balance checks and tare integrity

    Each flask is **tared once**, dry, before its first fill, and that tare is
    used for every fill. The session fit cannot see two kinds of tare error:

    * **a balance shift** between the tare day and the fill day;
    * **a constant error in one flask's tare.** It moves all of that flask's
      fills by the same amount, so it ends up in $\mu_i$. Every 1 mg of tare
      error is about 1 µL of volume (water ≈ 1.003 mL/g).

    **Check flasks.** A few calibrated flasks (whose reference dry weight is
    the mean of their unannotated tares) are re-weighed dry on fill days and
    logged in `balance_checks.csv` (`vol-cal check`). All check flasks off by
    the same amount means the balance moved. Scattered offsets point to the
    flasks themselves (moisture, dust, gas).

    **Propellant in "dry" flasks.** Canned air dusters are not air: they
    contain 1,1,1,2-tetrafluoroethane (HFC-134a), about 4.2 mg/mL against
    1.19 mg/mL for air. Blowing out a flask leaves it full of the heavier
    gas, so the flask weighs up to **~3 mg per mL** too much (≈ 400 mg for a
    140 mL flask). The gas leaks out through the ground-glass joint only
    slowly, so repeat weighings agree to < 1 mg and look like a good tare.
    Inverting the flask or flushing it with air clears it. When this has
    happened, the flasks are dried again after their fills, weighed in
    triplicate (condition `end-of-run dry`), and the mean replaces the tare.
    The original value is kept in the row's note ("tare replaced …, was …").

    **Air buoyancy on the tare.** The balance is adjusted with steel weights
    (8.0 g/mL), but a flask is mostly borosilicate glass (2.23 g/mL), so it
    displaces more air than its mass in steel. When the air density changes
    between the tare and the fill, the tare reading changes by

    $$\Delta m \approx -\,m_\text{empty}\,\Delta\rho_a
      \left(\frac{1}{\rho_\text{glass}} - \frac{1}{\rho_\text{ref}}\right)$$

    about **0.04 mg per hPa** for a 115 g flask (or 0.8 mg for a 20 hPa
    weather swing). The volume equation applies the fill-time air density to
    both weighings, so this part of the tare does not cancel. It is ≲ 1 µL
    and is not corrected. When an end-of-run dry weight is compared with a
    tare below, it is taken out, using the air at the flask's first fill
    because the air at tare time was not logged.
    """)
    return


@app.cell
def _(csv_path, pl):
    from pathlib import Path

    from vol_cal.balance import reference_dry_weights

    # balance-check log kept next to the datasheet
    checks_path = Path(csv_path).parent / "balance_checks.csv"
    if checks_path.exists():
        _refs = reference_dry_weights(csv_path)
        checks = (
            pl.read_csv(checks_path, infer_schema=False)
            .with_columns(
                pl.col("reading_g").cast(pl.Float64),
                pl.concat_str(
                    "date",
                    pl.lit("T"),
                    pl.col("time_utc").fill_null("12:00:00"),
                )
                .str.to_datetime("%Y-%m-%dT%H:%M:%S")
                .alias("when"),
                pl.col("flask_id")
                .replace_strict(_refs, default=None, return_dtype=pl.Float64)
                .alias("ref_g"),
            )
            .with_columns(
                ((pl.col("reading_g") - pl.col("ref_g")) * 1000).alias("offset_mg")
            )
        )
        if checks["ref_g"].is_null().all():  # log is for flasks in another file
            checks = None
    else:
        checks = None
    return checks, checks_path


@app.cell
def _(CHART_H, GRAY, alt, checks, checks_path, mo, pl):
    if checks is None:
        _out = mo.md(
            f"*No balance checks (`{checks_path.name}`) for flasks in this file.*"
        )
    else:
        # check flasks: not end-of-run tare checks or unused tares
        _cf = checks.filter(
            ~pl.col("condition").is_in(["end-of-run dry", "dry tare (unused)"])
            & pl.col("ref_g").is_not_null()
        ).sort("when")
        _colors = ["#257de0", "#f47230", "#00b894"]
        _fids = _cf["flask_id"].unique(maintain_order=True).to_list()
        _lines = (
            alt.Chart(
                _cf.select(
                    "flask_id",
                    "when",
                    "offset_mg",
                    "reading_g",
                    "condition",
                    "notes",
                )
            )
            .mark_line(
                strokeWidth=2,
                point=alt.OverlayMarkDef(
                    size=80, filled=True, stroke="white", strokeWidth=2
                ),
            )
            .encode(
                x=alt.X(
                    "when:T", title="date (UTC)", axis=alt.Axis(format="%b %d")
                ),
                y=alt.Y("offset_mg:Q", title="offset (mg ≈ µL)"),
                color=alt.Color(
                    "flask_id:N",
                    scale=alt.Scale(
                        domain=_fids,
                        range=[_colors[_i % 3] for _i in range(len(_fids))],
                    ),
                    legend=alt.Legend(title=None),
                ),
                tooltip=[
                    alt.Tooltip("flask_id:N", title="flask"),
                    alt.Tooltip(
                        "when:T", title="UTC", format="%Y-%m-%d %H:%M"
                    ),
                    alt.Tooltip("reading_g:Q", title="g", format=".4f"),
                    alt.Tooltip("offset_mg:Q", title="mg", format="+.1f"),
                    alt.Tooltip("condition:N"),
                    alt.Tooltip("notes:N"),
                ],
            )
        )
        _fig = (
            alt.layer(
                alt.Chart()
                .mark_rect(color=GRAY, opacity=0.12)
                .encode(y=alt.datum(-1), y2=alt.datum(1)),
                alt.Chart().mark_rule(color=GRAY).encode(y=alt.datum(0)),
                _lines,
            )
            .properties(
                width="container",
                height=CHART_H,
                title="Check flasks: dry weight minus reference (band ±1 mg)",
            )
            .configure_view(stroke=None)
        )
        _days = (
            _cf.group_by("date")
            .agg(
                pl.len().alias("n"),
                pl.col("condition").unique().sort().str.join(", "),
                pl.col("offset_mg").mean().round(1).alias("mean_mg"),
                (pl.col("offset_mg").max() - pl.col("offset_mg").min())
                .round(1)
                .alias("spread_mg"),
                pl.col("notes").drop_nulls().unique().sort().str.join("; "),
            )
            .sort("date")
        )
        _out = mo.vstack(
            [
                mo.md(
                    f"**{_cf.height}** check-flask readings on "
                    f"**{_days.height}** days. A mean offset with a small spread "
                    "suggests a balance shift, but one that survives the "
                    "balance's internal adjustment and is gone on a later day "
                    "is gas or moisture in the flasks (e.g. after an air duster)."
                ),
                _fig,
                _days,
            ]
        )
    _out
    return


@app.cell
def _(BLUE, CHART_H, alt, mo, pl, raw, rep):
    # tares replaced after an end-of-run dry check; old value is in the note
    _ml_per_g = float((rep["v20_ml"] / rep["net_mass_g"]).median())
    _r = raw.filter(
        pl.col("notes").fill_null("").str.contains("tare replaced")
    )
    if _r.height == 0:
        _out = mo.md("*No replaced tares in this file.*")
    else:
        _t = (
            _r.with_columns(
                pl.col("notes")
                .str.extract(r"was (\d+\.\d+)")
                .cast(pl.Float64)
                .alias("old_g"),
                pl.col("notes")
                .str.extract(r"tare replaced (\d{4}-\d{2}-\d{2})")
                .alias("replaced"),
            )
            .group_by("flask_id")
            .agg(
                pl.col("replaced").first(),
                pl.col("old_g").mean().alias("old_tare_g"),
                ((pl.col("old_g").max() - pl.col("old_g").min()) * 1000)
                .round(1)
                .alias("old_spread_mg"),
                pl.col("m_empty_g").first().alias("new_tare_g"),
            )
            .with_columns(
                ((pl.col("old_tare_g") - pl.col("new_tare_g")) * 1000)
                .round(1)
                .alias("excess_mg"),
            )
            .with_columns(
                (pl.col("excess_mg") * _ml_per_g).round(0).alias("dV20_uL"),
                pl.col("old_tare_g").round(4),
            )
            .sort("flask_id")
        )
        _fig = (
            alt.Chart(
                _t.select("flask_id", "excess_mg", "dV20_uL", "replaced")
            )
            .mark_bar(
                color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4
            )
            .encode(
                x=alt.X(
                    "flask_id:N",
                    title=None,
                    scale=alt.Scale(paddingInner=0.25),
                ),
                y=alt.Y("excess_mg:Q", title="excess (mg ≈ µL)"),
                tooltip=[
                    alt.Tooltip("flask_id:N", title="flask"),
                    alt.Tooltip("excess_mg:Q", title="mg heavy", format=".1f"),
                    alt.Tooltip("dV20_uL:Q", title="V₂₀ + µL", format=".0f"),
                    alt.Tooltip("replaced:N"),
                ],
            )
            .properties(
                width="container",
                height=CHART_H,
                title="Excess mass of the replaced tares (old tare − end-of-run dry)",
            )
            .configure_view(stroke=None)
        )
        _out = mo.vstack(
            [
                mo.md(
                    f"**{_t.height}** flasks had their tares replaced. The old tares "
                    f"were **{_t['excess_mg'].min():.0f}–{_t['excess_mg'].max():.0f} mg** "
                    f"heavy, so those volumes rose by "
                    f"{_t['dV20_uL'].min():.0f}–{_t['dV20_uL'].max():.0f} µL. The old "
                    "readings of each flask agreed within "
                    f"{_t['old_spread_mg'].max():.1f} mg (`old_spread_mg`), so "
                    "repeat weighings alone could not reveal the gas. The fills, "
                    "QC and session offsets above already use the replaced tares."
                ),
                _fig,
                _t,
            ]
        )
    _out
    return


@app.cell
def _(air_density_cipm2007, checks, mo, np, pl, rep):
    # end-of-run dry weights vs the tares in use, adjusted for air buoyancy
    _RHO_GLASS, _RHO_REF = 2.23, 8.0  # g/mL: borosilicate, steel weights
    _eor = (
        None
        if checks is None
        else checks.filter(pl.col("condition") == "end-of-run dry")
    )
    if _eor is None or _eor.height == 0:
        _out = mo.md("*No end-of-run dry weights for flasks in this file.*")
    else:
        _first = (
            rep.sort("datetime_utc")
            .group_by("flask_id")
            .agg(
                pl.col("m_empty_g").mean().alias("tare_g"),
                pl.col("t_air_c", "p_air_hpa", "rh_pct").first(),
                pl.col("notes")
                .fill_null("")
                .str.contains("tare replaced")
                .any()
                .alias("replaced"),
            )
        )
        _e = (
            _eor.with_columns(pl.col("t_air_c", "p_air_hpa", "rh_pct").cast(pl.Float64))
            .group_by("flask_id", "date")
            .agg(
                pl.len().alias("n"),
                pl.col("reading_g").mean().alias("dry_g"),
                ((pl.col("reading_g").max() - pl.col("reading_g").min()) * 1000)
                .round(1)
                .alias("spread_mg"),
                pl.col("t_air_c", "p_air_hpa", "rh_pct").mean().name.suffix("_dry"),
            )
            .join(_first, on="flask_id")
            .sort("date", "flask_id")
        )
        _d_rho = air_density_cipm2007(
            _e["t_air_c_dry"].to_numpy(),
            _e["p_air_hpa_dry"].to_numpy(),
            _e["rh_pct_dry"].to_numpy(),
        ) - air_density_cipm2007(
            _e["t_air_c"].to_numpy(),
            _e["p_air_hpa"].to_numpy(),
            _e["rh_pct"].to_numpy(),
        )  # kg/m3 = mg/mL
        _e = (
            _e.with_columns(
                ((pl.col("dry_g") - pl.col("tare_g")) * 1000).alias("raw_mg"),
                pl.Series(
                    "buoyancy_mg",
                    _e["dry_g"].to_numpy()
                    * np.nan_to_num(_d_rho)
                    * (1 / _RHO_GLASS - 1 / _RHO_REF),
                ),
                (pl.col("p_air_hpa_dry") - pl.col("p_air_hpa"))
                .round(1)
                .alias("dp_hpa"),
            )
            .with_columns(
                (pl.col("raw_mg") + pl.col("buoyancy_mg")).alias("dry_minus_tare_mg")
            )
            .with_columns(pl.col(pl.Float64).round(4))
        )
        _kept = _e.filter(~pl.col("replaced"))
        _summary = (
            f"Of the {_kept.height} flasks whose tares were kept, the end-of-run "
            f"dry weight is **{-_kept['dry_minus_tare_mg'].mean():.1f} ± "
            f"{_kept['dry_minus_tare_mg'].std():.1f} mg lighter** than the tare "
            "after the buoyancy adjustment: about that much moisture on the flask "
            "when it was tared, the same as the check flasks' +1–2 mg as stored "
            "against lower readings after oven drying. That makes those volumes "
            f"≈ {-_kept['dry_minus_tare_mg'].mean() * 1.003:.1f} µL low, inside "
            "the ±1–2 mg used to keep a tare and small against $s_r$; they are "
            "not corrected."
            if _kept.height > 1
            else ""
        )
        _out = mo.vstack(
            [
                mo.md(
                    f"**End-of-run dry weights:** {_e.height} flasks, weighed "
                    "after drying and compared with the tare in use (mean over "
                    "fills). `dp_hpa` is the pressure change from the first "
                    "fill; `buoyancy_mg` puts the dry weight back on that day's "
                    "air; `dry_minus_tare_mg` is what remains. Replaced tares have "
                    "`raw_mg` = 0 by construction. " + _summary
                ),
                _e.select(
                    "flask_id",
                    "date",
                    "n",
                    "spread_mg",
                    pl.col("tare_g").round(4),
                    pl.col("dry_g").round(4),
                    pl.col("raw_mg").round(1),
                    "dp_hpa",
                    pl.col("buoyancy_mg").round(1),
                    pl.col("dry_minus_tare_mg").round(1),
                    "replaced",
                ),
            ]
        )
    _out
    return


@app.cell(hide_code=True)
def _(O2_TARGET_PCT, REAGENT_ML, cfg, key, mo):
    _o2 = key["o2"]
    _T, _k = O2_TARGET_PCT, cfg.coverage_k
    _which = (
        f"the {_o2['n']} flasks passing QC"
        if _o2["passing_only"]
        else f"all {_o2['n']} flasks (none pass QC yet)"
    )
    _fill = (
        "reproducibility $s_R$ (section 6)"
        if key["repro"] is not None
        else "pooled repeatability $s_p$ (no session analysis)"
    )
    _small = _o2["share_k_max"] < 10
    _verdict = (
        f"**The volume is a small part of the O₂ error.** Even for the worst flask, "
        f"read against the stricter interpretation, it is {_o2['share_k_max']:.1f} % "
        f"of the variance; the other {100 - _o2['share_k_max']:.0f} % is left for "
        "the titration, standardization, blank, reagent volume and sampling."
        if _small
        else f"**The volume is not a small part of the O₂ error:** up to "
        f"{_o2['share_k_max']:.0f} % of the variance for the worst flask. "
        "Re-measure the flasks with the largest U first."
    )
    _dominant = (
        "The volume term is mostly fill-to-fill scatter, which recurs with every "
        "sample. More calibration fills shrink only the calibration part; better "
        "filling and stopper seating shrink both."
        if _o2["s_fill_pct"] > _o2["u_cal_pct"]
        else "The volume term is mostly the calibration itself. More fills on "
        "more days shrink its Type A part (section 5.1); the Type B part needs "
        "better instruments, mostly the water thermometer."
    )
    mo.md(rf"""
    ## 7. Is the flask volume a small part of the O₂ error?

    **The volume error in one O₂ result** has two parts, both relative to the
    flask volume, and they add in quadrature:

    * the flask's **calibration** uncertainty, $u_\text{{cal}} = U/{_k:g}$: the
      same for every sample in that flask;
    * the **fill-to-fill** scatter of trapping a sample, new on every sample.
      It is the same stopper seating and meniscus as in a calibration fill, so
      it is estimated by the {_fill}.

    $$u_V = \sqrt{{u_\text{{cal}}^2 + s_R^2}}$$

    **The O₂ target** is the {_T} % (about ±0.3 µmol kg⁻¹) that Langdon (2010)
    quotes from Carpenter (1965) as the accuracy of the Winkler method. No
    coverage factor is given, so both readings are shown: as an expanded
    (k={_k:g}) uncertainty, compare $k\,u_V$ with it (stricter); as one standard
    deviation, compare $u_V$. Uncertainties add in quadrature, so the volume's
    **share of the O₂ variance** is the square of the ratio.

    Over {_which}:

    | | median flask | worst flask |
    |---|---|---|
    | calibration $u_\text{{cal}}$ (k=1) | {_o2["u_cal_pct"]:.4f} % | |
    | fill-to-fill scatter (k=1) | {_o2["s_fill_pct"]:.4f} % | |
    | **volume term $u_V$** (k=1) | **{_o2["u_med_pct"]:.4f} %** | **{_o2["u_max_pct"]:.4f} %** |
    | share of O₂ variance, {_T} % read as k={_k:g} | {_o2["share_k_med"]:.1f} % | **{_o2["share_k_max"]:.1f} %** |
    | share of O₂ variance, {_T} % read as 1 SD | {_o2["share_sd_med"]:.2f} % | {_o2["share_sd_max"]:.2f} % |

    {_verdict}

    {_dominant}

    For reference: DOE SOP 13 (the QC spec) asks for {cfg.max_rsd_pct} % RSD;
    Langdon's ±0.003 mL for the volume has no stated basis (section 1). WOCE
    required < 1 % accuracy and 0.1 % precision for O₂. Not included here: the
    {REAGENT_ML:g} mL of reagents (a dispenser term) and the sample temperature
    (section 8).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Using the volumes for O₂: sample temperature

    The sample temperature $t_s$ recorded at pickling enters the O₂ result twice
    (section 3.5): through the glass expansion of the flask, and, when the result
    is converted to per-kg units, through the seawater density
    $\rho_{sw}(t_s, S)$.
    """)
    return


@app.cell
def _(mo):
    ts_err = mo.ui.slider(0.0, 5.0, step=0.1, value=0.5, label="sample T error, °C")
    ts_pickle = mo.ui.number(
        -2.0, 32.0, step=1.0, value=10.0, label="t_s at pickling, °C"
    )
    ts_sal = mo.ui.number(0.0, 40.0, step=0.5, value=35.0, label="salinity")
    ts_o2 = mo.ui.number(1.0, 15.0, step=0.5, value=8.0, label="O₂, mg/L")
    mo.hstack([ts_err, ts_pickle, ts_sal, ts_o2], justify="start")
    return ts_err, ts_o2, ts_pickle, ts_sal


@app.cell
def _(
    ALPHA_BOROSILICATE,
    BLUE,
    CHART_H,
    GRAY,
    O2_TARGET_PCT,
    ORANGE,
    REAGENT_ML,
    RED,
    alt,
    mo,
    np,
    pl,
    seawater_density_eos80,
    ts_err,
    ts_o2,
    ts_pickle,
    ts_sal,
    v_nom,
    volume_at,
    water_density,
):
    _rho_sw = seawater_density_eos80
    _t, _s, _v20 = ts_pickle.value, ts_sal.value, v_nom
    _vs = float(volume_at(_v20, _t)) - REAGENT_ML  # sample volume, mL
    # relative O2 error per degC of error in the recorded t_s (+ = O2 too high)
    _per_l = -ALPHA_BOROSILICATE * _v20 / _vs
    _drho = (_rho_sw(_t + 0.01, _s) - _rho_sw(_t - 0.01, _s)) / 0.02
    _per_kg = _per_l - _drho / _rho_sw(_t, _s)
    # for contrast: the same error in the water temperature during calibration
    _dw = float((water_density(20.01) - water_density(19.99)) / 0.02)
    _cal = -_dw / float(water_density(20.0))

    _dt = ts_err.value
    _rows = [
        ("mg/L, mL/L, µmol/L (glass expansion only)", _per_l),
        (f"µmol/kg (adds ρ_sw at {_t:.0f} °C, S {_s:.1f})", _per_kg),
        ("for contrast: water T error during flask calibration", _cal),
    ]
    _table = "\n    ".join(
        f"| {name} | {100 * k:+.4f} % | {100 * k * _dt:+.4f} % | "
        f"{ts_o2.value * k * _dt:+.5f} mg/L |"
        for name, k in _rows
    )

    _x = np.linspace(0, 5, 51)
    _names = [name for name, _ in _rows]
    _lines = pl.concat(
        [
            pl.DataFrame(
                {"dt": _x, "err": 100 * abs(k) * _x, "reported as": name}
            )
            for name, k in _rows
        ]
    )
    _lim = f"{O2_TARGET_PCT} % O₂ accuracy"
    _fig = (
        alt.layer(
            alt.Chart(_lines)
            .mark_line(strokeWidth=2.5)
            .encode(
                x=alt.X("dt:Q", title="temperature error (°C)"),
                y=alt.Y("err:Q", title="|relative O₂ error| (%)"),
                color=alt.Color(
                    "reported as:N",
                    scale=alt.Scale(domain=_names, range=[BLUE, ORANGE, GRAY]),
                    legend=alt.Legend(
                        title=None,
                        orient="bottom",
                        direction="vertical",
                        labelLimit=0,
                    ),
                ),
                strokeDash=alt.StrokeDash(
                    "reported as:N",
                    scale=alt.Scale(
                        domain=_names, range=[[1, 0], [1, 0], [2, 3]]
                    ),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("reported as:N"),
                    alt.Tooltip("dt:Q", title="°C", format=".1f"),
                    alt.Tooltip("err:Q", title="%", format=".4f"),
                ],
            ),
            alt.Chart()
            .mark_rule(color=RED, strokeDash=[6, 4])
            .encode(y=alt.datum(O2_TARGET_PCT)),
            alt.Chart()
            .mark_text(color=RED, align="left", baseline="bottom", dx=4, dy=-3)
            .encode(
                x=alt.datum(0),
                y=alt.datum(O2_TARGET_PCT),
                text=alt.datum(_lim),
            ),
        )
        .properties(
            width="container",
            height=CHART_H,
            title="|O₂ error| vs error in the recorded temperature",
        )
        .configure_view(stroke=None)
    )

    mo.vstack(
        [
            mo.md(
                f"""
    A {_v20:.0f} mL flask pickled at {_t:.0f} °C, {ts_o2.value:.1f} mg/L O₂, with the
    recorded $t_s$ **{_dt:.1f} °C too high**:

    | reported as | per °C | for {_dt:.1f} °C | at {ts_o2.value:.1f} mg/L |
    |---|---|---|---|
    {_table}

    * **Per volume (mg/L) the sample temperature barely matters.** Only the glass
      expansion depends on it, about {100 * abs(_per_l):.4f} % per °C, so even a
      2 °C mistake is ~{100 * abs(_per_l) * 2:.3f} %, far inside the
      {O2_TARGET_PCT} % accuracy.
    * **Per kg it matters ~{abs(_per_kg / _per_l):.0f}× more**, because the seawater
      density changes {100 * abs(_per_kg - _per_l):.3f} % per °C at {_t:.0f} °C
      (less in cold water, more in warm). It still takes about
      {O2_TARGET_PCT / (100 * abs(_per_kg)):.1f} °C of error to use the whole
      {O2_TARGET_PCT} % budget,
      so a thermometer good to ~0.5 °C keeps this term under
      {100 * abs(_per_kg) * 0.5:.3f} %.
    * The mg/L value is the concentration at the pickling temperature. Converting
      it to in-situ or per-kg concentration brings back the density term.
    * Compare the gray line: the **water temperature at calibration** enters V₂₀
      through the density of pure water, {100 * abs(_cal):.3f} % per °C, which is
      why it dominates the flask Type B budget.
    """
            ),
            _fig,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Appendix A. Subset analysis

    Drop the fills of chosen flasks in chosen sessions (e.g. a day with a
    suspected fault for only some flasks) and recompute with the settings from
    section 2. The table compares each flask with the full analysis above.
    Dropping data is a diagnostic, not a fix: keep the full result unless there
    is a documented cause.
    """)
    return


@app.cell
def _(mo, pl, raw, session_expr):
    # `-- --drop "A-01@2026-11-21,A-02@2026-11-21"` preselects groups to drop
    _groups = (
        raw.select(pl.format("{}@{}", "flask_id", session_expr))
        .to_series()
        .unique()
        .sort()
        .to_list()
        if raw is not None
        else []
    )
    _cli = [g.strip() for g in (mo.cli_args().get("drop") or "").split(",") if g]
    _unknown = [g for g in _cli if g not in _groups]
    drop_groups = mo.ui.multiselect(
        _groups,
        value=[g for g in _cli if g in _groups],
        label="drop flask@session",
        full_width=True,
    )
    mo.vstack(
        [
            mo.callout(
                f"--drop groups not in the data: {', '.join(_unknown)}",
                kind="warn",
            )
            if _unknown
            else mo.md(""),
            drop_groups,
        ]
    )
    return (drop_groups,)


@app.cell
def _(
    analyze_sessions,
    calibrate,
    cfg,
    drop_groups,
    flasks,
    mo,
    pl,
    raw,
    sa,
    session_expr,
):
    if raw is None or not drop_groups.value:
        _out = mo.md("_Select flask@session groups above to run the subset._")
    else:
        _key = pl.format("{}@{}", "flask_id", session_expr)
        _sub = raw.filter(~_key.is_in(drop_groups.value))
        _rep_s, _fl_s = calibrate(_sub, cfg)
        _sa_s = analyze_sessions(_rep_s, cfg)
        _cmp = (
            flasks.select(
                "flask_id",
                pl.col("n").alias("n_all"),
                pl.col("v20_mean_ml").alias("v20_all"),
                pl.col("sd_ml").alias("sd_all"),
                pl.col("U_expanded_ml").alias("U_all"),
            )
            .join(
                _fl_s.select(
                    "flask_id",
                    pl.col("n").alias("n_sub"),
                    pl.col("v20_mean_ml").alias("v20_sub"),
                    pl.col("sd_ml").alias("sd_sub"),
                    pl.col("U_expanded_ml").alias("U_sub"),
                    pl.col("qc_flags").alias("qc_flags_sub"),
                ),
                on="flask_id",
                how="left",
            )
            .with_columns((pl.col("v20_sub") - pl.col("v20_all")).alias("delta_ml"))
            .select(
                "flask_id",
                "n_all",
                "n_sub",
                *[
                    pl.col(c).round(4)
                    for c in (
                        "v20_all",
                        "v20_sub",
                        "delta_ml",
                        "sd_all",
                        "sd_sub",
                    )
                ],
                pl.col("U_all").round(4),
                pl.col("U_sub").round(4),
                "qc_flags_sub",
            )
            .sort("flask_id")
        )

        def _sess(s):
            if s is None:
                return "–", "–", "not estimable"
            return (
                f"{s.s_repeat_ml:.4f} mL ({s.dof_repeat} dof)",
                f"{s.s_session_ml:.4f} mL",
                ", ".join(s.dropped_sessions) or "none",
            )

        _a, _b = _sess(sa), _sess(_sa_s)
        _changed = _cmp.filter(pl.col("n_sub") < pl.col("n_all"))
        _out = mo.vstack(
            [
                mo.md(
                    f"""
    Dropped **{raw.height - _sub.height}** of {raw.height} rows
    ({len(drop_groups.value)} flask@session groups).

    | | all data | subset |
    |---|---|---|
    | pooled repeatability $s_p$ | {flasks["pooled_sd_ml"][0]:.4f} mL | {_fl_s["pooled_sd_ml"][0]:.4f} mL |
    | within-session $s_r$ | {_a[0]} | {_b[0]} |
    | between-session $s_s$ | {_a[1]} | {_b[1]} |
    | sessions left out (not linked) | {_a[2]} | {_b[2]} |
    | median U (k=2) | {flasks["U_expanded_ml"].median():.4f} mL | {_fl_s["U_expanded_ml"].median():.4f} mL |
    | flasks passing QC | {flasks["qc_pass"].sum()} of {flasks.height} | {_fl_s["qc_pass"].sum()} of {_fl_s.height} |
    | mean shift of affected flasks | | {_changed["delta_ml"].mean():+.4f} mL |
    """
                ),
                _cmp,
                _sa_s.effects.select(
                    "session",
                    "n_flasks",
                    pl.col("offset_ml").round(4),
                    pl.col("se_ml").round(4),
                    pl.col("z").round(1),
                    "status",
                )
                if _sa_s is not None
                else mo.callout(
                    "Session analysis is not possible on the subset: no two "
                    "sessions share a flask, so session offsets and $s_s$ cannot "
                    "be separated from flask volumes.",
                    kind="warn",
                ),
            ]
        )
    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## References

    * Carpenter, J. H. (1965). The Chesapeake Bay Institute technique for the
      Winkler dissolved oxygen method. *Limnol. Oceanogr.* 10, 141–143.
    * Dickson, A. G., Sabine, C. L. and Christian, J. R. (eds.) (2007). SOP 13:
      Gravimetric calibration of volume contained using water. *Guide to Best
      Practices for Ocean CO₂ Measurements*, PICES Special Publication 3.
    * Jones, F. E. (1978). The air density equation and the transfer of the mass
      unit. *J. Res. Natl. Bur. Stand.* 83, 419–428.
    * Langdon, C. (2010). Determination of dissolved oxygen in seawater by Winkler
      titration using the amperometric technique. GO-SHIP Repeat Hydrography
      Manual, IOCCP Report 14.
    * Millero, F. J. and Poisson, A. (1981). International one-atmosphere
      equation of state of seawater. *Deep-Sea Res.* 28A, 625–629 (UNESCO EOS-80).
    * NIST SOP 2: Applying air buoyancy corrections; SOP 14: Gravimetric
      calibration of volumetric ware using an electronic balance; GLP 10: Water
      density (NISTIR 7383-2019).
    * Picard, A., Davis, R. S., Gläser, M. and Fujii, K. (2008). Revised formula
      for the density of moist air (CIPM-2007). *Metrologia* 45, 149–155.
    * Tanaka, M. et al. (2001). Recommended table for the density of water between
      0 °C and 40 °C based on recent experimental reports. *Metrologia* 38,
      301–309.
    """)
    return


if __name__ == "__main__":
    app.run()
