"""Generate SYNTHETIC example input (data/example_input.csv).

Not real measurements. True V_20 values are drawn near 125 mL; balance
readings are back-calculated from them with realistic lab conditions and
noise, then rounded to instrument resolution.

Design: 20 flasks x 3 replicates over 6 sessions (days). Each flask is filled
in 3 different sessions, so sessions are linked through shared flasks and the
session analysis works without a dedicated check flask.

Planted problems, so QC and the session analysis have something to find:
- flask W007, replicate 2: mis-seated stopper (+0.020 g)
- session 2026-11-05: water thermometer reads 0.20 degC low (true temperature
  is higher than recorded), biasing that day's volumes by about -0.005 mL
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from vol_cal.density import air_density, water_density
from vol_cal.volume import ALPHA_BOROSILICATE, RHO_S_DEFAULT

rng = np.random.default_rng(20261121)
SD_FILL_G = 0.0015  # repeatability of fill/stopper seating
SD_SESSION_T = 0.02  # degC, small day-to-day thermometer/gradient wobble
N_FLASKS, N_SESSIONS, N_REP = 20, 6, 3
BIASED_SESSION, THERMOMETER_BIAS = 3, -0.20  # index, degC (recorded - true)
OUT = Path(__file__).resolve().parents[1] / "data" / "example_input.csv"


def net_mass(v20, tw, ta, p, rh):
    rho_w = water_density(tw)
    rho_a = air_density(ta, p, rh)
    v_t = v20 / (1 - ALPHA_BOROSILICATE * (tw - 20))
    return v_t * (rho_w - rho_a) / 1000 / (1 - rho_a / RHO_S_DEFAULT)


days = [
    datetime(2026, 11, 2, 14, tzinfo=UTC) + timedelta(days=d) for d in range(N_SESSIONS)
]
env = [
    {
        "t_air_c": round(21 + rng.normal(0, 0.6), 1),
        "p_air_hpa": round(1012 + rng.normal(0, 6), 1),
        "rh_pct": round(float(rng.uniform(35, 55))),
        "t_bias": rng.normal(0, SD_SESSION_T)
        + (THERMOMETER_BIAS if d == BIASED_SESSION else 0.0),
    }
    for d in range(N_SESSIONS)
]

rows = []
for i in range(1, N_FLASKS + 1):
    fid = f"W{i:03d}"
    v20 = 125 + rng.normal(0, 0.15)
    m_empty = 100 + rng.uniform(0, 15)
    for rep, d in enumerate(sorted(rng.choice(N_SESSIONS, N_REP, replace=False)), 1):
        e = env[d]
        tw_true = e["t_air_c"] + rng.normal(0, 0.25)
        net = net_mass(v20, tw_true, e["t_air_c"], e["p_air_hpa"], e["rh_pct"])
        empty = m_empty + rng.normal(0, 0.0005)  # residual moisture / handling
        full = empty + net + rng.normal(0, SD_FILL_G)
        note = "synthetic example data"
        if fid == "W007" and rep == 2:
            full += 0.020
            note += "; planted outlier (mis-seated stopper)"
        rows.append(
            {
                "flask_id": fid,
                "replicate": rep,
                "session": None,  # blank: derived from the UTC date
                "datetime_utc": (days[d] + timedelta(minutes=6 * i)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "operator": ["AB", "CD"][d % 2],
                "balance_id": "SYNTHETIC",
                "m_empty_g": round(empty, 3),
                "m_full_g": round(full, 3),
                "t_water_c": round(tw_true + e["t_bias"], 2),
                "t_air_c": e["t_air_c"],
                "p_air_hpa": e["p_air_hpa"],
                "rh_pct": e["rh_pct"],
                "check_mass_cert_g": 200.0000 if i == 1 else None,
                "check_mass_reading_g": round(200.0000 + rng.normal(0, 0.0007), 3)
                if i == 1
                else None,
                "alpha_per_c": None,
                "notes": note,
            }
        )

OUT.parent.mkdir(exist_ok=True)
df = pl.DataFrame(rows).sort("datetime_utc")
df.write_csv(OUT)
print(f"wrote {OUT} ({df.height} rows)")
