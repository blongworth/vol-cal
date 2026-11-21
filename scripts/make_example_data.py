"""Generate SYNTHETIC example input (data/example_input.csv).

Not real measurements. True V_20 values are drawn near 125 mL; balance
readings are back-calculated from them with realistic lab conditions and
noise, then rounded to instrument resolution. One outlier is planted
(flask W007, replicate 2: mis-seated stopper, +0.020 g) so QC can be tested.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from vol_cal.density import air_density, water_density
from vol_cal.volume import ALPHA_BOROSILICATE, RHO_S_DEFAULT

rng = np.random.default_rng(20261121)
SD_FILL_G = 0.0015  # repeatability of fill/stopper seating
OUT = Path(__file__).resolve().parents[1] / "data" / "example_input.csv"


def net_mass(v20, tw, ta, p, rh):
    rho_w = water_density(tw)
    rho_a = air_density(ta, p, rh)
    v_t = v20 / (1 - ALPHA_BOROSILICATE * (tw - 20))
    return v_t * (rho_w - rho_a) / 1000 / (1 - rho_a / RHO_S_DEFAULT)


days = [datetime(2026, 11, 2, 14, tzinfo=UTC) + timedelta(days=d) for d in range(15)]
env = [
    {
        "t_air_c": round(21 + rng.normal(0, 0.6), 1),
        "p_air_hpa": round(1012 + rng.normal(0, 6), 1),
        "rh_pct": round(float(rng.uniform(35, 55))),
    }
    for _ in days
]

flasks = {f"W{i:03d}": 125 + rng.normal(0, 0.15) for i in range(1, 11)}
flasks["CHK01"] = 125.0412
rows = []
for fid, v20 in flasks.items():
    n_rep = 15 if fid == "CHK01" else 3
    day_idx = range(15) if fid == "CHK01" else rng.choice(15, 3, replace=False)
    m_empty = 100 + rng.uniform(0, 15)
    for rep, d in enumerate(sorted(day_idx)[:n_rep], 1):
        e = env[d]
        tw = round(e["t_air_c"] + rng.normal(0, 0.25), 2)
        net = net_mass(v20, tw, e["t_air_c"], e["p_air_hpa"], e["rh_pct"])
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
                "datetime_utc": (days[d] + timedelta(minutes=7 * rep)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "operator": ["AB", "CD"][d % 2],
                "balance_id": "SYNTHETIC",
                "m_empty_g": round(empty, 3),
                "m_full_g": round(full, 3),
                "t_water_c": tw,
                **e,
                "check_mass_cert_g": 200.0000 if rep == 1 else None,
                "check_mass_reading_g": round(200.0000 + rng.normal(0, 0.0007), 3)
                if rep == 1
                else None,
                "alpha_per_c": None,
                "notes": note,
            }
        )

OUT.parent.mkdir(exist_ok=True)
pl.DataFrame(rows).write_csv(OUT)
print(f"wrote {OUT} ({len(rows)} rows)")
