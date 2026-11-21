"""Convert the CGSN Winkler flask sheet (Google Sheets CSV export) to vol-cal input.

Usage:
    uv run python scripts/convert_cgsn_sheet.py SHEET.csv OUT.csv \\
        --session 2026-11-21 --p-air-hpa 1027.3 --rh-pct 40

Only the left "long" block (Bottle ID ... "volume, corrected to 20C") is used.
The block at columns O onward is ignored. Rows with a bottle ID but no
masses (not yet measured) are dropped and listed. The sheet's own 20 degC
volume is kept in `notes` for comparison.

The sheet has no pressure or humidity columns; supply them on the command
line and record their source in --source-note.
"""

import argparse
import sys

import polars as pl

COLMAP = {
    "Bottle ID": "flask_id",
    "cal id": "replicate",
    "empty mass (g)": "m_empty_g",
    "full mass (g)": "m_full_g",
    "air temp (˚C)": "t_air_c",
    "water temp (˚C)": "t_water_c",
    "volume, corrected to 20C": "sheet_v20_ml",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sheet")
    ap.add_argument("out")
    ap.add_argument("--session", required=True, help="session label for all rows")
    ap.add_argument("--p-air-hpa", type=float, required=True)
    ap.add_argument("--rh-pct", type=float, required=True)
    ap.add_argument("--operator")
    ap.add_argument("--source-note", default="")
    a = ap.parse_args()

    raw = pl.read_csv(a.sheet, infer_schema=False)
    # duplicated headers in the right-hand block get suffixed; keep the first
    # occurrence of each mapped name (the left block)
    stripped = {c: c.strip() for c in raw.columns}
    left = {}
    for orig, name in stripped.items():
        if name in COLMAP and COLMAP[name] not in left.values():
            left[orig] = COLMAP[name]
    missing = set(COLMAP.values()) - set(left.values())
    if missing:
        print(f"sheet is missing columns for: {sorted(missing)}", file=sys.stderr)
        return 1

    df = raw.select([pl.col(o).str.strip_chars().alias(n) for o, n in left.items()])
    measured = pl.col("m_empty_g").is_not_null() & pl.col("m_full_g").is_not_null()
    skipped = df.filter(~measured & pl.col("flask_id").is_not_null())["flask_id"]
    df = df.filter(measured)

    note = "converted from CGSN sheet; sheet V20 = " + pl.col("sheet_v20_ml")
    if a.source_note:
        note = note + "; " + pl.lit(a.source_note)
    out = df.select(
        "flask_id",
        "replicate",
        pl.lit(a.session).alias("session"),
        pl.lit(None, dtype=pl.String).alias("datetime_utc"),
        pl.lit(a.operator, dtype=pl.String).alias("operator"),
        pl.lit(None, dtype=pl.String).alias("balance_id"),
        "m_empty_g",
        "m_full_g",
        "t_water_c",
        "t_air_c",
        pl.lit(a.p_air_hpa).alias("p_air_hpa"),
        pl.lit(a.rh_pct).alias("rh_pct"),
        pl.lit(None, dtype=pl.String).alias("check_mass_cert_g"),
        pl.lit(None, dtype=pl.String).alias("check_mass_reading_g"),
        pl.lit(None, dtype=pl.String).alias("alpha_per_c"),
        note.alias("notes"),
    )
    out.write_csv(a.out)
    print(f"wrote {a.out}: {out.height} rows, {out['flask_id'].n_unique()} flasks")
    if skipped.len():
        print(f"skipped (no masses yet): {', '.join(skipped.to_list())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
