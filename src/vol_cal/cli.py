"""Command-line interface: ``vol-cal template|compute|capture``."""

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from vol_cal.io import ValidationError, read_input, template, write_outputs
from vol_cal.pipeline import Config, calibrate


def _compute(a: argparse.Namespace) -> int:
    try:
        df, issues = read_input(a.input, max_water_air_dt_c=a.max_water_air_dt)
    except ValidationError as e:
        print(f"Input has errors; nothing written.\n{e}", file=sys.stderr)
        return 1
    for i in issues:
        print(i, file=sys.stderr)
    cfg = Config(
        alpha_default=a.alpha,
        air_saturated=not a.air_free_water,
        air_method=a.air_method,
        max_range_ml=a.max_range,
        max_expanded_u_ml=a.max_u,
    )
    rep, flasks = calibrate(df, cfg)
    stem = a.stem or Path(a.input).stem
    paths = write_outputs(rep, flasks, a.outdir, stem, parquet=not a.no_parquet)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, fmt_str_lengths=60):
        print(
            flasks.select(
                "flask_id",
                "n",
                pl.col("v20_mean_ml").round(4),
                pl.col("sd_ml").round(4),
                pl.col("U_expanded_ml").round(4),
                "qc_flags",
            )
        )
    s_p, dof = flasks["pooled_sd_ml"][0], flasks["pooled_dof"][0]
    print(f"pooled repeatability s_p = {s_p:.4f} mL (dof {dof})")
    n_fail = flasks.filter(~pl.col("qc_pass")).height
    print(f"{n_fail} of {flasks.height} flasks flagged")
    for p in paths:
        print(f"wrote {p}")
    return 0


def _template(a: argparse.Namespace) -> int:
    if Path(a.output).exists() and not a.force:
        print(f"{a.output} exists; use --force to overwrite", file=sys.stderr)
        return 1
    print(f"wrote {template(a.output)}")
    return 0


def _ask(prompt: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default else ""
    v = input(f"{prompt}{suffix}: ").strip()
    return v or (default or "")


def _capture(a: argparse.Namespace) -> int:
    from vol_cal.balance import BalanceError, MettlerBalance, upsert_reading

    bal = MettlerBalance(a.port, baudrate=a.baud)
    try:
        try:
            serial_no = bal.serial_number()
        except BalanceError as e:
            print(f"could not read serial number ({e})", file=sys.stderr)
            serial_no = ""
        print(f"connected to balance {serial_no or '(unknown)'} on {a.port}")
        env: dict[str, str] = {}
        if a.stage == "full":
            print("Lab conditions for this session (recorded on every row):")
            env = {
                "t_air_c": _ask("  air temperature, degC"),
                "p_air_hpa": _ask("  barometric pressure, hPa"),
                "rh_pct": _ask("  relative humidity, %"),
            }
        rep_default = "1"
        t_water = None
        while True:
            fid = _ask("\nflask_id (blank to finish)")
            if not fid:
                break
            rep = int(_ask("replicate", rep_default))
            rep_default = str(rep)
            if a.stage == "full":
                t_water = _ask("water temperature at fill, degC", t_water)
            input(f"place {fid} ({a.stage}) on the pan, close doors, press Enter...")
            try:
                r = bal.weigh_stable()
            except BalanceError as e:
                print(f"  NOT recorded: {e}")
                continue
            col = "m_empty_g" if a.stage == "empty" else "m_full_g"
            values = {col: f"{r.value}", "balance_id": serial_no or None}
            if a.operator:
                values["operator"] = a.operator
            if a.stage == "full":
                values |= env | {
                    "t_water_c": t_water,
                    "datetime_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            upsert_reading(a.csv, (fid, rep), values)
            print(f"  {fid} rep {rep} {col} = {r.value} g  -> {a.csv}")
    finally:
        bal.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vol-cal", description="Gravimetric calibration of Winkler flasks"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("template", help="write a blank input CSV")
    t.add_argument("output", nargs="?", default="calibration_input.csv")
    t.add_argument("--force", action="store_true")
    t.set_defaults(func=_template)

    c = sub.add_parser("compute", help="compute volumes from an input CSV")
    c.add_argument("input")
    c.add_argument("-o", "--outdir", default="out")
    c.add_argument("--stem", help="output file prefix (default: input name)")
    c.add_argument("--no-parquet", action="store_true")
    c.add_argument(
        "--alpha", type=float, default=1.0e-5, help="glass cubical expansion, /degC"
    )
    c.add_argument("--air-method", choices=["cipm2007", "jones"], default="cipm2007")
    c.add_argument(
        "--air-free-water",
        action="store_true",
        help="use air-free water density (default: air-saturated)",
    )
    c.add_argument("--max-range", type=float, default=0.010, help="QC limit, mL")
    c.add_argument("--max-u", type=float, default=0.010, help="QC limit on U, mL")
    c.add_argument("--max-water-air-dt", type=float, default=1.0, help="degC")
    c.set_defaults(func=_compute)

    k = sub.add_parser("capture", help="log weights from a Mettler balance (MT-SICS)")
    k.add_argument("csv", help="input CSV to create/append to")
    k.add_argument("--port", required=True, help="e.g. /dev/cu.usbserial-XXXX")
    k.add_argument("--baud", type=int, default=9600)
    k.add_argument("--stage", choices=["empty", "full"], required=True)
    k.add_argument("--operator")
    k.set_defaults(func=_capture)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
