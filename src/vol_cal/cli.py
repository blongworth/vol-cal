"""Command-line interface: ``vol-cal template|compute|capture|check|ruuvi``."""

import argparse
import sys
from dataclasses import fields, replace
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from vol_cal.io import (
    ValidationError,
    read_input,
    summarize_issues,
    template,
    write_outputs,
)
from vol_cal.pipeline import Config, analyze_sessions, calibrate, range_failures
from vol_cal.uncertainty import TypeB


def _compute(a: argparse.Namespace) -> int:
    try:
        df, issues = read_input(
            a.input,
            net_mass_range_g=tuple(a.net_mass_range) if a.net_mass_range else None,
            max_water_air_dt_c=a.max_water_air_dt,
        )
    except ValidationError as e:
        print(f"Input has errors; nothing written.\n{e}", file=sys.stderr)
        return 1
    for line in summarize_issues(issues, df):
        print(line, file=sys.stderr)
    cfg = Config(
        alpha_default=a.alpha,
        air_saturated=not a.air_free_water,
        air_method=a.air_method,
        max_rsd_pct=a.max_rsd,
        max_range_ml=a.max_range,
        max_expanded_u_ml=a.max_u,
        exclude_sessions=tuple(a.exclude_session),
        typeb=_typeb(a.typeb),
    )
    rep, flasks = calibrate(df, cfg)
    sa = analyze_sessions(rep, cfg)
    stem = a.stem or Path(a.input).stem
    paths = write_outputs(
        rep,
        flasks,
        a.outdir,
        stem,
        parquet=not a.no_parquet,
        sessions=sa.effects if sa else None,
    )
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
    excl = flasks["pooled_excludes"][0]
    print(
        f"pooled repeatability s_p = {s_p:.4f} mL (dof {dof}; "
        f"excluded: {excl or 'none'})"
    )
    n_range = len(range_failures(rep.filter(~pl.col("session_excluded")), cfg))
    if n_range and not excl:
        print(
            f"WARNING: {n_range} of {flasks.height} flasks exceed the replicate range "
            "limit. That is too many to be isolated bad fills, so all flasks are "
            "pooled and the scatter counts toward every flask's uncertainty. "
            "Check the fill/stopper/wipe technique and the water temperature measurement."
        )
    n_fail = flasks.filter(~pl.col("qc_pass")).height
    print(f"{n_fail} of {flasks.height} flasks flagged")
    _print_sessions(sa, cfg)
    for p in paths:
        print(f"wrote {p}")
    return 0


def _typeb(pairs: list[str]) -> TypeB:
    """Parse repeated ``--typeb name=value`` into a TypeB."""
    names = {f.name for f in fields(TypeB)}
    kw = {}
    for item in pairs:
        name, _, value = item.partition("=")
        if name not in names or not value:
            raise SystemExit(
                f"--typeb {item!r}: expected name=value, name one of {sorted(names)}"
            )
        kw[name] = float(value)
    return replace(TypeB(), **kw)


def _print_sessions(sa, cfg: Config) -> None:
    if cfg.exclude_sessions:
        print(f"excluded sessions: {', '.join(cfg.exclude_sessions)}")
    if sa is None:
        print(
            "session analysis: not possible (need >=2 sessions linked by shared flasks)"
        )
        return
    print(
        f"\nsessions: repeatability s_r = {sa.s_repeat_ml:.4f} mL (dof {sa.dof_repeat}), "
        f"between-session s_s = {sa.s_session_ml:.4f} mL, "
        f"session effect p = {sa.f_p_value:.2g}"
    )
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        print(
            sa.effects.select(
                "session",
                "n_flasks",
                pl.col("offset_ml").round(4),
                pl.col("se_ml").round(4),
                pl.col("z").round(1),
                "status",
            )
        )
    if sa.dropped_sessions:
        print(
            "WARNING: sessions sharing no flasks with the rest were left out: "
            + ", ".join(sa.dropped_sessions)
        )
    bad = sa.effects.filter(pl.col("status") == "action")["session"].to_list()
    if bad:
        print(
            f"WARNING: session(s) {', '.join(bad)} out of control (|z| > 3). "
            "Investigate (thermometer, balance, water) and, if there is a cause, "
            "re-run with --exclude-session."
        )


def _template(a: argparse.Namespace) -> int:
    if Path(a.output).exists() and not a.force:
        print(f"{a.output} exists; use --force to overwrite", file=sys.stderr)
        return 1
    if len(set(a.flasks)) != len(a.flasks):
        print("duplicate flask IDs in --flasks", file=sys.stderr)
        return 1
    path = template(a.output, a.flasks, a.replicates)
    n = len(a.flasks) * a.replicates
    print(f"wrote {path}" + (f" ({n} rows)" if n else ""))
    return 0


def _ask(prompt: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default else ""
    v = input(f"{prompt}{suffix}: ").strip()
    return v or (default or "")


RESTART = "r"  # typed at a capture prompt: start the current flask again


class _Restart(Exception):
    """The operator typed RESTART: discard this flask's entries and start over."""


def _ask_step(prompt: str, default: str | None = None) -> str:
    """Like _ask, but typing RESTART restarts the current flask."""
    v = _ask(prompt, default)
    if v.lower() == RESTART:
        raise _Restart
    return v


def _ask_number(prompt: str) -> str:
    """Ask until a number is typed; no default, so every value is entered fresh.

    Typing RESTART restarts the current flask.
    """
    while True:
        v = _ask_step(prompt)
        try:
            float(v)
        except ValueError:
            print(f"  {v!r} is not a number" if v else "  required")
            continue
        return v


def _open_env(a: argparse.Namespace):
    """Open the air sensor (DPS310 logger or RuuviTag) for a full-stage capture."""
    if a.stage != "full" or not (a.env_port or a.ruuvi):
        return None
    from vol_cal.envsensor import EnvSensor, EnvSensorError

    if a.ruuvi:
        from vol_cal.ruuvi import RuuviTag

        auto = a.ruuvi == "auto"
        try:
            env = RuuviTag(None if auto else a.ruuvi, window_s=a.ruuvi_window)
        except ValueError as e:  # e.g. a typo in the MAC
            raise SystemExit(f"--ruuvi: {e}") from e
        where = "Bluetooth"
        if auto:
            print("looking for a RuuviTag (20 s) ...")
            try:
                env.autodetect()
            except EnvSensorError as e:
                env.close()
                raise SystemExit(f"RuuviTag autodetect failed: {e}") from e
            print(f"found RuuviTag {env.mac}")
        print(f"listening for RuuviTag {env.mac} ...")
    else:
        env, where = EnvSensor(a.env_port), a.env_port
    try:
        ident = env.ident()
    except EnvSensorError as e:
        env.close()
        raise SystemExit(f"air sensor on {where} did not answer: {e}") from e
    print(f"connected to air sensor {ident} on {where}")
    return env


def _air_values(env) -> dict[str, str]:
    """Air T, P (and RH) for this row: from the sensor, or typed if it fails."""
    from vol_cal.envsensor import EnvSensorError

    has_rh = getattr(env, "provides_rh", False)
    try:
        e = env.read()
    except EnvSensorError as err:
        print(f"  air sensor: {err}; enter the values by hand")
        values = {
            "t_air_c": _ask_number("  air temperature, degC"),
            "p_air_hpa": _ask_number("  barometric pressure, hPa"),
        }
        if has_rh:
            values["rh_pct"] = _ask_number("  relative humidity, %")
        return values
    span = f", {e.span_s} s mean" if e.span_s else f", mean of {e.n}"
    rh = f", {e.rh_pct} %RH" if e.rh_pct is not None else ""
    print(f"  air {e.t_air_c} degC, {e.p_air_hpa} hPa{rh} (sensor{span})")
    values = {"t_air_c": e.t_air_c, "p_air_hpa": e.p_air_hpa}
    if e.rh_pct is not None:
        values["rh_pct"] = e.rh_pct
    return values


def _capture(a: argparse.Namespace) -> int:
    from vol_cal.balance import BalanceError, MettlerBalance, upsert_reading

    if a.ruuvi and a.rh_pct is not None:
        print(
            "--rh-pct can't be used with --ruuvi (the tag measures RH)", file=sys.stderr
        )
        return 2
    bal = MettlerBalance(a.port, baudrate=a.baud)
    env_dev = None
    saved = 0  # readings written this run
    try:
        try:
            serial_no = bal.serial_number()
        except BalanceError as e:
            print(f"could not read serial number ({e})", file=sys.stderr)
            serial_no = ""
        print(f"connected to balance {serial_no or '(unknown)'} on {a.port}")
        env_dev = _open_env(a)
        env: dict[str, str] = {}
        if a.stage == "full":
            print("Lab conditions for this session (recorded on every row):")
            if env_dev is None:
                env = {
                    "t_air_c": _ask("  air temperature, degC"),
                    "p_air_hpa": _ask("  barometric pressure, hPa"),
                }
            else:
                print("  air temperature and pressure: read from the sensor per flask")
            if getattr(env_dev, "provides_rh", False):
                print("  relative humidity: read from the sensor per flask")
            elif a.rh_pct is not None:
                print(f"  relative humidity, %: {a.rh_pct:g} (from --rh-pct)")
                env["rh_pct"] = f"{a.rh_pct:g}"
            else:
                env["rh_pct"] = _ask("  relative humidity, %")
        print(
            f"\nType {RESTART!r} at any prompt to restart the current flask "
            f"(nothing is recorded); {RESTART!r} at the flask_id prompt re-measures "
            "the last flask recorded."
        )
        col = "m_empty_g" if a.stage == "empty" else "m_full_g"
        rep_default = "1"
        last: tuple[str, int] | None = None  # last flask recorded this run
        retry: tuple[str, int] | None = None  # flask to start again after a restart
        while True:
            if retry is not None:
                fid, rep = retry
                retry = None
                print(f"\nrestarting {fid} rep {rep} (nothing recorded)")
            else:
                fid = _ask(f"\nflask_id (blank to finish, {RESTART} = redo last)")
                if not fid:
                    break
                if fid.lower() == RESTART:
                    if last is None:
                        print("  nothing recorded yet in this run")
                        continue
                    fid, rep = last
                    print(
                        f"re-measuring {fid} rep {rep}; the new values replace the old"
                    )
                else:
                    rep = _ask_replicate(rep_default)
                    if rep is None:  # RESTART at the replicate prompt: re-enter flask
                        continue
                    rep_default = str(rep)
                    if not _confirm_overwrite(a.csv, (fid, rep), col):
                        continue
            try:
                values = _measure(a, bal, env, env_dev, fid, rep, col, serial_no)
            except _Restart:
                retry = (fid, rep)
                continue
            if values is None:  # unstable/overload: not recorded
                continue
            upsert_reading(a.csv, (fid, rep), values)
            saved += 1
            last = (fid, rep)
            print(f"  {fid} rep {rep} {col} = {values[col]} g  -> {a.csv}")
            if env_dev is not None:
                _show(env_dev, f"{fid} r{rep} {values[col]} g")
    except (KeyboardInterrupt, EOFError) as e:
        how = "interrupted" if isinstance(e, KeyboardInterrupt) else "end of input"
        print(
            f"\n{how}: {saved} reading(s) saved to {a.csv} this run; "
            "the flask in progress (if any) was not recorded."
        )
        return 130 if isinstance(e, KeyboardInterrupt) else 0
    finally:
        bal.close()
        if env_dev is not None:
            env_dev.close()
    return 0


def _ask_replicate(default: str) -> int | None:
    """Replicate number, or None if RESTART was typed."""
    while True:
        v = _ask("replicate", default)
        if v.lower() == RESTART:
            return None
        try:
            return int(v)
        except ValueError:
            print(f"  {v!r} is not a whole number")


def _confirm_overwrite(csv: str, key: tuple[str, int], col: str) -> bool:
    """If this flask/replicate already has a reading, ask before replacing it."""
    from vol_cal.balance import read_value

    old = read_value(csv, key, col)
    if old is None:
        return True
    ans = _ask(f"  {key[0]} rep {key[1]} already has {col} = {old}; replace? [y/N]")
    return ans.lower() in {"y", "yes"}


def _measure(a, bal, env, env_dev, fid, rep, col, serial_no) -> dict | None:
    """Prompts and weighing for one flask. Raises _Restart; None if not recorded."""
    from vol_cal.balance import BalanceError

    t_water = None
    if a.stage == "full":
        t_water = _ask_number("water temperature at stoppering, degC")
    _ask_step(f"place {fid} ({a.stage}) on the pan, close doors, press Enter")
    try:
        r = bal.weigh_stable()
    except BalanceError as e:
        print(f"  NOT recorded: {e}")
        return None
    values = {col: r.text, "balance_id": serial_no or None}
    if a.operator:
        values["operator"] = a.operator
    if a.stage == "full":
        air = _air_values(env_dev) if env_dev is not None else {}
        values |= (
            env
            | air
            | {
                "t_water_c": t_water,
                "datetime_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
    return values


def _show(env_dev, text: str) -> None:
    from vol_cal.envsensor import EnvSensorError

    if not hasattr(env_dev, "show"):  # e.g. RuuviTag: no display
        return
    try:
        env_dev.show(text)
    except EnvSensorError as e:
        print(f"  (display not updated: {e})")


def _check(a: argparse.Namespace) -> int:
    """Weigh dry check flasks and log them with the offset from their tare."""
    from vol_cal.balance import (
        BalanceError,
        MettlerBalance,
        append_check,
        reference_dry_weights,
    )

    ref = (
        reference_dry_weights(a.datasheet)
        if a.datasheet and Path(a.datasheet).exists()
        else {}
    )
    if not ref:
        print(f"no reference dry weights ({a.datasheet}): offsets not shown")
    bal = MettlerBalance(a.port, baudrate=a.baud)
    env = None
    offsets = []
    try:
        serial_no = bal.serial_number()
        print(f"connected to balance {serial_no} on {a.port}")
        # the air sensor setup is capture's; it opens one only for the full stage
        env = _open_env(argparse.Namespace(**vars(a), stage="full"))
        for fid in a.flasks:
            if _ask(f"place {fid} on the pan, close doors, Enter (s = skip)") == "s":
                continue
            try:
                r = bal.weigh_stable()
            except BalanceError as e:
                print(f"  {fid}: {e}; skipped")
                continue
            now = datetime.now(UTC)
            row = {
                "date": now.strftime("%Y-%m-%d"),
                "time_utc": now.strftime("%H:%M:%S"),
                "flask_id": fid,
                "reading_g": r.text,
                "condition": a.condition,
                "operator": a.operator,
                "balance_id": serial_no,
                "notes": a.notes,
            }
            if env is not None:
                row |= _air_values(env)
            append_check(a.csv, row)
            if fid in ref:
                off = 1000 * (r.value - ref[fid])
                offsets.append(off)
                print(f"  {fid} {r.text} g ({off:+.1f} mg vs {ref[fid]:.4f})")
            else:
                print(f"  {fid} {r.text} g (no reference dry weight)")
    finally:
        bal.close()
        if env is not None:
            env.close()
    if offsets:
        print(
            f"mean offset {sum(offsets) / len(offsets):+.1f} mg ({len(offsets)} flasks)"
        )
        if len(offsets) > 1:
            print(
                "  all off by the same amount: balance (re-zero / adjust); "
                "scattered: the flasks"
            )
    print(f"saved to {a.csv}")
    return 0


def _ruuvi(a: argparse.Namespace) -> int:
    import time

    from vol_cal.envsensor import EnvSensorError
    from vol_cal.ruuvi import RuuviTag, scan

    if not a.mac:
        print(f"listening for RuuviTags (format 5) for {a.seconds:g} s ...")
        found = scan(a.seconds)
        if not found:
            print("none heard (in range? Bluetooth allowed for this terminal app?)")
            return 1
        for mac, (rssi, s) in sorted(found.items()):
            print(
                f"{mac}  {rssi:4d} dBm  {s.t_air_c:.3f} degC  {s.rh_pct:.2f} %RH  "
                f"{s.p_air_hpa:.2f} hPa  battery {s.battery_mv} mV"
            )
        return 0
    tag = RuuviTag(a.mac, window_s=a.window, min_samples=1)
    try:
        print(f"connected to {tag.ident(a.seconds)}; Ctrl-C to stop")
        while True:
            time.sleep(a.interval)
            try:
                e = tag.read()
            except EnvSensorError as err:
                print(f"  {err}")
                continue
            s = tag.latest()
            print(
                f"mean {e.t_air_c} degC  {e.rh_pct} %RH  {e.p_air_hpa} hPa "
                f"(n={e.n}, {e.span_s} s)   latest seq {s.seq}, "
                f"battery {s.battery_mv} mV"
            )
    except EnvSensorError as err:
        print(err, file=sys.stderr)
        return 1
    finally:
        tag.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vol-cal", description="Gravimetric calibration of Winkler flasks"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("template", help="write a blank input CSV")
    t.add_argument("output", nargs="?", default="calibration_input.csv")
    t.add_argument("--force", action="store_true")
    t.add_argument("--flasks", nargs="+", default=[], help="pre-fill these flask IDs")
    t.add_argument(
        "--replicates", type=int, default=3, help="rows per flask (default 3)"
    )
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
    c.add_argument(
        "--max-rsd",
        type=float,
        default=0.01,
        help="QC spec, %% RSD (DOE SOP 13: 0.01); sets the range and U limits",
    )
    c.add_argument("--max-range", type=float, help="absolute range limit, mL")
    c.add_argument("--max-u", type=float, help="absolute limit on U, mL")
    c.add_argument("--max-water-air-dt", type=float, default=1.0, help="degC")
    c.add_argument(
        "--net-mass-range",
        type=float,
        nargs=2,
        metavar=("LO", "HI"),
        help="warn outside this net water mass, g (default: median +/-3 %%)",
    )
    c.add_argument(
        "--typeb",
        action="append",
        default=[],
        metavar="NAME=U",
        help="override a Type B standard uncertainty, e.g. p_air_hpa=2; repeatable",
    )
    c.add_argument(
        "--exclude-session",
        action="append",
        default=[],
        metavar="SESSION",
        help="drop a session (label or UTC date) from the statistics; repeatable",
    )
    c.set_defaults(func=_compute)

    k = sub.add_parser("capture", help="log weights from a Mettler balance (MT-SICS)")
    k.add_argument("csv", help="input CSV to create/append to")
    k.add_argument("--port", required=True, help="e.g. /dev/cu.usbserial-XXXX")
    k.add_argument("--baud", type=int, default=9600)
    k.add_argument("--stage", choices=["empty", "full"], required=True)
    k.add_argument("--operator")
    air = k.add_mutually_exclusive_group()
    air.add_argument(
        "--env-port",
        help="DPS310 air logger data port; reads air T and P at each full weighing",
    )
    air.add_argument(
        "--ruuvi",
        nargs="?",
        const="auto",
        metavar="MAC",
        help="read air T, P and RH from a RuuviTag over Bluetooth at each full "
        "weighing; without MAC, use the one tag in range",
    )
    k.add_argument(
        "--ruuvi-window",
        type=float,
        default=90.0,
        metavar="S",
        help="RuuviTag averaging window, s (default 90)",
    )
    k.add_argument(
        "--rh-pct", type=float, help="lab relative humidity, %% (otherwise prompted)"
    )
    k.set_defaults(func=_capture)

    ch = sub.add_parser(
        "check", help="weigh dry check flasks to check the balance between days"
    )
    ch.add_argument(
        "csv",
        nargs="?",
        default="data/balance_checks.csv",
        help="check-weight CSV to append to (default data/balance_checks.csv)",
    )
    ch.add_argument("--port", required=True, help="e.g. /dev/cu.usbserial-XXXX")
    ch.add_argument("--baud", type=int, default=9600)
    ch.add_argument(
        "--datasheet",
        default="data/ooi_winkler_flask_cal.csv",
        help="calibration CSV with the flasks' tares, for the offsets",
    )
    ch.add_argument("--flasks", nargs="+", default=["A-13", "A-14", "A-15"])
    ch.add_argument("--condition", default="as stored", help='e.g. "after oven dry"')
    ch.add_argument("--operator", default="")
    ch.add_argument("--notes", default="")
    chair = ch.add_mutually_exclusive_group()
    chair.add_argument("--env-port", help="DPS310 air logger data port")
    chair.add_argument(
        "--ruuvi",
        nargs="?",
        const="auto",
        metavar="MAC",
        help="read air T, P and RH from a RuuviTag (without MAC: the one in range)",
    )
    ch.add_argument("--ruuvi-window", type=float, default=90.0, metavar="S")
    ch.set_defaults(func=_check)

    r = sub.add_parser(
        "ruuvi", help="list RuuviTags nearby, or show one tag's readings"
    )
    r.add_argument("--mac", help="show this tag's readings (default: list tags)")
    r.add_argument(
        "--seconds", type=float, default=30.0, help="scan / first-contact time, s"
    )
    r.add_argument(
        "--interval", type=float, default=5.0, help="with --mac: print every S s"
    )
    r.add_argument("--window", type=float, default=90.0, help="with --mac: mean, s")
    r.set_defaults(func=_ruuvi)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.func(a)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
