"""Read/validate calibration input CSVs and write results.

Input is a long-format CSV, one row per fill/weigh replicate, typically
exported from Google Sheets (File > Download > CSV). Problems are reported,
never silently repaired.
"""

from dataclasses import dataclass
from pathlib import Path

import polars as pl

REQUIRED = [
    "flask_id",
    "replicate",
    "m_empty_g",
    "m_full_g",
    "t_water_c",
    "t_air_c",
    "p_air_hpa",
    "rh_pct",
]
OPTIONAL = [
    "session",
    "datetime_utc",
    "operator",
    "balance_id",
    "check_mass_cert_g",
    "check_mass_reading_g",
    "alpha_per_c",
    "notes",
]
COLUMNS = [
    "flask_id",
    "replicate",
    "session",
    "datetime_utc",
    "operator",
    "balance_id",
    "m_empty_g",
    "m_full_g",
    "t_water_c",
    "t_air_c",
    "p_air_hpa",
    "rh_pct",
    "check_mass_cert_g",
    "check_mass_reading_g",
    "alpha_per_c",
    "notes",
]
FLOAT_COLS = [
    "m_empty_g",
    "m_full_g",
    "t_water_c",
    "t_air_c",
    "p_air_hpa",
    "rh_pct",
    "check_mass_cert_g",
    "check_mass_reading_g",
    "alpha_per_c",
]
_ID_COLS = ("flask_id", "replicate", "session")
# Written when a flask is filled (capture --stage full); a row with a tare but
# none of these is a replicate not filled yet (rolling schedule).
_FILL_COLS = ("m_full_g", "t_water_c", "t_air_c", "p_air_hpa", "rh_pct", "datetime_utc")
STRING_COLS = ["flask_id", "session", "operator", "balance_id", "notes"]

# Plausibility limits: (column, low, high, message)
RANGES = [
    ("t_water_c", 15.0, 30.0, "water temperature outside 15-30 degC"),
    ("t_air_c", 15.0, 30.0, "air temperature outside 15-30 degC"),
    ("p_air_hpa", 900.0, 1100.0, "pressure outside 900-1100 hPa (units must be hPa)"),
    ("rh_pct", 0.0, 100.0, "RH outside 0-100 %"),
]


class ValidationError(ValueError):
    """Raised when the input cannot be used; message lists every problem."""


@dataclass
class Issue:
    level: str  # "error" or "warning"
    row: int | None  # spreadsheet row number (header = row 1)
    message: str
    # the message without row-specific values; row warnings that share it are
    # listed together by summarize_issues()
    kind: str | None = None

    def __str__(self) -> str:
        where = f"row {self.row}: " if self.row is not None else ""
        return f"{self.level.upper()}: {where}{self.message}"


def summarize_issues(issues: list[Issue], df: pl.DataFrame) -> list[str]:
    """One line per general issue; row warnings of one kind are combined.

    For each kind, the flasks are listed by measurement date (UTC date of
    ``datetime_utc``, else the ``session`` label), with the replicates named
    when only some of a flask's replicates that day are affected. ``df`` is
    the frame returned by ``read_input``.
    """
    day = pl.coalesce(
        pl.col("datetime_utc").dt.date().cast(pl.String), pl.col("session")
    ).fill_null("no date")
    rows = df.select("sheet_row", "flask_id", "replicate", day.alias("day"))
    lines: list[str] = []
    grouped: dict[str, list[int]] = {}
    for i in issues:
        if i.kind is None or i.row is None:
            lines.append(str(i))
        else:
            grouped.setdefault(i.kind, []).append(i.row)
    for kind, hit in grouped.items():
        lines.append(f"WARNING: {kind} ({len(hit)} row(s)):")
        sel = rows.filter(pl.col("sheet_row").is_in(hit))
        for (d,), g in sorted(
            sel.group_by("day"), key=lambda kv: (kv[0][0] == "no date", kv[0][0])
        ):
            flasks = []
            for f in sorted(g["flask_id"].unique()):
                reps = sorted(g.filter(pl.col("flask_id") == f)["replicate"])
                n_day = rows.filter(
                    (pl.col("flask_id") == f) & (pl.col("day") == d)
                ).height
                part = "" if len(reps) == n_day else f" (r{','.join(map(str, reps))})"
                flasks.append(f"{f}{part}")
            lines.append(f"  {d}: {', '.join(flasks)}")
    return lines


def template(
    path: str | Path, flask_ids: list[str] | None = None, replicates: int = 1
) -> Path:
    """Write an input CSV with the expected headers.

    With ``flask_ids``, pre-fill one row per flask per replicate, ordered by
    replicate so each round (ideally one session/day) is a contiguous block.
    """
    path = Path(path)
    rows = [
        {"flask_id": f, "replicate": str(r)}
        for r in range(1, replicates + 1)
        for f in (flask_ids or [])
    ]
    df = pl.DataFrame(rows, schema={c: pl.String for c in COLUMNS})
    df.write_csv(path)
    return path


def read_input(
    path: str | Path,
    net_mass_range_g: tuple[float, float] | None = None,
    max_water_air_dt_c: float = 1.0,
) -> tuple[pl.DataFrame, list[Issue]]:
    """Read and validate an input CSV.

    ``net_mass_range_g`` defaults to +/-3 % around the file's median net mass.
    Returns the typed frame and a list of warnings. Raises
    :class:`ValidationError` listing all errors if any are found.
    """
    raw = pl.read_csv(path, infer_schema=False)
    raw = raw.rename({c: c.strip() for c in raw.columns})
    raw = raw.with_columns(pl.col(pl.String).str.strip_chars())
    raw = raw.with_columns(
        pl.when(pl.col(c) == "").then(None).otherwise(pl.col(c)).alias(c)
        for c in raw.columns
    )
    raw = raw.with_row_index("sheet_row", 2)
    data_cols = [c for c in raw.columns if c != "sheet_row"]
    raw = raw.filter(~pl.all_horizontal(pl.col(data_cols).is_null()))

    issues: list[Issue] = []
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValidationError(f"missing required column(s): {', '.join(missing)}")

    # Pre-filled template rows (only flask_id/replicate, no readings yet) are
    # skipped so a partly completed sheet can be computed.
    measured_cols = [c for c in raw.columns if c not in ("sheet_row", *_ID_COLS)]
    pending = raw.filter(pl.all_horizontal(pl.col(measured_cols).is_null()))
    raw = raw.filter(~pl.all_horizontal(pl.col(measured_cols).is_null()))
    if pending.height:
        issues.append(
            Issue(
                "warning",
                None,
                f"skipped {pending.height} row(s) with no readings yet "
                f"(e.g. {pending['flask_id'][0]} replicate {pending['replicate'][0]})",
            )
        )
    # Tared but not filled yet: the dry weighing is done on day 1 for every
    # replicate, the fills on later days.
    fill_cols = [c for c in _FILL_COLS if c in raw.columns]
    tared = pl.col("m_empty_g").is_not_null() & pl.all_horizontal(
        pl.col(fill_cols).is_null()
    )
    unfilled = raw.filter(tared)
    raw = raw.filter(~tared)
    if unfilled.height:
        issues.append(
            Issue(
                "warning",
                None,
                f"skipped {unfilled.height} tared row(s) not filled yet "
                f"(e.g. {unfilled['flask_id'][0]} replicate {unfilled['replicate'][0]})",
            )
        )
    unknown = [c for c in data_cols if c not in COLUMNS]
    if unknown:
        issues.append(
            Issue("warning", None, f"ignoring unknown column(s): {', '.join(unknown)}")
        )
    for c in COLUMNS:
        if c not in raw.columns:
            raw = raw.with_columns(pl.lit(None, dtype=pl.String).alias(c))

    # Numeric casts: report anything that does not parse.
    df = raw.with_columns(
        [pl.col(c).cast(pl.Float64, strict=False).alias(c) for c in FLOAT_COLS]
        + [pl.col("replicate").cast(pl.Int64, strict=False)]
        + [
            pl.col("datetime_utc")
            .str.to_datetime(strict=False, time_zone="UTC")
            .alias("datetime_utc")
        ]
    )
    for c in [*FLOAT_COLS, "replicate", "datetime_utc"]:
        mask = df[c].is_null() & raw[c].is_not_null()
        for r, v in zip(raw["sheet_row"].filter(mask), raw[c].filter(mask)):
            if c == "datetime_utc":
                issues.append(
                    Issue(
                        "warning",
                        r,
                        f"{c} value {v!r} is not a valid date",
                        kind="datetime_utc is not a valid date",
                    )
                )
            else:
                issues.append(
                    Issue("error", r, f"{c} value {v!r} is not a valid number")
                )

    for c in REQUIRED:
        for r in df.filter(pl.col(c).is_null() & raw[c].is_null())["sheet_row"]:
            issues.append(Issue("error", r, f"missing {c}"))

    dup = df.filter(
        pl.struct("flask_id", "replicate").is_duplicated()
        & pl.col("flask_id").is_not_null()
    )
    for r, f, rep in dup.select("sheet_row", "flask_id", "replicate").iter_rows():
        issues.append(Issue("error", r, f"duplicate flask_id/replicate {f}/{rep}"))

    for c, lo, hi, msg in RANGES:
        for r, v in (
            df.filter((pl.col(c) < lo) | (pl.col(c) > hi))
            .select("sheet_row", c)
            .iter_rows()
        ):
            issues.append(Issue("error", r, f"{msg} ({v})"))

    net = df.with_columns(net=pl.col("m_full_g") - pl.col("m_empty_g"))
    if net_mass_range_g is None:
        # flask size varies between batches: flag rows far from the file median
        med = net["net"].median()
        lo, hi = (round(med * 0.97, 1), round(med * 1.03, 1)) if med else (0, 1e9)
    else:
        lo, hi = net_mass_range_g
    for r, v in (
        net.filter((pl.col("net") < lo) | (pl.col("net") > hi))
        .select("sheet_row", "net")
        .iter_rows()
    ):
        issues.append(
            Issue(
                "warning",
                r,
                f"net water mass {v:.3f} g outside {lo}-{hi} g",
                kind=f"net water mass outside {lo}-{hi} g",
            )
        )

    for r, tw, ta in (
        df.filter((pl.col("t_water_c") - pl.col("t_air_c")).abs() > max_water_air_dt_c)
        .select("sheet_row", "t_water_c", "t_air_c")
        .iter_rows()
    ):
        issues.append(
            Issue(
                "warning",
                r,
                f"water ({tw} degC) and air ({ta} degC) differ by >"
                f"{max_water_air_dt_c} degC; flask/water may not be equilibrated",
                kind=f"water and air differ by >{max_water_air_dt_c} degC; "
                "flask/water may not be equilibrated",
            )
        )

    half_check = df.filter(
        pl.col("check_mass_cert_g").is_null()
        != pl.col("check_mass_reading_g").is_null()
    )
    for r in half_check["sheet_row"]:
        issues.append(
            Issue(
                "warning",
                r,
                "only one of check_mass_cert_g/reading_g given; k_bal=1",
                kind="only one of check_mass_cert_g/reading_g given; k_bal=1",
            )
        )

    no_session = df.filter(
        pl.col("session").is_null() & pl.col("datetime_utc").is_null()
    )
    for r in no_session["sheet_row"]:
        issues.append(
            Issue(
                "warning",
                r,
                "no session or datetime_utc; row left out of the session analysis",
                kind="no session or datetime_utc; left out of the session analysis",
            )
        )

    errors = [i for i in issues if i.level == "error"]
    if errors:
        raise ValidationError("\n".join(str(i) for i in sorted(errors, key=_key)))
    return df.select("sheet_row", *COLUMNS), sorted(issues, key=_key)


def _key(i: Issue) -> int:
    return i.row or 0


def write_outputs(
    replicates: pl.DataFrame,
    flasks: pl.DataFrame,
    outdir: str | Path,
    stem: str,
    parquet: bool = True,
    sessions: pl.DataFrame | None = None,
) -> list[Path]:
    """Write ``<stem>_replicates``, ``_flasks`` (and ``_sessions``) as CSV/Parquet."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    tables = [("replicates", replicates), ("flasks", flasks)]
    if sessions is not None:
        tables.append(("sessions", sessions))
    for name, df in tables:
        csv = outdir / f"{stem}_{name}.csv"
        _for_csv(df).write_csv(csv)
        paths.append(csv)
        if parquet:
            pq = outdir / f"{stem}_{name}.parquet"
            df.write_parquet(pq)
            paths.append(pq)
    return paths


def _for_csv(df: pl.DataFrame) -> pl.DataFrame:
    """Round for human-readable CSV; Parquet keeps full precision."""
    rounding = {
        "_ml": 5,
        "rho_w_kgm3": 5,
        "rho_a_kgm3": 6,
        "buoyancy_factor": 8,
        "k_bal": 8,
        "pct": 5,
        "p_value": 4,
    }
    exprs = []
    for c, dt in df.schema.items():
        if dt == pl.Float64:
            for suffix, nd in rounding.items():
                if c.endswith(suffix):
                    exprs.append(pl.col(c).round(nd))
                    break
    out = df.with_columns(exprs) if exprs else df
    return out.with_columns(pl.col(pl.Datetime).dt.to_string("%Y-%m-%dT%H:%M:%SZ"))
