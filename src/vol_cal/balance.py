"""Mettler Toledo balance interface via MT-SICS (level 0) over serial/USB.

Requires the optional extra: ``uv sync --extra balance``.

Balance setup (menu names vary by model): set the interface to "MT-SICS"
(not "Print"/"PC-Direct"), note baud/parity (default 9600 8N1), connect the
USB/RS232 cable; on macOS the port appears as /dev/cu.usbserial-* or
/dev/cu.usbmodem-*.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl


class BalanceError(RuntimeError):
    """The balance returned an error or non-stable status."""


_STATUS = {
    "I": "command not executable (balance busy or no stable weight within timeout)",
    "+": "overload (above weighing range)",
    "-": "underload (pan removed?)",
}
_ERRORS = {
    "ES": "syntax error (command not recognised)",
    "ET": "transmission error",
    "EL": "logical error (command cannot be executed)",
}
_WEIGHT = re.compile(r"^S\s+S\s+(-?\d+(?:\.\d+)?)\s+(\S+)\s*$")


@dataclass(frozen=True)
class Reading:
    value: float
    unit: str
    text: str  # the value exactly as the balance sent it (keeps trailing zeros)


def parse_weight(line: str) -> Reading:
    """Parse the reply to ``S`` (stable weight). Raises on anything not stable."""
    line = line.strip()
    if line in _ERRORS:
        raise BalanceError(f"{line}: {_ERRORS[line]}")
    m = _WEIGHT.match(line)
    if m:
        return Reading(float(m.group(1)), m.group(2), m.group(1))
    parts = line.split()
    if len(parts) >= 2 and parts[0] == "S" and parts[1] in _STATUS:
        raise BalanceError(f"{line!r}: {_STATUS[parts[1]]}")
    if len(parts) >= 2 and parts[0] == "S" and parts[1] == "D":
        raise BalanceError(f"{line!r}: dynamic (unstable) weight refused")
    raise BalanceError(f"unrecognised reply {line!r}")


def parse_serial_number(line: str) -> str:
    """Parse the reply to ``I4`` (serial number), e.g. ``I4 A "B123456789"``."""
    m = re.match(r'^I4\s+A\s+"([^"]*)"\s*$', line.strip())
    if not m:
        raise BalanceError(f"unrecognised I4 reply {line!r}")
    return m.group(1)


class MettlerBalance:
    """Minimal MT-SICS client."""

    def __init__(self, port: str, baudrate: int = 9600, timeout_s: float = 30.0):
        import serial  # optional dependency

        self._ser = serial.Serial(port, baudrate=baudrate, timeout=timeout_s)

    def command(self, cmd: str) -> str:
        self._ser.reset_input_buffer()
        self._ser.write(f"{cmd}\r\n".encode("ascii"))
        reply = self._ser.readline().decode("ascii", errors="replace")
        if not reply:
            raise BalanceError(f"no reply to {cmd!r} (check port, baud, SICS mode)")
        return reply

    def weigh_stable(self) -> Reading:
        r = parse_weight(self.command("S"))
        if r.unit != "g":
            raise BalanceError(f"balance unit is {r.unit!r}; set it to g")
        return r

    def serial_number(self) -> str:
        return parse_serial_number(self.command("I4"))

    def close(self) -> None:
        self._ser.close()


def read_value(csv_path: str | Path, key: tuple[str, int], column: str) -> str | None:
    """The value of ``column`` for (flask_id, replicate) == ``key``, or None."""
    csv_path = Path(csv_path)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return None
    df = pl.read_csv(csv_path, infer_schema=False)
    if column not in df.columns:
        return None
    fid, rep = key
    hit = df.filter((pl.col("flask_id") == fid) & (pl.col("replicate") == str(rep)))
    if hit.height == 0:
        return None
    v = hit[column][0]
    return v if v not in (None, "") else None


def upsert_reading(
    csv_path: str | Path, key: tuple[str, int], values: dict[str, object]
) -> pl.DataFrame:
    """Set ``values`` on the row with (flask_id, replicate) == ``key``.

    Creates the CSV (with template headers) or the row if absent. All columns
    are kept as strings so nothing already typed in is reformatted.
    """
    from vol_cal.io import COLUMNS

    csv_path = Path(csv_path)
    if csv_path.exists() and csv_path.stat().st_size > 0:
        df = pl.read_csv(csv_path, infer_schema=False)
    else:
        df = pl.DataFrame(schema={c: pl.String for c in COLUMNS})
    for c in COLUMNS:
        if c not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=pl.String).alias(c))
    fid, rep = key
    vals = {k: (None if v is None else str(v)) for k, v in values.items()}
    match = (pl.col("flask_id") == fid) & (pl.col("replicate") == str(rep))
    if df.filter(match).height == 0:
        row = {c: None for c in df.columns} | {"flask_id": fid, "replicate": str(rep)}
        df = pl.concat([df, pl.DataFrame([row], schema=df.schema)])
    df = df.with_columns(
        pl.when(match).then(pl.lit(v, dtype=pl.String)).otherwise(pl.col(k)).alias(k)
        for k, v in vals.items()
    )
    # write to a temp file and rename, so an interrupt never leaves a half-written CSV
    tmp = csv_path.with_name(csv_path.name + ".tmp")
    df.write_csv(tmp)
    tmp.replace(csv_path)
    return df


CHECK_COLUMNS = [
    "date",
    "time_utc",
    "flask_id",
    "reading_g",
    "condition",
    "operator",
    "balance_id",
    "t_air_c",
    "p_air_hpa",
    "rh_pct",
    "notes",
]


def reference_dry_weights(datasheet: str | Path) -> dict[str, float]:
    """Mean measured dry weight per flask from a calibration datasheet.

    Uses rows with a tare and no note, so copied tares ("tare = mean of ...")
    and earlier balance checks are left out.
    """
    df = pl.read_csv(datasheet, infer_schema=False)
    if "notes" not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.String).alias("notes"))
    return dict(
        df.filter(
            pl.col("m_empty_g").is_not_null()
            & (pl.col("notes").is_null() | (pl.col("notes") == ""))
        )
        .group_by("flask_id")
        .agg(pl.col("m_empty_g").cast(pl.Float64).mean())
        .iter_rows()
    )


def append_check(csv_path: str | Path, row: dict[str, object]) -> None:
    """Append one check-weight row (CHECK_COLUMNS) to ``csv_path``."""
    import csv

    csv_path = Path(csv_path)
    new = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CHECK_COLUMNS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)
