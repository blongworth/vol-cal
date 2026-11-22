"""Simulated DPS310 air logger on a pseudo-terminal (see firmware/circuitpython).

For trying ``vol-cal capture --env-port`` without hardware:

    uv run python scripts/fake_env.py      # prints a port, e.g. /dev/ttys013
    uv run vol-cal capture demo.csv --port <balance port> --stage full \\
        --env-port /dev/ttys013 --rh-pct 40

Answers ``R`` with the next of ``--readings`` (cycling; each ``T,P`` or ``E`` for
an error reply), ``I`` with an ID, and ``L <text>`` with OK. Ctrl-C to stop.
"""

import argparse
import os
import sys
from itertools import cycle

from fake_balance import open_port

IDENT = "DPS310 vol-cal-env 1 (simulated)"


def reply_for(cmd: str, readings, shown: list[str]) -> str:
    if cmd == "R":
        r = next(readings)
        if r == "E":
            return "ENV E not_ready"
        t, p = r.split(",")
        return f"ENV t_air_c={float(t):.2f} p_air_hpa={float(p):.2f} n=30 span_s=30"
    if cmd == "I":
        return f"ID {IDENT}"
    if cmd.startswith("L "):
        shown.append(cmd[2:])
        return "OK"
    return "E unknown"


def serve(master: int, readings, log, shown: list[str] | None = None) -> None:
    shown = [] if shown is None else shown
    buf = b""
    while True:
        try:
            chunk = os.read(master, 256)
        except OSError:
            return
        if not chunk:
            return
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            cmd = line.decode("ascii", errors="replace").strip()
            out = reply_for(cmd, readings, shown)
            log(f"  [logger]  <- {cmd!r}  -> {out!r}")
            os.write(master, f"{out}\r\n".encode("ascii"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--readings",
        nargs="+",
        default=["21.83,1027.31", "21.86,1027.28", "21.88,1027.30"],
        help="T,P pairs (degC,hPa) or E for an error reply; cycled",
    )
    a = ap.parse_args()
    master, _slave, name = open_port()
    print(f"simulated air logger on {name}  (Ctrl-C to stop)", flush=True)
    try:
        serve(master, cycle(a.readings), lambda s: print(s, flush=True))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
