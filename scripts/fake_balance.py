"""Simulated Mettler Toledo balance (MT-SICS level 0) on a pseudo-terminal.

For trying ``vol-cal capture`` without hardware:

    uv run python scripts/fake_balance.py            # prints a port, e.g. /dev/ttys012
    uv run vol-cal capture demo.csv --port /dev/ttys012 --stage empty   # other terminal

Replies to ``I4`` with a serial number and to ``S`` with the next entry of
``--replies`` (cycling). An entry is a weight in g, or a raw status reply:
``I`` (busy/not stable), ``+`` (overload), ``-`` (underload). Ctrl-C to stop.
"""

import argparse
import os
import sys
import time
import tty
from itertools import cycle

SERIAL_NO = "B912345678"


def reply_for(entry: str) -> str:
    if entry in {"I", "+", "-"}:
        return f"S {entry}"
    return f"S S {float(entry):>11.4f} g"


def serve(master: int, replies, settle_s: float, log) -> None:
    buf = b""
    while True:
        chunk = os.read(master, 256)
        if not chunk:
            return
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            cmd = line.decode("ascii", errors="replace").strip()
            if cmd == "I4":
                out = f'I4 A "{SERIAL_NO}"'
            elif cmd == "S":
                time.sleep(settle_s)  # waiting for stability
                out = reply_for(next(replies))
            else:
                out = "ES"
            log(f"  [balance] <- {cmd!r}  -> {out!r}")
            os.write(master, f"{out}\r\n".encode("ascii"))


def open_port() -> tuple[int, int, str]:
    master, slave = os.openpty()
    tty.setraw(slave)
    return master, slave, os.ttyname(slave)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--replies",
        nargs="+",
        default=["158.4123", "162.0871", "155.9310"],
        help="weights in g, or I/+/- status replies; cycled",
    )
    ap.add_argument("--settle", type=float, default=1.0, help="seconds per S reply")
    a = ap.parse_args()
    master, _slave, name = open_port()
    print(f"simulated balance {SERIAL_NO} on {name}  (Ctrl-C to stop)", flush=True)
    try:
        serve(master, cycle(a.replies), a.settle, lambda s: print(s, flush=True))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
