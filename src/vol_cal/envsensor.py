"""Client for the DPS310 air-conditions logger (``firmware/circuitpython``).

Line-based ASCII over the board's USB CDC *data* port (not the REPL port):

    R          -> ENV t_air_c=21.83 p_air_hpa=1027.31 n=30 span_s=30
                  (or ENV E not_ready until enough samples are averaged)
    I          -> ID DPS310 vol-cal-env 1
    L <text>   -> OK   (shows a "last recorded" line on the e-ink display)
    anything   -> E unknown

Requires the optional extra: ``uv sync --extra balance`` (pyserial).
"""

import re
from dataclasses import dataclass


class EnvSensorError(RuntimeError):
    """The logger returned an error or an unrecognised reply."""


_NUM = r"-?\d+(?:\.\d+)?"
_ENV = re.compile(
    rf"^ENV\s+t_air_c=({_NUM})\s+p_air_hpa=({_NUM})\s+n=(\d+)(?:\s+span_s=(\d+))?\s*$"
)


@dataclass(frozen=True)
class EnvReading:
    t_air_c: str  # verbatim text from the device, degC
    p_air_hpa: str  # verbatim text from the device, hPa
    n: int  # samples in the mean
    span_s: int | None = None  # averaging window, s
    rh_pct: str | None = None  # %RH, from sources that measure it (RuuviTag)


def parse_env(line: str) -> EnvReading:
    """Parse the reply to ``R``. Raises on errors or anything unexpected."""
    line = line.strip()
    m = _ENV.match(line)
    if m:
        span = int(m.group(4)) if m.group(4) else None
        return EnvReading(m.group(1), m.group(2), int(m.group(3)), span)
    if line.startswith(("ENV E", "E ")) or line == "E":
        raise EnvSensorError(f"logger error: {line!r}")
    raise EnvSensorError(f"unrecognised reply {line!r}")


class EnvSensor:
    """Minimal client for the DPS310 logger."""

    def __init__(self, port: str, baudrate: int = 115200, timeout_s: float = 3.0):
        import serial  # optional dependency

        self._ser = serial.Serial(port, baudrate=baudrate, timeout=timeout_s)

    def command(self, cmd: str) -> str:
        self._ser.reset_input_buffer()
        self._ser.write(f"{cmd}\r\n".encode("ascii", errors="replace"))
        reply = self._ser.readline().decode("ascii", errors="replace")
        if not reply:
            raise EnvSensorError(
                f"no reply to {cmd!r} (is this the board's data port, not the REPL?)"
            )
        return reply

    def read(self) -> EnvReading:
        return parse_env(self.command("R"))

    def ident(self) -> str:
        reply = self.command("I").strip()
        if not reply.startswith("ID "):
            raise EnvSensorError(f"unrecognised I reply {reply!r}")
        return reply[3:]

    def show(self, text: str) -> None:
        reply = self.command(f"L {text}").strip()
        if reply != "OK":
            raise EnvSensorError(f"display update refused: {reply!r}")

    def close(self) -> None:
        self._ser.close()
