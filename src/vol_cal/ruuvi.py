"""RuuviTag (e.g. Pro 4in1) air conditions over Bluetooth LE.

The tag broadcasts advertisements about once a second; nothing is sent to it.
Only Ruuvi data format 5 (RAWv2) is decoded, which is what current Ruuvi
firmware broadcasts by default:
https://docs.ruuvi.com/communication/bluetooth-advertisements/data-format-5-rawv2

Format 5 payload (manufacturer ID 0x0499, big-endian, 24 bytes):

    0      format (5)
    1-2    temperature, int16 x 0.005 degC        (0x8000 = invalid)
    3-4    humidity, uint16 x 0.0025 %RH          (0xFFFF = invalid)
    5-6    pressure, uint16 + 50000 Pa            (0xFFFF = invalid)
    7-12   acceleration x, y, z, int16 mg         (0x8000 = invalid)
    13-14  power: 11 bits battery (+1600 mV), 5 bits tx (x2 - 40 dBm)
    15     movement counter                       (0xFF = invalid)
    16-17  measurement sequence number            (0xFFFF = invalid)
    18-23  MAC address

macOS hides BLE addresses from programs, so tags are identified by the MAC
inside the payload. macOS also passes on only some broadcasts, typically one
every 5-10 s (sometimes gaps of 30 s), hence the long default window.
Requires the optional extra: ``uv sync --extra ruuvi``
(bleak).
"""

import asyncio
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass

from vol_cal.envsensor import EnvReading, EnvSensorError

MANUFACTURER_ID = 0x0499
_DF5_LEN = 24


@dataclass(frozen=True)
class RuuviSample:
    t_air_c: float
    rh_pct: float
    p_air_hpa: float
    mac: str  # "CB:B8:33:4C:88:4F"
    seq: int | None  # measurement sequence number
    battery_mv: int | None
    tx_dbm: int | None
    movement: int | None
    acc_mg: tuple[int | None, int | None, int | None]


def normalize_mac(mac: str) -> str:
    """'cb-b8-33-4c-88-4f' or 'cbb8334c884f' -> 'CB:B8:33:4C:88:4F'."""
    h = "".join(c for c in mac if c not in ":-. ").upper()
    if len(h) != 12 or any(c not in "0123456789ABCDEF" for c in h):
        raise ValueError(f"not a MAC address: {mac!r}")
    return ":".join(h[i : i + 2] for i in range(0, 12, 2))


def _i16(b: bytes, i: int) -> int:
    return int.from_bytes(b[i : i + 2], "big", signed=True)


def _u16(b: bytes, i: int) -> int:
    return int.from_bytes(b[i : i + 2], "big")


def decode_df5(payload: bytes) -> RuuviSample:
    """Decode a format 5 payload (manufacturer data after the 0x0499 ID).

    Raises EnvSensorError if it is not format 5 or temperature, humidity or
    pressure is flagged invalid by the tag.
    """
    if len(payload) < _DF5_LEN or payload[0] != 5:
        fmt = payload[0] if payload else None
        raise EnvSensorError(
            f"not Ruuvi data format 5 (format {fmt}, {len(payload)} bytes)"
        )
    t, h, p = _i16(payload, 1), _u16(payload, 3), _u16(payload, 5)
    bad = [
        name
        for name, invalid in (
            ("temperature", t == -0x8000),
            ("humidity", h == 0xFFFF),
            ("pressure", p == 0xFFFF),
        )
        if invalid
    ]
    if bad:
        raise EnvSensorError(f"tag reports invalid {', '.join(bad)}")
    acc = tuple(None if (v := _i16(payload, i)) == -0x8000 else v for i in (7, 9, 11))
    power = _u16(payload, 13)
    batt, tx = power >> 5, power & 0x1F
    move, seq = payload[15], _u16(payload, 16)
    return RuuviSample(
        t_air_c=t * 0.005,
        rh_pct=h * 0.0025,
        p_air_hpa=(p + 50000) / 100,
        mac=":".join(f"{x:02X}" for x in payload[18:24]),
        seq=None if seq == 0xFFFF else seq,
        battery_mv=None if batt == 0x7FF else batt + 1600,
        tx_dbm=None if tx == 0x1F else tx * 2 - 40,
        movement=None if move == 0xFF else move,
        acc_mg=acc,
    )


def _payload(adv) -> bytes | None:
    """Format 5 payload from a bleak AdvertisementData, if it carries one."""
    data = adv.manufacturer_data.get(MANUFACTURER_ID)
    return bytes(data) if data and data[0] == 5 else None


class RuuviTag:
    """Listens to one tag in a background thread; ``read()`` gives a window mean.

    Same interface as ``envsensor.EnvSensor`` (``read``, ``ident``, ``close``)
    plus RH; it has no display, so no ``show``.
    """

    provides_rh = True

    def __init__(
        self,
        mac: str | None,
        window_s: float = 90.0,
        min_samples: int = 2,
        clock=time.monotonic,
        start: bool = True,
    ):
        # None until autodetect() picks the one tag in range
        self.mac = normalize_mac(mac) if mac else None
        self._seen: dict[str, int] = {}  # MAC -> RSSI of every tag heard
        self.window_s = window_s
        self.min_samples = min_samples
        self._clock = clock
        self._samples: deque[tuple[float, RuuviSample]] = deque(maxlen=2000)
        self._lock = threading.Lock()
        self._first = threading.Event()
        self._error: BaseException | None = None
        self._last_bad: str | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._thread: threading.Thread | None = None
        if start:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    # -- receiving ---------------------------------------------------------
    def add(self, sample: RuuviSample, t: float | None = None) -> None:
        """Store a sample; repeats of the same measurement (seq) are dropped."""
        if sample.mac != self.mac:
            return
        with self._lock:
            last = self._samples[-1][1] if self._samples else None
            if last is not None and sample.seq is not None and sample.seq == last.seq:
                return
            self._samples.append((self._clock() if t is None else t, sample))
        self._first.set()

    def _on_advert(self, device, adv) -> None:
        payload = _payload(adv)
        if payload is None:
            return
        try:
            s = decode_df5(payload)
        except EnvSensorError as e:
            if payload[18:24].hex(":").upper() == self.mac:
                self._last_bad = str(e)
            return
        self._seen[s.mac] = adv.rssi
        self.add(s)

    def autodetect(self, seconds: float = 20.0) -> str:
        """Listen for ``seconds`` and adopt the one tag heard; returns its MAC.

        Uses this tag's own scanner: a second, short-lived scanner in the same
        process stopped this one receiving a few minutes later on macOS.
        """
        time.sleep(seconds)
        self._raise_thread_error()
        self.mac = pick_tag(dict(self._seen), seconds)
        return self.mac

    def _run(self) -> None:
        # errors are kept and raised by ident()/read() in the caller's thread
        try:
            from bleak.exc import BleakError  # optional dependency
        except ImportError as e:
            self._error = ImportError(f"{e}; run `uv sync --extra ruuvi`")
            self._first.set()
            return
        try:
            asyncio.run(self._listen())
        except (BleakError, OSError, RuntimeError) as e:
            self._error = e
            self._first.set()

    async def _listen(self) -> None:
        from bleak import BleakScanner  # optional dependency

        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        async with BleakScanner(detection_callback=self._on_advert):
            await self._stop.wait()

    # -- EnvSensor interface ----------------------------------------------
    def ident(self, timeout_s: float = 30.0) -> str:
        """Wait for the first advertisement from this tag."""
        self._first.wait(timeout_s)
        self._raise_thread_error()
        if not self._samples:
            raise EnvSensorError(
                f"nothing heard from {self.mac} in {timeout_s:g} s "
                "(in range? broadcasting format 5? Bluetooth allowed for this app?)"
            )
        return f"RuuviTag {self.mac} (format 5)"

    def read(self) -> EnvReading:
        """Mean of the samples received in the last ``window_s`` seconds."""
        self._raise_thread_error()
        now = self._clock()
        with self._lock:
            win = [(t, s) for t, s in self._samples if now - t <= self.window_s]
        if len(win) < self.min_samples:
            why = f"; last packet: {self._last_bad}" if self._last_bad else ""
            raise EnvSensorError(
                f"only {len(win)} reading(s) from {self.mac} in the last "
                f"{self.window_s:g} s (need {self.min_samples}){why}"
            )
        ss = [s for _, s in win]
        return EnvReading(
            t_air_c=f"{statistics.fmean(s.t_air_c for s in ss):.2f}",
            p_air_hpa=f"{statistics.fmean(s.p_air_hpa for s in ss):.2f}",
            n=len(ss),
            span_s=round(now - win[0][0]),
            rh_pct=f"{statistics.fmean(s.rh_pct for s in ss):.1f}",
        )

    def latest(self) -> RuuviSample | None:
        with self._lock:
            return self._samples[-1][1] if self._samples else None

    def close(self) -> None:
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _raise_thread_error(self) -> None:
        if self._error is not None:
            raise EnvSensorError(f"Bluetooth scanner failed: {self._error}")


def scan(seconds: float = 10.0) -> dict[str, tuple[int, RuuviSample]]:
    """Listen for ``seconds``; return {MAC: (RSSI dBm, latest sample)}."""
    from bleak import BleakScanner  # optional dependency

    found: dict[str, tuple[int, RuuviSample]] = {}

    def on_advert(device, adv) -> None:
        payload = _payload(adv)
        if payload is None:
            return
        try:
            s = decode_df5(payload)
        except EnvSensorError:
            return
        found[s.mac] = (adv.rssi, s)

    async def listen() -> None:
        async with BleakScanner(detection_callback=on_advert):
            await asyncio.sleep(seconds)

    asyncio.run(listen())
    return found


def pick_tag(seen: dict[str, int], seconds: float) -> str:
    """The one MAC in ``seen`` ({MAC: RSSI}), heard while listening ``seconds``.

    Raises EnvSensorError if none was heard, or if more than one was (then the
    MAC has to be given, so the wrong tag isn't used).
    """
    if not seen:
        raise EnvSensorError(
            f"no RuuviTag heard in {seconds:g} s "
            "(in range? broadcasting format 5? Bluetooth allowed for this app?)"
        )
    if len(seen) > 1:
        tags = ", ".join(
            f"{mac} ({rssi} dBm)"
            for mac, rssi in sorted(seen.items(), key=lambda kv: -kv[1])
        )
        raise EnvSensorError(f"{len(seen)} RuuviTags heard: {tags}; give --ruuvi MAC")
    return next(iter(seen))
