# vol-cal air logger: DPS310 + Feather RP2040 + 2.9" grayscale e-ink FeatherWing (4777)
#
# Serves 30 s mean air temperature and pressure to `vol-cal capture --env-port`
# over the USB CDC *data* port (enabled in boot.py), and shows them on the
# e-ink display. Protocol (one ASCII line per command, CR/LF terminated):
#
#   R         -> ENV t_air_c=21.83 p_air_hpa=1027.31 n=30 span_s=29
#                ENV E not_ready     (fewer than MIN_SAMPLES in the mean)
#   I         -> ID DPS310 vol-cal-env 1
#   L <text>  -> OK                  (shown as "last" line on the display)
#   other     -> E unknown
#
# Libraries (CircuitPython bundle): adafruit_dps310, adafruit_il0373,
# adafruit_display_text   ->  circup install adafruit_dps310 adafruit_il0373 adafruit_display_text

import time

import board
import displayio
import terminalio
import usb_cdc
from adafruit_display_text import label
from adafruit_dps310.basic import DPS310

try:  # CircuitPython >= 9
    from fourwire import FourWire
except ImportError:  # CircuitPython 8
    FourWire = displayio.FourWire

# ---- settings ---------------------------------------------------------------
T_OFFSET_C = 0.0  # added to DPS310 temperature; set from a reference thermometer
P_OFFSET_HPA = 0.0  # added to DPS310 pressure; set from a reference barometer
SAMPLE_S = 1.0  # sensor read interval
WINDOW = 30  # samples in the running mean (WINDOW * SAMPLE_S seconds)
MIN_SAMPLES = 5  # refuse R until this many samples are averaged
REDRAW_DT_C = 0.1  # redraw the display when T moves this much ...
REDRAW_DP_HPA = 0.2  # ... or P moves this much, or a new L line arrives
DISPLAY_DRIVER = "il0373"  # 4777 grayscale wing; use "ssd1680" for newer revisions
IDENT = "DPS310 vol-cal-env 1"

# ---- sensor -----------------------------------------------------------------
dps = DPS310(board.STEMMA_I2C())
samples = []  # (monotonic_s, t_c, p_hpa), oldest first


def take_sample():
    samples.append(
        (time.monotonic(), dps.temperature + T_OFFSET_C, dps.pressure + P_OFFSET_HPA)
    )
    if len(samples) > WINDOW:
        samples.pop(0)


def mean_tp():
    n = len(samples)
    t = sum(s[1] for s in samples) / n
    p = sum(s[2] for s in samples) / n
    span = samples[-1][0] - samples[0][0]
    return t, p, n, span


# ---- display ----------------------------------------------------------------
def make_display():
    displayio.release_displays()
    bus = FourWire(
        board.SPI(), command=board.D10, chip_select=board.D9, baudrate=1000000
    )
    time.sleep(1)
    if DISPLAY_DRIVER == "ssd1680":
        import adafruit_ssd1680

        return adafruit_ssd1680.SSD1680(
            bus, width=296, height=128, rotation=270, highlight_color=0xFF0000
        )
    import adafruit_il0373

    return adafruit_il0373.IL0373(
        bus,
        width=296,
        height=128,
        rotation=270,
        black_bits_inverted=False,
        color_bits_inverted=False,
        grayscale=True,
        refresh_time=1,
    )


display = make_display()
group = displayio.Group()
bg = displayio.Bitmap(296, 128, 1)
palette = displayio.Palette(1)
palette[0] = 0xFFFFFF
group.append(displayio.TileGrid(bg, pixel_shader=palette))
t_label = label.Label(terminalio.FONT, text="--.-- C", color=0x000000, scale=3)
t_label.anchor_point, t_label.anchored_position = (0, 0), (6, 4)
p_label = label.Label(terminalio.FONT, text="----.-- hPa", color=0x000000, scale=3)
p_label.anchor_point, p_label.anchored_position = (0, 0), (6, 44)
last_label = label.Label(terminalio.FONT, text="last: -", color=0x000000, scale=1)
last_label.anchor_point, last_label.anchored_position = (0, 0), (6, 92)
info_label = label.Label(terminalio.FONT, text="", color=0x000000, scale=1)
info_label.anchor_point, info_label.anchored_position = (0, 0), (6, 110)
for lbl in (t_label, p_label, last_label, info_label):
    group.append(lbl)
try:
    display.root_group = group  # CircuitPython >= 8.1
except AttributeError:
    display.show(group)

shown = {"t": None, "p": None, "last": None}
last_text = "-"


def maybe_redraw():
    """Refresh the e-ink only when allowed and something changed noticeably."""
    if len(samples) < MIN_SAMPLES or display.time_to_refresh > 0:
        return
    t, p, n, span = mean_tp()
    changed = (
        shown["t"] is None
        or abs(t - shown["t"]) >= REDRAW_DT_C
        or abs(p - shown["p"]) >= REDRAW_DP_HPA
        or last_text != shown["last"]
    )
    if not changed:
        return
    t_label.text = f"{t:.2f} C"
    p_label.text = f"{p:.2f} hPa"
    last_label.text = f"last: {last_text}"[:48]
    info_label.text = f"{span:.0f} s mean of {n}   up {time.monotonic() / 60:.0f} min"
    display.refresh()
    shown.update(t=t, p=p, last=last_text)


# ---- serial protocol --------------------------------------------------------
port = usb_cdc.data
if port is None:
    print("usb_cdc data port is off: copy boot.py to CIRCUITPY and hard-reset")
buf = b""


def reply(text):
    port.write((text + "\r\n").encode())


def handle(cmd):
    global last_text
    if cmd == "R":
        if len(samples) < MIN_SAMPLES:
            reply("ENV E not_ready")
            return
        t, p, n, span = mean_tp()
        reply(f"ENV t_air_c={t:.2f} p_air_hpa={p:.2f} n={n} span_s={span:.0f}")
    elif cmd == "I":
        reply(f"ID {IDENT}")
    elif cmd.startswith("L "):
        last_text = cmd[2:].strip()
        reply("OK")
    else:
        reply("E unknown")


def poll_serial():
    global buf
    if port is None or not port.in_waiting:
        return
    buf += port.read(port.in_waiting)
    while b"\n" in buf:
        line, buf = buf.split(b"\n", 1)
        cmd = line.decode().strip()
        if cmd:
            handle(cmd)


# ---- main loop --------------------------------------------------------------
next_sample = time.monotonic()
while True:
    now = time.monotonic()
    if now >= next_sample:
        try:
            take_sample()
        except OSError as e:  # I2C glitch: skip this sample, keep serving
            print("DPS310 read failed:", e)
        next_sample = now + SAMPLE_S
        maybe_redraw()
    poll_serial()
    time.sleep(0.01)
