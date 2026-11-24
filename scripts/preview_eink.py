"""Render the e-ink logger screen (firmware/circuitpython/screen.py) to a PNG.

Runs the firmware's own layout code on a desktop, with small stand-ins for
CircuitPython's displayio and bitmaptools, and the real BDF font loader:

    uv run --no-project --with adafruit-circuitpython-bitmap-font \\
        python scripts/preview_eink.py out/eink_preview.png
"""

import argparse
import struct
import sys
import types
import zlib
from pathlib import Path

FW = Path(__file__).parents[1] / "firmware" / "circuitpython"


class Bitmap:
    def __init__(self, width, height, value_count):
        self.width, self.height = width, height
        self.px = bytearray(width * height)

    def _i(self, key):
        if isinstance(key, tuple):
            x, y = key
            return y * self.width + x
        return key

    def __setitem__(self, key, value):
        self.px[self._i(key)] = value

    def __getitem__(self, key):
        return self.px[self._i(key)]

    def fill(self, value):
        self.px[:] = bytes([value]) * len(self.px)


def blit(dest, src, x, y, *, skip_source_index=None):
    for sy in range(src.height):
        for sx in range(src.width):
            v = src[sx, sy]
            if v != skip_source_index:
                dest[x + sx, y + sy] = v


def fill_region(dest, x1, y1, x2, y2, value):
    for yy in range(y1, y2):
        for xx in range(x1, x2):
            dest[xx, yy] = value


def install_stubs():
    dio = types.ModuleType("displayio")
    dio.Bitmap = Bitmap
    dio.Palette = lambda n: [0] * n
    dio.Group = list
    dio.TileGrid = lambda bitmap, pixel_shader: (bitmap, pixel_shader)
    sys.modules["displayio"] = dio
    bt = types.ModuleType("bitmaptools")
    bt.blit, bt.fill_region = blit, fill_region
    sys.modules["bitmaptools"] = bt


def write_png(path: Path, bm: Bitmap, scale: int) -> None:
    """1-bit bitmap -> grayscale PNG (black = 1), pixel-replicated by ``scale``."""
    rows = []
    for y in range(bm.height):
        line = bytes(0 if bm[x, y] else 255 for x in range(bm.width))
        line = bytes(v for v in line for _ in range(scale))
        rows.extend([b"\x00" + line] * scale)
    w, h = bm.width * scale, bm.height * scale

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(b"".join(rows), 9))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path, nargs="?", default=Path("out/eink_preview.png"))
    ap.add_argument("--t", type=float, default=21.83)
    ap.add_argument("--p", type=float, default=1027.31)
    ap.add_argument("--last", default="A-01 r1 299.8217 g")
    ap.add_argument("--info", default="30 s mean")
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--empty", action="store_true", help="the no-data-yet screen")
    a = ap.parse_args()
    install_stubs()
    sys.path.insert(0, str(FW))
    from screen import Screen

    s = Screen(font_dir=str(FW / "fonts"))
    s.draw(None if a.empty else a.t, None if a.empty else a.p, a.last, a.info)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_png(a.out, s.bitmap, a.scale)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
