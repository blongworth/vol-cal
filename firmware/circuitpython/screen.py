# Layout for the 296x128 e-ink display of the vol-cal air logger.
#
# Text is drawn glyph by glyph into one 1-bit bitmap at exact baselines, using
# the BDF fonts in /fonts (made by scripts/make_eink_fonts.py from DejaVu Sans).
# scripts/preview_eink.py renders this same module to a PNG on a desktop.

import bitmaptools
import displayio
from adafruit_bitmap_font import bitmap_font

W, H = 296, 128
WHITE, BLACK = 0, 1

# layout (pixels): readings right-aligned on NUM_X so the decimal points line up
NUM_X = 219  # right edge of the numbers
UNIT_X = 227  # left edge of the units
T_BASE = 47  # baseline of the temperature row
P_BASE = 96  # baseline of the pressure row
RULE_Y = 104  # footer rule
FOOT_BASE = 122  # footer baseline
MARGIN = 4


class Screen:
    def __init__(self, font_dir="/fonts"):
        self.big = bitmap_font.load_font(font_dir + "/readout-bold-48.bdf")
        self.unit = bitmap_font.load_font(font_dir + "/units-bold-22.bdf")
        self.small = bitmap_font.load_font(font_dir + "/small-14.bdf")
        self.bitmap = displayio.Bitmap(W, H, 2)
        palette = displayio.Palette(2)
        palette[WHITE] = 0xFFFFFF
        palette[BLACK] = 0x000000
        self.group = displayio.Group()
        self.group.append(displayio.TileGrid(self.bitmap, pixel_shader=palette))

    @staticmethod
    def width(font, text):
        w = 0
        for ch in text:
            g = font.get_glyph(ord(ch))
            if g is not None:
                w += g.shift_x
        return w

    def text(self, font, text, x, baseline, align="left"):
        """Draw text with its baseline at ``baseline``; align left or right of x."""
        font.load_glyphs(text)
        if align == "right":
            x -= self.width(font, text)
        for ch in text:
            g = font.get_glyph(ord(ch))
            if g is None:
                continue
            gx = x + g.dx
            gy = baseline - g.dy - g.height
            if gx >= 0 and gy >= 0 and gx + g.width <= W and gy + g.height <= H:
                bitmaptools.blit(self.bitmap, g.bitmap, gx, gy, skip_source_index=0)
            x += g.shift_x

    def draw(self, t_c, p_hpa, last, info):
        """Redraw everything. ``t_c``/``p_hpa`` are None until there is a mean."""
        self.bitmap.fill(WHITE)
        t = "--.--" if t_c is None else f"{t_c:.2f}"
        p = "----.--" if p_hpa is None else f"{p_hpa:.2f}"
        self.text(self.big, t, NUM_X, T_BASE, align="right")
        self.text(self.unit, "°C", UNIT_X, T_BASE)
        self.text(self.big, p, NUM_X, P_BASE, align="right")
        self.text(self.unit, "hPa", UNIT_X, P_BASE)
        bitmaptools.fill_region(
            self.bitmap, MARGIN, RULE_Y, W - MARGIN, RULE_Y + 1, BLACK
        )
        self.text(self.small, last, MARGIN, FOOT_BASE)
        self.text(self.small, info, W - MARGIN, FOOT_BASE, align="right")
