"""Convert TrueType fonts to 1-bit BDF bitmap fonts for the e-ink logger display.

Renders with FreeType's monochrome hinting (crisp on a 1-bit display) and keeps
only the characters the display uses, so the files stay small on CIRCUITPY.

    uv run --with freetype-py python scripts/make_eink_fonts.py \\
        DejaVuSans-Bold.ttf DejaVuSans.ttf firmware/circuitpython/fonts

Writes the fonts listed in FONTS (name, source, pixel size, characters).
"""

import argparse
import sys
from pathlib import Path

import freetype

DIGITS = "0123456789.-+ "
ASCII = "".join(chr(c) for c in range(32, 127))

# output name -> (font role, size in px, characters)
FONTS = {
    "readout-bold-48.bdf": ("bold", 48, DIGITS),
    "units-bold-22.bdf": ("bold", 22, ASCII + "°"),
    "small-14.bdf": ("regular", 14, ASCII + "°"),
}


def render_bdf(ttf: Path, size_px: int, chars: str, name: str) -> str:
    face = freetype.Face(str(ttf))
    face.set_pixel_sizes(0, size_px)
    flags = freetype.FT_LOAD_RENDER | freetype.FT_LOAD_TARGET_MONO
    ascent = face.size.ascender >> 6
    descent = -(face.size.descender >> 6)
    glyphs, boxes = [], []
    for ch in sorted(set(chars), key=ord):
        face.load_char(ch, flags)
        g = face.glyph
        bm = g.bitmap
        w, h = bm.width, bm.rows
        adv = g.advance.x >> 6
        if w == 0 or h == 0:  # e.g. space: one blank pixel keeps parsers happy
            w, h, left, top, rows = 1, 1, 0, 1, ["00"]
        else:
            left, top = g.bitmap_left, g.bitmap_top
            nbytes = (w + 7) // 8
            buf = bm.buffer
            rows = [
                "".join(f"{buf[r * bm.pitch + b]:02X}" for b in range(nbytes))
                for r in range(h)
            ]
        yoff = top - h
        boxes.append((w, h, left, yoff))
        glyphs.append(
            "\n".join(
                [
                    f"STARTCHAR U+{ord(ch):04X}",
                    f"ENCODING {ord(ch)}",
                    f"SWIDTH {round(adv * 1000 / size_px)} 0",
                    f"DWIDTH {adv} 0",
                    f"BBX {w} {h} {left} {yoff}",
                    "BITMAP",
                    *rows,
                    "ENDCHAR",
                ]
            )
        )
    fx = min(b[2] for b in boxes)
    fy = min(b[3] for b in boxes)
    fw = max(b[0] + b[2] for b in boxes) - fx
    fh = max(b[1] + b[3] for b in boxes) - fy
    family = face.family_name.decode()
    style = face.style_name.decode()
    header = [
        "STARTFONT 2.1",
        f'COMMENT "{name}: {family} {style} {size_px}px, from {ttf.name}"',
        f"FONT -{family.replace(' ', '')}-{style}--{size_px}",
        f"SIZE {size_px} 75 75",
        f"FONTBOUNDINGBOX {fw} {fh} {fx} {fy}",
        "STARTPROPERTIES 2",
        f"FONT_ASCENT {ascent}",
        f"FONT_DESCENT {descent}",
        "ENDPROPERTIES",
        f"CHARS {len(glyphs)}",
    ]
    return "\n".join([*header, *glyphs, "ENDFONT", ""])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bold_ttf", type=Path)
    ap.add_argument("regular_ttf", type=Path)
    ap.add_argument("outdir", type=Path)
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    src = {"bold": a.bold_ttf, "regular": a.regular_ttf}
    for name, (role, size, chars) in FONTS.items():
        out = a.outdir / name
        out.write_text(render_bdf(src[role], size, chars, name), encoding="latin-1")
        print(f"wrote {out} ({out.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
