"""Procedural 144x64 fixing-bath teaching cards for the Density page.

Every card follows the exercise geometry from the work brief::

    three gray cells : original row 28, columns 22 (U), 43 (C), 65 (S)
    same-batch strip number anchor : (x=24, y=49)
    challenge flash witness sign   : (x=102, y=49)
    standard real-flash signature RGB = (211, 146, 38)

The gray cells are painted as solid neutral patches with the exact detector
gray codes of each reading, so sampling the prescribed points (or a small
window around them) returns the brief's codes.  All cards share the same
strip-number ink mark so the return strip's archived RGB comparison is
meaningful.  Variant cards exercise the half-code / blank-signature / missing
support paths.
"""

from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .fixing import (
    CARD_HEIGHT, CARD_WIDTH, CELL_POINTS, FLASH_SIGNATURE_POINT,
    STANDARD_FLASH_RGB, STRIP_NUMBER_POINT, STRIP_NUMBER_RGB,
)
from .frame import Frame, Scene

FIXING_SOURCE = "silverstrip-fixing-bath-170-20-v1"
FIXING_LABEL = "Fixing bath teaching card · SilverStrip 144×64"

CARD_BG = (233, 229, 219)
PLATE_BG = (246, 243, 234)
BORDER = (150, 142, 128)
INK = (46, 40, 34)
LABEL_INK = (74, 66, 55)

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/local/share/fonts/DejaVuSans.ttf",
)


def _font(size):
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow without the size argument
        return ImageFont.load_default()


def _paint_rect(rgb, cx, cy, half_x, half_y, colour):
    height, width = rgb.shape[:2]
    x0, x1 = max(0, cx - half_x), min(width, cx + half_x + 1)
    y0, y1 = max(0, cy - half_y), min(height, cy + half_y + 1)
    rgb[y0:y1, x0:x1] = colour


def _metadata(name, stamp, notes, *, synthetic=True):
    return Scene.read({
        "name": name,
        "captured_at": stamp.isoformat(timespec="seconds"),
        "instrument": "SilverStrip procedural fixing teaching card",
        "orientation": "upright",
        "light_mode": "transmitted",
        "specimen_kind": "film-negative",
        "specimen_part": "contact-strip",
        "mm_per_pixel": 0.02,
        "notes": notes,
    }, synthetic=synthetic)


def teaching_card(name, u_code, c_code, s_code, *, stamp, notes,
                  flash_rgb=STANDARD_FLASH_RGB, flash_present=True,
                  strip_rgb=STRIP_NUMBER_RGB, support_holes=()):
    """Build one 144x64 card Frame with the exact prescribed marks.

    ``support_holes`` is an iterable of ``(cx, cy, half_x, half_y)`` rectangles
    removed from the detector support mask (missing original support 待补).
    """
    rgb = np.full((CARD_HEIGHT, CARD_WIDTH, 3), CARD_BG, dtype=np.uint8)

    # --- three solid gray cells on original row 28 at columns 22/43/65 ------
    for role, code in (("U", u_code), ("C", c_code), ("S", s_code)):
        x, y = CELL_POINTS[role]
        _paint_rect(rgb, x, y, 4, 4, (int(code), int(code), int(code)))

    # --- same-batch strip number plate anchored at (24, 49) -----------------
    sx, sy = STRIP_NUMBER_POINT
    _paint_rect(rgb, sx, sy, 12, 5, PLATE_BG)            # label plate x12..36 y44..54
    # barcode bars stay outside the radius-2 anchor window (x22..26, y47..51)
    for bar_x, width in ((15, 1), (17, 2), (20, 1), (28, 2), (31, 1), (33, 2), (35, 1)):
        _paint_rect(rgb, bar_x, sy, width // 2 + 0 if width == 1 else 1, 3, INK)
    _paint_rect(rgb, sx, sy, 2, 2, strip_rgb)                  # exact archived anchor sample

    # --- challenge-flash witness sign anchored at (102, 49) ----------------
    fx, fy = FLASH_SIGNATURE_POINT
    if flash_present:
        _paint_rect(rgb, fx, fy, 7, 5, PLATE_BG)               # sticker plate x95..109 y44..54
        _paint_rect(rgb, fx, fy, 5, 3, tuple(int(c) for c in flash_rgb))  # exact standard RGB core
    else:
        _paint_rect(rgb, fx, fy, 7, 5, PLATE_BG)               # blank sign: no witness colour

    image = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(image)
    font_head = _font(8)
    font_label = _font(7)
    draw.rectangle([0, 0, CARD_WIDTH - 1, CARD_HEIGHT - 1], outline=BORDER)
    draw.text((4, 2), "SILVERSTRIP  FIXING  SB-170-20", fill=LABEL_INK, font=font_head)
    for role in ("U", "C", "S"):
        x, y = CELL_POINTS[role]
        draw.text((x - 2, 14), role, fill=LABEL_INK, font=font_label)
    draw.text((13, 55), "STRIP NO SB-170-20", fill=INK, font=font_label)
    if flash_present:
        draw.text((92, 55), "FLASH SIG", fill=LABEL_INK, font=font_label)
    else:
        draw.text((94, 55), "BLANK SIGN", fill=(120, 112, 100), font=font_label)

    pixels = np.asarray(image, dtype=np.uint8)
    valid = np.ones((CARD_HEIGHT, CARD_WIDTH), dtype=bool)
    for cx, cy, half_x, half_y in support_holes:
        hole = window_rect_mask((CARD_HEIGHT, CARD_WIDTH), cx, cy, half_x, half_y)
        valid &= ~hole

    metadata = _metadata(name, stamp, notes)
    return Frame(pixels, valid, metadata)


def window_rect_mask(shape, cx, cy, half_x, half_y):
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    y0, y1 = max(0, cy - half_y), min(height, cy + half_y + 1)
    x0, x1 = max(0, cx - half_x), min(width, cx + half_x + 1)
    mask[y0:y1, x0:x1] = True
    return mask


def fixing_frames():
    """The full exercise card set: basis pair, correct return, check variants."""
    base = datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc)
    cards = [
        teaching_card(
            "定影教学卡0 · 初照零时 U220 C99 S99",
            220, 99, 99, stamp=base,
            notes="Zero-time same-batch edge card. U=(22,28)=220 shielded background; "
                  "C=(43,28)=99 standard challenge flash; S=(65,28)=99 unchallenged image step. "
                  "Strip anchor (24,49); flash sign (102,49) RGB (211,146,38).",
        ),
        teaching_card(
            "定影教学卡1 · 试浴实用2分钟 U206 C138 S117",
            206, 138, 117, stamp=base + timedelta(minutes=8),
            notes="Practical 2-minute trial bath on the same batch stock. "
                  "U=(22,28)=206; C=(43,28)=138; S=(65,28)=117. Same geometry and witnesses.",
        ),
        teaching_card(
            "定影教学卡2 · 正式小浴回照 U215 C172 S141",
            215, 172, 141, stamp=base + timedelta(minutes=52),
            notes="Formal one-round small bath return (order 4.0 min, recorded exit 3.7 min). "
                  "U=(22,28)=215; C=(43,28)=172; S=(65,28)=141. Joint model predicts these within half a code.",
        ),
        teaching_card(
            "定影教学卡3 · 核对版仅画影码换148 U215 C172 S148",
            215, 172, 148, stamp=base + timedelta(minutes=54),
            notes="Cross-check variant: identical to card 2 except the S image code is 148 instead of 141. "
                  "The V branch then implies a different exit time (~4.4 min) than the H branch (~3.7 min); "
                  "it must fail the single-time joint explanation.",
        ),
        teaching_card(
            "定影教学卡4 · 空白闪光签版 U215 C172 S141",
            215, 172, 141, stamp=base + timedelta(minutes=58),
            flash_present=False,
            notes="Return card with a blank challenge-flash signature at (102,49). "
                  "A blank sign does not prove the standard challenge flash; verification must reject it.",
        ),
        teaching_card(
            "定影教学卡5 · S格缺原支持 U215 C172 S141",
            215, 172, 141, stamp=base + timedelta(minutes=62),
            support_holes=((65, 28, 4, 4),),
            notes="Return card whose S cell at (65,28) has no original detector support mask; "
                  "the required cell read is missing and the finding must stay 待补.",
        ),
        teaching_card(
            "定影教学卡6 · S码255越界 U215 C172 S255",
            215, 172, 255, stamp=base + timedelta(minutes=66),
            notes="Return card whose S gray code is 255, outside the usable linear interval 1..254; "
                  "that cell is pending out-of-range until a valid re-read is supplied.",
        ),
    ]
    return cards
