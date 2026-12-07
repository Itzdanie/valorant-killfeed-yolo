"""Paste fake rows onto real frames at full resolution, then crop the same way real frames get cropped."""

import io
import random
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from kfd import ASSETS_DIR
from kfd.classes import agent_assets
from kfd.frames import CANON_H, CANON_W, ROW_H, ROW_PITCH, ROW_RIGHT, ROW_TOP, feed_box
from kfd.render import Box, Row, render_row, sample_spec

# My FPS/ping overlay sits on top of the feed in every clip (units of H, x from the right edge).
OVERLAY_X = 0.30
OVERLAY_Y = (0.195, 0.32)


@dataclass
class CompositeParams:
    n_rows_weights: tuple = (0.10, 0.20, 0.22, 0.18, 0.13, 0.10, 0.07)  # 0..6 rows
    row_scale: tuple = (0.85, 1.15)
    pitch_jitter: float = 0.04     # relative jitter of the row pitch
    pos_jitter_px: float = 1.5     # absolute jitter (source px) of each row
    p_start_lower: float = 0.12    # first row starts at slot 1-2 (top row faded out)
    p_faded: float = 0.25          # top row drawn partly transparent (fading out)
    faded_alpha: tuple = (0.2, 0.95)
    min_label_alpha: float = 0.5   # faded rows below this alpha are unlabeled
    p_assist: float = 0.15         # small unlabeled assist icons left of a row
    row_alpha: tuple = (0.88, 1.0) # background opacity variation of normal rows
    p_overlay: float = 0.7         # redraw the stats overlay above the rows
    blur_sigma: tuple = (0.0, 1.0)
    jpeg_q: tuple = (40, 95)
    brightness: float = 0.15
    contrast: float = 0.15
    noise_sigma: tuple = (0.0, 4.0)
    min_visible: float = 0.6       # drop a box if < 60 % of it survives clipping
    spec_kwargs: dict = field(default_factory=dict)


@dataclass
class Composite:
    image: Image.Image
    boxes: list[Box]
    rows: list[dict]


def _scale_row(row: Row, height: float, alpha: float) -> tuple[Image.Image, float]:
    s = height / row.image.height
    w = max(1, round(row.image.width * s))
    h = max(1, round(row.image.height * s))
    img = row.image.resize((w, h), Image.LANCZOS)
    if alpha < 1.0:
        a = img.getchannel("A").point(lambda v: int(v * alpha))
        img.putalpha(a)
    return img, s


def _assist_icon(rng: random.Random, h: int) -> Image.Image:
    p = Image.open(ASSETS_DIR / rng.choice(agent_assets())).convert("RGBA")
    w = round(h * 1.8)
    p = p.resize((w, h), Image.LANCZOS)
    plate = Image.new("RGBA", (w, h), rng.choice([(87, 222, 196, 230), (240, 91, 88, 230)]))
    plate.alpha_composite(p)
    return plate


def _clip_box(b: Box, W: int, H: int, min_visible: float) -> Box | None:
    x0, y0, x1, y1 = max(0, b.x0), max(0, b.y0), min(W, b.x1), min(H, b.y1)
    if x1 <= x0 or y1 <= y0:
        return None
    area = (b.x1 - b.x0) * (b.y1 - b.y0)
    if (x1 - x0) * (y1 - y0) < min_visible * area:
        return None
    return Box(b.cls, x0, y0, x1, y1, b.role)


def make_composite(bg: Image.Image, rng: random.Random, P: CompositeParams | None = None) -> Composite:
    P = P or CompositeParams()
    bg = bg.convert("RGB")
    W, H = bg.size
    fx0, fy0, fx1, fy1 = feed_box(W, H)
    crop = bg.crop((fx0, fy0, fx1, fy1)).convert("RGBA")
    cw, ch = crop.size
    orig = crop.copy()

    n = rng.choices(range(len(P.n_rows_weights)), weights=P.n_rows_weights)[0]
    start = rng.choice([1, 2]) if (n and rng.random() < P.p_start_lower) else 0
    pitch = ROW_PITCH * H * (1 + rng.uniform(-P.pitch_jitter, P.pitch_jitter))
    right = W - ROW_RIGHT * H - fx0

    boxes: list[Box] = []
    rows_meta = []
    img_scale = rng.uniform(*P.row_scale)
    pitch *= img_scale
    for k in range(n):
        slot = start + k
        row = render_row(sample_spec(rng, **P.spec_kwargs))
        rh = ROW_H * H * img_scale * rng.uniform(0.98, 1.02)
        faded = k == 0 and rng.random() < P.p_faded
        alpha = rng.uniform(*P.faded_alpha) if faded else rng.uniform(*P.row_alpha)
        img, s = _scale_row(row, rh, alpha)
        y_center = ROW_TOP * H + (ROW_H * H * img_scale) / 2 + slot * pitch - fy0 + rng.uniform(-P.pos_jitter_px, P.pos_jitter_px)
        y = round(y_center - img.height / 2)
        x = round(right - img.width + rng.uniform(-P.pos_jitter_px, P.pos_jitter_px))
        if y + img.height > ch:
            break
        crop.alpha_composite(img, (max(x, 0), y), (max(0, -x), 0))

        if rng.random() < P.p_assist:
            ah = max(4, round(img.height * 0.5))
            ax = x
            for _ in range(rng.choice([1, 1, 2])):
                icon = _assist_icon(rng, ah)
                ax -= icon.width + max(1, round(0.004 * H))
                if ax < 0:
                    break
                crop.alpha_composite(icon, (ax, y + round(0.05 * img.height)))

        labeled = alpha >= P.min_label_alpha
        if labeled:
            for b in row.boxes:
                bx = Box(b.cls, x + b.x0 * s, y + b.y0 * s, x + b.x1 * s, y + b.y1 * s, b.role)
                boxes.append(bx)
        rows_meta.append({"slot": slot, "alpha": round(alpha, 3), "labeled": labeled,
                          "spec": row.spec.__dict__.copy()})

    # the overlay draws on top of the feed in game, so put its bright lines back over the new rows
    if n and rng.random() < P.p_overlay:
        ox0 = round(W - OVERLAY_X * H - fx0)
        oy0, oy1 = round(OVERLAY_Y[0] * H - fy0), round(OVERLAY_Y[1] * H - fy0)
        o = np.asarray(orig.convert("RGB")).astype(np.int16)
        region = np.zeros(o.shape[:2], bool)
        region[max(oy0, 0):max(oy1, 0), max(ox0, 0):] = True
        bright = (o.min(-1) > 185) & ((o.max(-1) - o.min(-1)) < 60)
        frac = bright[region].mean() if region.any() else 1.0
        if frac < 0.15:
            m = Image.fromarray(((bright & region) * 255).astype(np.uint8))
            crop.paste(orig, (0, 0), m)

    out = crop.convert("RGB")
    sig = rng.uniform(*P.blur_sigma)
    if sig > 0.05:
        out = out.filter(ImageFilter.GaussianBlur(sig))
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=rng.randint(*P.jpeg_q))
    out = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")

    sx, sy = CANON_W / cw, CANON_H / ch
    out = out.resize((CANON_W, CANON_H), Image.BILINEAR)
    out = ImageEnhance.Brightness(out).enhance(1 + rng.uniform(-P.brightness, P.brightness))
    out = ImageEnhance.Contrast(out).enhance(1 + rng.uniform(-P.contrast, P.contrast))
    ns = rng.uniform(*P.noise_sigma)
    if ns > 0.2:
        a = np.asarray(out).astype(np.float32)
        nprng = np.random.default_rng(rng.getrandbits(32))
        a += nprng.normal(0, ns, a.shape)
        out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

    final = []
    for b in boxes:
        cb = Box(b.cls, round(b.x0 * sx), round(b.y0 * sy), round(b.x1 * sx), round(b.y1 * sy), b.role)
        cb = _clip_box(cb, CANON_W, CANON_H, P.min_visible)
        if cb is not None:
            final.append(cb)
    return Composite(out, final, rows_meta)
