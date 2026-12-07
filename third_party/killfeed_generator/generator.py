from functools import lru_cache
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_PATH = os.path.join(BASE_DIR, "assets")
FONT_PATH = os.path.join(ASSETS_PATH, "fonts", "dinnextw1g_medium.otf")
ALPHA_THRESHOLD = 8  # alpha <= this counts as invisible for box fitting

FONT_SIZE = 66
IMG_HEIGHT = 128
AGENT_ICON_SIZE = (256, 128)
WEAPON_ICON_HEIGHT = 90
FLAG_ICON_SIZE = (72, 72)  # headshot and wallbang icons
PADDING = 40
TEXT_PADDING = 70
EDGE_GAP = int(TEXT_PADDING / 4)
ME_SIZE = 128
KILLER_BG_COLOR = (87, 222, 196)
VICTIM_BG_COLOR = (240, 91, 88)
TEXT_COLOR = (255, 255, 255, 255)
YELLOW = (255, 255, 86)
BORDER_W = 6
BORDER_H = 6
MASK_OFFSET = 30
EARLY = 128


def unpremultiply(img):
    """Undo premultiplied alpha on partly transparent pixels: rgb -> min(255, floor(rgb * 255 / a))."""
    if img.mode != 'RGBA': return img
    arr = np.array(img)
    a = arr[..., 3]
    m = (a > 0) & (a < 255)
    rgb = arr[..., :3][m].astype(np.int32)
    arr[..., :3][m] = np.minimum(255, rgb * 255 // a[m][:, None].astype(np.int32)).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


@lru_cache(maxsize=None)
def _icon(rel_path, size=None, rgba=False):
    """Load an asset once, resized and unpremultiplied. The cached image is shared: never draw on it."""
    img = Image.open(os.path.join(ASSETS_PATH, rel_path))
    if rgba:
        img = img.convert("RGBA")
    if size:
        img = img.resize(size)
    return unpremultiply(img)


@lru_cache(maxsize=None)
def _weapon_icon(rel_path):
    img = Image.open(os.path.join(ASSETS_PATH, rel_path))
    ratio = WEAPON_ICON_HEIGHT / img.height
    return unpremultiply(img.resize((int(img.width * ratio), WEAPON_ICON_HEIGHT)))


def _alpha_box(img, x, y, label, boxes):
    """Record the tight box of img's visible pixels when pasted at (x, y)."""
    a = img.getchannel("A") if img.mode == "RGBA" else Image.new("L", img.size, 255)
    bb = a.point(lambda v: 255 if v > ALPHA_THRESHOLD else 0).getbbox()
    if bb:
        boxes.append({"label": label, "box": [x + bb[0], y + bb[1], x + bb[2], y + bb[3]]})


def _shift_boxes(boxes, dx):
    for b in boxes:
        x0, y0, x1, y1 = b["box"]
        b["box"] = [x0 + dx, y0, x1 + dx, y1]


def _column_gradient(width, x0, colors):
    """Transparent width x IMG_HEIGHT RGBA image whose columns x0, x0+1, ... are filled with `colors`
    (one RGBA tuple per column, top to bottom). Same result as one full-height line per column."""
    arr = np.zeros((IMG_HEIGHT, width, 4), np.uint8)
    arr[:, x0:x0 + len(colors)] = np.array(colors, np.uint8)  # raises if a value is outside 0-255
    return Image.fromarray(arr, "RGBA")


def create_custom_me_mask(mx):
    off = MASK_OFFSET
    gt = max(1, mx - BORDER_W - EARLY)
    width = max(600, off + BORDER_W + gt + 10)
    mask = Image.new("L", (width, ME_SIZE), 0)
    draw = ImageDraw.Draw(mask)

    draw.rectangle([off, 0, off + BORDER_W - 1, ME_SIZE - 1], fill=255)

    # width always leaves room for the whole gradient, so gt never needs clamping to it
    half = gt // 2
    for x in range(gt):
        if x < half:
            a = 255
        else:
            step = gt - half
            a = int(255 * (gt - 1 - x) / (step - 1)) if step > 1 else 0
        draw.line([(off + BORDER_W + x, 0), (off + BORDER_W + x, BORDER_H - 1)], fill=a)
        draw.line([(off + BORDER_W + x, ME_SIZE - BORDER_H), (off + BORDER_W + x, ME_SIZE - 1)], fill=a)

    return mask

def create_killfeed(killer_name, victim_name, killer_agent, victim_agent, weapon,
                    is_headshot=False, is_player_kill=False, is_wallbang=False, numeral=None,
                    is_solid_bg=False, end_dark_pct=75, enemy_kill=False, same_team=False):
    """Render one kill-feed row and return (image, boxes).

    boxes are tight pixel boxes [x0, y0, x1, y1) of every pasted element, in final-canvas
    coordinates, as {"label": ..., "box": [...]} dicts.

    is_solid_bg:  False = legacy look (painted bg fades to transparent toward the ends)
                  True  = SOLID look (opaque bg; end_dark_pct darkens the outer ends)
    end_dark_pct: SOLID mode only — % of darkening at the far ends of the painted bg
                  (0 = flat solid, default 75). Solid end caps are painted over both ends.
    enemy_kill:   if True, the killer side uses the red team colour and the victim side
                  teal (the in-game colours follow the killer's team).
    same_team:    if True, both sides use the killer's colour (revive rows, where both
                  players are teammates).
    """
    boxes = []
    kc, vc = (VICTIM_BG_COLOR, KILLER_BG_COLOR) if enemy_kill else (KILLER_BG_COLOR, VICTIM_BG_COLOR)
    if same_team:
        vc = kc
    font = ImageFont.truetype(FONT_PATH, FONT_SIZE)

    killer_agent_img = _icon(os.path.join("agents", killer_agent), AGENT_ICON_SIZE)
    victim_agent_img = _icon(os.path.join("agents", victim_agent), AGENT_ICON_SIZE)
    weapon_img = _weapon_icon(weapon)

    temp = ImageDraw.Draw(Image.new("RGB", (0, 0)))
    kw = temp.textlength(killer_name, font=font)
    vw = temp.textlength(victim_name, font=font)
    ww = weapon_img.width

    hs_img = None
    wb_img = None
    if is_headshot:
        hs_img = _icon(os.path.join("icons", "headshot.png"), FLAG_ICON_SIZE)
    if is_wallbang:
        wb_img = _icon(os.path.join("icons", "wallbang.png"), FLAG_ICON_SIZE)

    left_text_x = int(AGENT_ICON_SIZE[0] + EDGE_GAP)
    weapon_left = int(left_text_x + kw + TEXT_PADDING)
    weapon_end = weapon_left + ww
    if wb_img or hs_img:
        weapon_end += PADDING
    if wb_img:
        weapon_end += int(wb_img.width + 10)
    if hs_img:
        weapon_end += int(hs_img.width + 10)
    mx = int(weapon_end + PADDING)
    right_text_x = int(mx + TEXT_PADDING)
    tw = int(right_text_x + vw + EDGE_GAP + AGENT_ICON_SIZE[0])

    k_shape = [(0, 0), (mx - 20, 0), (mx, IMG_HEIGHT // 2), (mx - 20, IMG_HEIGHT), (0, IMG_HEIGHT)]
    v_shape = [(mx - 35, 0), (tw, 0), (tw, IMG_HEIGHT), (mx - 35, IMG_HEIGHT), (mx, IMG_HEIGHT // 2)]

    canvas = Image.new("RGBA", (tw, IMG_HEIGHT), (0, 0, 0, 0))

    # Teal gradient bg (SOLID mode: opaque, optionally darkened toward the outer ends)
    teal_cols = []
    for x in range(mx + 1):
        if is_solid_bg:
            f = 1.0 - (end_dark_pct / 100.0) * (1.0 - x / mx)
            teal_cols.append(tuple(int(c * f) for c in kc) + (255,))
        else:
            teal_cols.append((*kc, int(255 * (x / mx))))
    teal = _column_gradient(tw, 0, teal_cols)
    m = Image.new("L", (tw, IMG_HEIGHT), 0)
    ImageDraw.Draw(m).polygon(k_shape, fill=255)
    canvas.paste(teal, (0, 0), m)

    # Red gradient bg
    rl = mx - 35
    md = tw - mx
    red_cols = []
    for x in range(rl, tw):
        d = abs(x - mx)
        if is_solid_bg:
            f = 1.0 - (end_dark_pct / 100.0) * (d / md)
            red_cols.append(tuple(int(c * f) for c in vc) + (255,))
        else:
            red_cols.append((*vc, max(0, int(255 * (1 - d / md)))))
    red = _column_gradient(tw, rl, red_cols)
    m = Image.new("L", (tw, IMG_HEIGHT), 0)
    ImageDraw.Draw(m).polygon(v_shape, fill=255)
    canvas.paste(red, (0, 0), m)

    # Edge rects
    canvas.paste(Image.new("RGBA", (120, 130), (*kc, 255)), (0, 0))
    canvas.paste(Image.new("RGBA", (120, 130), (*vc, 255)), (tw - 120, 0))

    # Me highlight
    if is_player_kill:
        canvas.paste(Image.new("RGBA", (120, 130), (*YELLOW, 255)), (0, 0))

    # Agent icons
    kill_hl_color = YELLOW if is_player_kill else kc
    killer_hl = Image.new("RGBA", killer_agent_img.size, (*kill_hl_color, 255))
    canvas.paste(killer_hl, (10, 0), killer_agent_img)
    canvas.paste(killer_agent_img, (0, 0), killer_agent_img)
    _alpha_box(killer_agent_img, 0, 0, "killer_agent", boxes)

    victim_flipped = ImageOps.mirror(victim_agent_img)
    victim_hl = Image.new("RGBA", victim_flipped.size, (*vc, 255))
    canvas.paste(victim_hl, (tw - AGENT_ICON_SIZE[0] - 10, 0), victim_flipped)
    canvas.paste(victim_flipped, (tw - AGENT_ICON_SIZE[0], 0), victim_flipped)
    _alpha_box(victim_flipped, tw - AGENT_ICON_SIZE[0], 0, "victim_agent", boxes)

    # Weapon
    weapon_y = (IMG_HEIGHT - weapon_img.height) // 2
    if weapon.replace("\\", "/").startswith("weapons/"):
        weapon_img = ImageOps.mirror(weapon_img)
    canvas.paste(weapon_img, (weapon_left, weapon_y), weapon_img)
    _alpha_box(weapon_img, weapon_left, weapon_y, "weapon", boxes)

    # Headshot / wallbang
    next_x = weapon_left + ww
    if wb_img or hs_img:
        next_x += PADDING
    if wb_img:
        wby = (IMG_HEIGHT - wb_img.height) // 2
        canvas.paste(wb_img, (next_x, wby), wb_img)
        _alpha_box(wb_img, next_x, wby, "wallbang", boxes)
        next_x += wb_img.width + 10
    if hs_img:
        hsy = (IMG_HEIGHT - hs_img.height) // 2
        canvas.paste(hs_img, (next_x, hsy), hs_img)
        _alpha_box(hs_img, next_x, hsy, "headshot", boxes)

    # Text
    draw = ImageDraw.Draw(canvas)
    ref = font.getbbox("Xy")
    text_center_y = int(IMG_HEIGHT / 2 - (ref[1] + ref[3]) / 2)
    draw.text((left_text_x, text_center_y), killer_name, font=font, fill=TEXT_COLOR)
    draw.text((right_text_x, text_center_y), victim_name, font=font, fill=TEXT_COLOR)

    # Me border on top
    if is_player_kill:
        mask = create_custom_me_mask(mx)
        me_hl = Image.new("RGBA", mask.size, (*YELLOW, 255))
        canvas.paste(me_hl, (-30, 0), mask)
        # the "me" highlight spans the whole row body
        boxes.append({"label": "me_row", "box": [0, 0, tw, IMG_HEIGHT]})

    # Me triangle (skip if numeral present)
    if is_player_kill and not numeral:
        tri = _icon(os.path.join("ui", "MeBorderTriangle.png"), rgba=True)
        tri_yellow = Image.new("RGBA", tri.size, (*YELLOW, 255))
        tri_c = Image.new("RGBA", tri.size, (0, 0, 0, 0))
        tri_c.paste(tri_yellow, (0, 0), tri)
        f = Image.new("RGBA", (canvas.width + tri.width, max(canvas.height, tri.height)), (0, 0, 0, 0))
        f.paste(tri_c, (0, (f.height - tri.height) // 2))
        f.paste(canvas, (tri.width, 0))
        canvas = f
        # row moved right by the triangle width; the marker joins the me_row box
        _shift_boxes(boxes, tri.width)
        tri_boxes = []
        _alpha_box(tri_c, 0, (f.height - tri.height) // 2, "me_row", tri_boxes)
        for b in boxes:
            if b["label"] == "me_row" and tri_boxes:
                t = tri_boxes[0]["box"]
                b["box"] = [min(b["box"][0], t[0]), min(b["box"][1], t[1]),
                            max(b["box"][2], t[2]), max(b["box"][3], t[3])]

    # Numeral
    if numeral:
        numeral_img = _icon(os.path.join("ui", f"Numeral_{numeral}.png"), rgba=True)
        new_width = canvas.width + numeral_img.width
        new_height = max(canvas.height, numeral_img.height)
        offset_x = 12
        f = Image.new("RGBA", (new_width, new_height), (0, 0, 0, 0))
        f.paste(canvas, (numeral_img.width, 0))
        f.paste(numeral_img, (offset_x, 30), numeral_img)
        canvas = f
        _shift_boxes(boxes, numeral_img.width)
        _alpha_box(numeral_img, offset_x, 30, f"numeral_{numeral}", boxes)

    return canvas, boxes
