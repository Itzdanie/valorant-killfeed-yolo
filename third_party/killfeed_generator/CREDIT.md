# Credit: FastAPI_KillfeedGenerator

- **Author:** mr-velosofy (Rahul Garg)
- **Upstream:** https://github.com/mr-velosofy/FastAPI_KillfeedGenerator
- **Commit copied:** `564f6e559ae81eda4867c8867ce430b5c215b35a` (2026-11-07)
- **Copied on:** 2026-12-01
- **License:** the upstream repository lists no license.
- **Permission:** on 2026-12-01 I asked the author if I could use and modify the generator for
  a school project, and the answer was that it was totally fine, no other conditions. I'm only
  using it for this course project (ECEN 4433, Fall 2026), and this credit stays with it.

## What was copied

- `generator.py` (modified, see below)
- `assets/` subfolders `abilities`, `agents`, `fonts`, `icons`, `special`, `ui`, `weapons`
  (unmodified, except that the reversed kill-streak numerals `ui/Rev_Numeral_*.png` were dropped
  because nothing here uses them)

Not copied (or since removed because nothing here uses them): the FastAPI web app (`main.py`,
`templates/`, `static/`), `assets/agents-icon/` (large portraits unused by the renderer),
deployment files, and the other generator variants (including `self_kill_generator.py`).

## My changes to `generator.py`

The drawing code is upstream's; the original is at the commit above.

1. `create_killfeed` returns `(image, boxes)` instead of saving a PNG to `generated_killfeeds/`.
   The save-to-disk path and its output folder are gone.
2. Every pasted element records a tight box: the bounding box of its alpha channel
   (alpha > 8) offset by the paste position, computed after resizing and mirroring.
   Recorded elements: killer agent, victim agent (mirrored), weapon/ability icon,
   wallbang, headshot, kill-streak numeral, and the "me" row highlight (row body + marker triangle).
3. When the canvas is widened on the left (marker triangle or numeral), recorded boxes are shifted.
4. New `enemy_kill=False` argument. When `True`, the killer side is drawn in the red team
   colour and the victim side in teal, as in game when an enemy gets the kill. Inside
   `create_killfeed` the four colour constants are replaced by two local team colours
   (`kc`, `vc`); with the default the colours are upstream's.
5. New `same_team=False` argument. When `True`, both sides use the killer's colour, as in
   game for revive rows (both players are teammates).
6. Speed-ups and tidy-ups with pixel-identical output (checked by hashing hundreds of rendered
   rows before and after):
   - asset images are loaded, resized and un-premultiplied once and then cached;
   - `unpremultiply` works on the whole image with numpy instead of pixel by pixel;
   - the two background gradients are filled column-wise with numpy instead of one
     `ImageDraw.line` call per column (the per-column colours are computed exactly as before);
   - unused constants removed, and headshot and wallbang share one icon-size constant.

Valorant agent portraits, weapon icons and other game art in `assets/` are property of
Riot Games, used under Riot's Legal Jibber Jabber fan-content policy.
