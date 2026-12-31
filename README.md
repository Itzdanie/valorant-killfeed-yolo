# Valorant kill-feed detector

Turns Valorant clips into a searchable list of kills. I trained the detector on synthetic images
first, then on real frames I corrected by hand. On clips it had never seen it reaches 0.98 mAP50 and
finds all 38 events I listed by hand.

This was my solo final project for ECEN 4433 at Oklahoma State, fall 2026.

One Ultralytics YOLO26n model finds every piece of each row in Valorant's top-right kill feed:
agent portraits, weapon and ability icons, the headshot and wallbang icons, the kill-streak
numeral, the yellow "me" highlight and the revive icon. A small Python layer then turns those
boxes into time-stamped events (who killed who, with what, headshot or not, assists, multikills,
revives, team kills) across the frames of a clip.

![Demo on a held-out test frame](docs/figures/demo.png)

*A held-out test frame (never used for training or tuning). Top to bottom: Sage revives
Reyna; Sage kills Reyna with a Vandal (headshot); I (Clove) kill Raze with a Vandal (headshot).*

The kill-feed generator started as someone else's project (see [Credits](#credits)); I changed it to
output boxes too. My part is that change, the pipeline that pastes its rows onto my own gameplay
frames, the real dataset, and the logic that turns detections into events. I also compare training
on synthetic images alone against fine-tuning on real ones.

## Quickstart

Python 3, plus `ffmpeg` and `ffprobe` on the PATH. A CPU is enough for everything except
training.

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
pytest                             # about 180 tests; 3 skip without the dataset
```

Download the trained weights,
[runC_best.pt](https://github.com/Itzdanie/valorant-killfeed-yolo/releases/download/v1.0/runC_best.pt)
(5.5 MB), and save them as `runs/runC_rare_ft/weights/best.pt`, or pass the path with `--weights`.

### One frame

```
python demo.py --image path/to/frame.png --out demo.png
```

Give it a full gameplay frame at any resolution (or an already-cropped feed with `--crop-done`).
It draws the boxes on a zoomed-in feed crop and prints the rows as JSON:

```
[{"row": 1, "kind": "revive", "killer": "agent_sage", "victim": "agent_reyna", ...},
 {"row": 2, "kind": "kill", "killer": "agent_sage", "weapon": "weapon_vandal", "victim": "agent_reyna", "headshot": true, ...},
 {"row": 3, "kind": "kill", "killer": "agent_clove", "weapon": "weapon_vandal", "victim": "agent_raze", "headshot": true, "me": true, ...}]
```

NMS is class-agnostic by default, so each icon gets one label. On the val splits that removed
every "two agent names on one portrait" case and raised exactly-right rows from 107 to 109 of
115. `--per-class-nms` puts the Ultralytics default back.

### A folder of clips

This is the part I wanted for match review in the first place: run it once over a folder of
clips, get one CSV row per event, then filter that instead of scrubbing through video.

```
python scripts/log_events.py --clips <clip folder> --csv runs/events.csv
python scripts/log_events.py --csv runs/events.csv --icon operator --killer-team enemy
python scripts/log_events.py --csv runs/events.csv --min-multikill 3
```

Filters: `--killer`, `--victim`, `--icon`, `--killer-team`, `--kind`, `--headshot`, `--me` (my
kills), `--min-multikill`. It samples one frame per second, about 3-4 s per 30-70 s clip on my CPU.
On the 5 event-test clips its output is identical to `eval_events.py`'s. With `--clips`, `-v` also
logs each row dropped as a misread, and the row it was taken for, to stderr.

The `assists` column doesn't come from the model, which is trained to ignore those small portraits.
`src/kfd/assists.py` compares the pixels left of the killer with the game's agent art, averaged over
every frame the row is up. On the four full matches I tuned it on, it read 257 of the 268 assists on
the game's scoreboards and gave no player too many. The other 11 have no portrait in the feed. On
two matches it had never seen it read 99 of 100; the last one happened while a menu covered the feed.

If the game ran at a 4:3 resolution stretched over a 16:9 screen, pass the seconds it did with
`--stretched 1106-1714`. In a third new match, with about 10 minutes of that, it missed 12 assists
there without the option and 3 with it. Kills made while a menu covers the feed can't be read at all.

## How it works

![Pipeline](docs/figures/pipeline.png)

1. **Splits and crop.** 72 of my Medal clips (1280×720, 60 fps) are grouped into play sessions,
   and each session goes into exactly one pool: `bg` (24 clips), `real_train` (24), `real_val`
   (8) or `real_test` (16). The scripts and `tests/` both check that no clip or session is in two
   pools. Sessions are built from every dated clip, including clips outside the length limits,
   and split wherever two recordings are more than 90 minutes apart (the old default was 30). Pools made
   before this change used the old grouping, so rerunning these commands can assign clips differently.
   Every frame is cropped to the feed and resized to 1024×435, so a row is always about
   39 px tall, in training and at inference (`kfd.frames.crop_feed`).
2. **Run A, synthetic only.** Rendered rows (0–6 per image) are scaled, blurred, JPEG-compressed
   and pasted onto background frames whose feed is empty. Frames with real rows would teach the
   model that rows are background, so `kfd.feed_activity` filters them out. That gives 5,000
   images, 90 classes and about 45k boxes. Horizontal flips are off: a flip swaps killer and
   victim and mirrors icons into shapes that don't exist in the game.

   ![Real feed crop (left) next to a synthetic composite (right)](docs/figures/composite_vs_real.png)
3. **Runs B and C, real data.** I found frames with new rows in the real pools, let Run A
   pre-label them and corrected every box in Roboflow (287 frames: 149 train, 45 val, 93 test).
   Run B fine-tunes Run A on the real train split plus 200 synthetic replay images, and adds a
   91st class, `special_revive`, because Run A kept reading revives as kills. That real set had
   only 2 ability-kill boxes for training, so I ran Run B over 336 unused clips, kept the rows it
   flagged as rare or unsure, and labelled 314 more frames (185 train, 25 val, 104 test). Run C
   fine-tunes Run B on all the real training frames plus 1,500 ability-heavy composites, some
   built from icons cut out of real frames where the generator's art is out of date.
4. **Events.** Boxes are grouped into rows by height. The leftmost agent is the killer, the
   rightmost is the victim, and the icon in between is the weapon or ability. A row is a
   `revive` if it has a revive icon, a `teamkill` if both sides share a team colour, and a
   `kill` otherwise; a victim with no killer is an environment kill. Rows are tracked across
   frames (they can vanish for up to 3 s, or 5 s if the very same row comes back, and only move up),
   and each event is timed at the first frame its row appears. A row seen for one frame where
   another row should be is that row misread, so it isn't counted. Multikills count kills by one player within 15 s; a
   visible kill-streak numeral can raise that count but never lower it.

## Results

The real test set is 16 clips, 93 frames and 611 boxes. The rare-row test set is 104 frames
(838 boxes) from separate clips, picked for ability, spike and team kills. Neither was used for
training or for picking thresholds.

![Runs A, B and C](docs/figures/run_comparison.png)

### Detection

| Model | Test set | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| Run A (synthetic only) | synthetic val (750 images) | 0.915 | 0.795 | 0.849 | 0.909 |
| Run A (synthetic only) | real test | 0.936 | 0.918 | 0.966 | 0.859 |
| Run B (synthetic → real) | real test | 0.963 | 0.924 | 0.836 | **0.946** |
| Run C (+ rare rows) | real test | **0.982** | **0.926** | **0.980** | 0.920 |
| Run B (synthetic → real) | rare-row test | 0.918 | 0.886 | **0.958** | 0.769 |
| Run C (+ rare rows) | rare-row test | **0.971** | **0.903** | 0.953 | **0.920** |

Precision and recall are at the confidence that gives each model its best mean F1; mAP50
doesn't depend on a threshold. Run A has no `special_revive` class, so the 3 revive boxes are
left out of its scores. Run C helps most on the rare rows: recall on Blade Storm goes
0 → 0.82, Headhunter 0 → 0.93, Hunter's Fury 0 → 0.70 and spike 0.71 → 1.00. Agents, common
weapons, `headshot`, `wallbang` and `me_row` sit at mAP50 0.98–1.00 for every run.
`scripts/eval_detection.py` writes the full per-class numbers.

### Events

Scored on 5 test clips with 38 events I listed by hand (3 of them revives). A predicted event
matches if it's the same kind and within 3 s; "all fields correct" also needs killer, victim,
weapon/ability and headshot to be right.

| Model | Event precision | Event recall | All fields correct (recall) | Killer | Victim | Weapon/ability | Headshot |
|---|---|---|---|---|---|---|---|
| Run A | 0.921 | 0.921 | 0.895 | 1.00 | 1.00 | 0.97 | 1.00 |
| Run B | 1.000 | 1.000 | 0.974 | 1.00 | 1.00 | 0.97 | 1.00 |
| **Run C** | 0.974 | **1.000** | **1.000** | 1.00 | 1.00 | **1.00** | 1.00 |

Run A calls all three revives kills, since it has no revive class. Runs A and B read Chamber's
Headhunter as a Sheriff once; Run C gets it right. Run C adds one event that never happened:
when the screen dims on death it reads one victim (Miks) as KAY/O, and the "changed" row counts
as a new kill. The table is from before the event logic learned to drop misreads like that one. Re-run
on the current code (December 30, 2026), Run C finds all 38 events with every field right and nothing
extra. I made that fix after seeing this mistake, so it isn't a fresh test of it.

![Good and failure cases](docs/figures/examples_runC.png)

*Run C. Left column: correct (the first two were Run B misses). Right column: failures. Numeral IV
read as III (they're one stroke apart at about 14 px), a victim misread on a dimmed death screen,
and a Sheriff half-hidden under my FPS overlay that got missed.*

## Data and models

Everything is in one OneDrive folder (opens for anyone signed in with an okstate.edu account):
[valorant-killfeed-yolo on OneDrive](https://ostatemailokstate-my.sharepoint.com/:f:/g/personal/daniel_ashwander_okstate_edu/IgARzFxf2IiHRK8xE8FExEihAQc1e-OY7rkz8QHY05jFf6w?e=fCCffr)

- `datasets/`, all made by me: `synth_v1.zip` (Run A), `real_v1.zip` (Run B), `rare_v1.zip`
  (Run C) and `events_gt.zip` (hand-listed event ground truth).
- `weights/`: `runA_best.pt`, `runB_best.pt` and `runC_best.pt`.
- The source clips are my own Medal recordings. I'm not sharing the raw clips, but every frame I
  used is in the datasets above.

## How to reproduce

Every script has `--help`, prints what it wrote, and only overwrites its own outputs; the ones
with randomness take `--seed` (default 0). Training runs in `notebooks/train_colab.ipynb` on a
Colab GPU.

<details>
<summary>All commands, clips to figures</summary>

```
# 1. clips -> pools -> frames
python scripts/index_clips.py   --clips "<folder with the Medal clips>" --out data/clip_index.csv
python scripts/make_pools.py    --index data/clip_index.csv --out data/clip_pools.json
python scripts/extract_frames.py --pools data/clip_pools.json --out data/frames

# 2. synthetic set (empty-feed backgrounds, 5,000 composites)
python scripts/select_bg.py     --frames data/frames --out data/bg_empty.csv
python scripts/make_synth.py    --n 5000 --out data/synth --seed 0
python scripts/export_zip.py    --src data/synth --out data/export/synth_v1.zip

# 3. Run A: upload the zip to Google Drive and run the Run A cells of notebooks/train_colab.ipynb

# 4. real set: select frames, pre-label with Run A, correct in Roboflow, import
python scripts/select_real.py   --frames data/frames --out data/real
python scripts/export_prelabels.py --weights runs/runA_synth/weights/best.pt --out data/labeling
# (the import stops if a selected frame isn't in the export; my export lacks one, so it needs --allow-missing)
python scripts/import_roboflow.py --zip data/labeling/export_v1.zip --out data/real_v1

# 5. Run B: replay set + zip, then the Run B cells of the notebook
python scripts/make_synth.py    --n 200 --val-frac 0 --p-revive 0.06 --p-teamkill 0.05 --p-numeral 0.18 --seed 1 --out data/replay_v1
python scripts/export_zip.py    --src data/real_v1 data/replay_v1 --names real replay --out data/export/real_v1.zip

# 6. events on the held-out test clips (repeat with each run's weights)
python scripts/eval_events.py   --weights runs/runB_real_ft/weights/best.pt --gt data/events_gt --out runs/events_runB_real_ft

# 7. rare rows (ability, environment and team kills): mine unused clips with Run B, label, Run C
python scripts/make_rare_pools.py --index data/clip_index.csv --used data/clip_pools.json --out data/clip_pools_rare.json
python scripts/mine_rare.py     --pools data/clip_pools_rare.json --weights runs/runB_real_ft/weights/best.pt --out data/rare
python scripts/build_rare_set.py --mined data/rare --pools data/clip_pools_rare.json --out data/rare_real --max 185 25 104
python scripts/export_prelabels.py --weights runs/runB_real_ft/weights/best.pt --real data/rare_real --out data/labeling_rare
python scripts/import_roboflow.py --zip data/labeling_rare/export_v1.zip --real data/rare_real --out data/rare_v1
python scripts/cut_icons.py     --data data/real_v1 data/rare_v1 --splits train --out data/icons_real
python scripts/make_synth.py    --n 1500 --val-frac 0 --p-ability 0.45 --p-special 0.08 --p-revive 0.04 --p-teamkill 0.05 --p-numeral 0.15 --extra-assets data/icons_real --p-extra 0.6 --seed 2 --out data/rare_synth
python scripts/export_zip.py    --src data/real_v1 data/rare_v1 data/rare_synth --names real rare rare_synth --out data/export/rare_v1.zip
# then the Run C cells of the notebook

# 8. evaluation of all runs on both test sets, figures
python scripts/eval_detection.py --runs runs/runA_synth runs/runB_real_ft runs/runC_rare_ft --data data/real_v1/dataset.yaml --out deliverables/test_metrics_abc.json
python scripts/eval_detection.py --runs runs/runB_real_ft runs/runC_rare_ft --data data/rare_v1/dataset.yaml --out deliverables/rare_test_metrics_bc.json
python scripts/eval_events.py   --weights runs/runC_rare_ft/weights/best.pt --gt data/events_gt --out runs/events_runC_rare_ft
python scripts/make_figures.py  --out deliverables/figures
```

Training settings (all runs): YOLO26n, `imgsz=1024`, `batch=-1`, `seed=0`, `freeze=10`,
`fliplr=0`, `flipud=0`, `degrees=0`, `scale=0.3`, mosaic with `close_mosaic=10`. Run A: 50
epochs, patience 15. Run B: 30 epochs, patience 10, from Run A's `best.pt`, real train split ×3.
Run C: 40 epochs, patience 12, from Run B's `best.pt`, real train ×3 plus ×4 more for frames with
an ability icon.

</details>

## Repo layout

```
src/kfd/        render.py (generator wrapper -> image + boxes), classes.py (class list from asset names,
                YOLO label files), composite.py (rows onto real frames), frames.py (clip index, play
                sessions, frame manifest, ffmpeg sampling, canonical crop), feed_activity.py
                (empty-feed / team-colour test), events.py (detector call -> rows -> events),
                assists.py (assist portraits matched to agent art), model.py (safe loading of .pt weights)
scripts/        one script per pipeline step (see "How to reproduce")
configs/        classes.txt (91 classes, fixed ids; `python -m kfd.classes` rewrites it)
notebooks/      train_colab.ipynb (Runs A, B and C, plus evaluation, on Colab)
tests/          box bounds, label format, clip-split leaks, Roboflow import, broken clips, event logic,
                assists, safe weight loading
docs/figures/   the figures in this README
third_party/    the kill-feed generator (modified copy), with CREDIT.md
demo.py         one frame in -> annotated image + event list out
```

## Limitations

- The scores lean toward the models that pre-labelled the data. 74% of the real test boxes are
  Run A's boxes left as-is, and the rare-row test frames were both picked and pre-labelled with
  Run B, so read that set as "how much did Run C fix", not as an unbiased estimate.
- The test sets are small. Many classes have fewer than 3 test boxes, most ability, spike and
  team-kill classes have under 10, and the event test is 5 clips and 38 events. Team colour isn't
  in the event ground truth; I checked it by eye on the 39 predicted events (37 right, 2 blank,
  none flipped).
- Some icons are close to indistinguishable at this size. Numerals IV and V are about 14 px tall,
  one stroke apart, and often come out as III. Chamber's Headhunter looks almost identical to the
  Sheriff, and since Chamber can buy a Sheriff, knowing the killer doesn't settle it. The
  generator only has Sage's revive icon, so the other revive variants come from real labels only.
- It reads full matches as well as clips, but it doesn't know about rounds: times are seconds into the
  video. Everything I scored was 720p (1080p and 1440p should crop the same way, but I haven't
  measured them), and `--me` only flags my kills, not my deaths.

## Credits

Numbered as in the presentation's references slide.

1. **Detector:** [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), version 8.4.224,
   licensed under [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). The
   pretrained `yolo26n.pt` weights I started from are Ultralytics', same license. Since my code
   uses the library, the project is distributed under AGPL-3.0 terms.
2. **Synthetic-to-real training:** J. Tobin et al., ["Domain Randomization for Transferring Deep
   Neural Networks from Simulation to the Real World"](https://arxiv.org/abs/1703.06907), IROS 2017.
   The compositor's random backgrounds, scale, blur, compression and colour changes follow this idea.
3. **Kill-feed generator:** [FastAPI_KillfeedGenerator](https://github.com/mr-velosofy/FastAPI_KillfeedGenerator)
   by mr-velosofy. The author said on 12/1/26 that I could use and modify it for this project.
   My modified copy is in `third_party/killfeed_generator/`; `CREDIT.md` there has the upstream
   commit it came from, the permission and every change.
4. **Labelling:** [Roboflow](https://roboflow.com), for correcting the boxes.
5. **Game art:** Valorant agent portraits, weapon and ability icons and other game art belong to
   Riot Games. I use them under Riot's ["Legal Jibber Jabber"](https://www.riotgames.com/en/legal)
   fan-content policy. This project isn't endorsed by Riot Games.

Frameworks: PyTorch, NumPy, Pillow, OpenCV, Matplotlib, PyYAML, pytest, FFmpeg.
