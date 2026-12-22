# HUD Vision

Helmet-style heads-up display on a live camera, rendered at Full HD or higher (native screen resolution).
YOLO26 detection + BoT-SORT tracking, temporal filtering for accurate labels, range to each target,
closing speed, time to contact, a threat assessment, a primary-target lock and safety alerts.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate             # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**NVIDIA GPU (strongly recommended).** The default `pip install torch` is CPU-only, which forces a small
model and low frame rates. Install the CUDA build instead (pick the CUDA version your driver supports,
see pytorch.org), for example:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
```
Check it with `python -c "import torch; print(torch.cuda.is_available())"`, which should print `True`.

**TensorRT (recommended with an NVIDIA GPU): about 3x faster AI, same detections.**
```bash
pip install tensorrt-cu13            # match your CUDA build (cu12 for CUDA 12)
python hud.py --engine build         # one time, about 10 minutes: compiles the model for this GPU
```
After that the HUD uses the engine automatically (the HUD shows `YOLO26L TRT`). The engine is made for
one camera shape (e.g. `yolo26l_544x960.engine` for 16:9 cameras); a camera with another shape uses
PyTorch until you build again with `--engine build`. `--engine off` forces PyTorch. On an RTX 4050
laptop: model 26 ms → 6 ms, detection with tracking 25 ms → 14 ms, so the HUD keeps up with a 30 FPS
camera (PyTorch: about 21 FPS).

**Laptops: run on mains power.** On battery, Windows and the GPU driver throttle heavily, and the
frame rate can drop by half or more.

## Run
```bash
python hud.py                      # webcam, fullscreen, best model for your hardware
python hud.py --windowed           # in a window
python hud.py --depth              # add Depth Anything V2 metric depth (better ranging, slower)
python hud.py --source phone       # the phone's own camera, through its browser (see below)
python hud.py --source clip.mp4    # a video file (or an image) instead of the webcam
python hud.py --save demo.mp4      # record the HUD (real-time speed, encoded in the background)
python hud.py --display 1920x1080  # force a render resolution (default: native screen resolution)
python hud.py --calibrate          # stand exactly 2 m away; pass the printed number as --focal
python hud.py --source phone --collect   # also save training frames (see "Training on your own data")
```

| Key | Action |
|---|---|
| `Q` / `Esc` | quit |
| `F` | fullscreen on/off |
| `O` | filter: all objects / priority only (people, vehicles, animals) |
| `S` | save a snapshot (PNG) |
| `D` | depth view on/off (with `--depth`) |
| `C` | mark this frame for training: "the HUD got this wrong" (with `--collect`) |
| `H` | show the key help again |

Useful options: `--conf 0.45` (confidence a track needs before it is shown), `--proximity 1.0`
(proximity-warning distance in metres), `--hfov 70` (camera field of view, used for ranging),
`--model yolo26x.pt` (largest model: most accurate, slowest).

## Using a phone as the camera (nothing to install on the phone)
The phone's own camera streams to the laptop through the phone's normal browser (Chrome or Samsung
Internet). The laptop GPU runs the large, accurate model; the phone only supplies the video and, if
you want, shows the finished HUD full-screen.

The phone compresses the camera with its hardware video encoder (H.264, about 5 Mbit/s) and sends it
over one connection; the HUD view comes back as H.264 from the laptop GPU (NVENC). That is roughly a
tenth of the data of sending separate pictures, so ordinary Wi-Fi or a phone hotspot keeps up with
30 FPS. When the network falls behind, frames are skipped before they are compressed, so the picture
never lags behind reality.

1. Put the phone and the laptop on the **same Wi-Fi**, or connect the laptop to the **phone's hotspot**.
2. Run `python hud.py --source phone`. The HUD window shows a QR code and a link.
3. Scan the QR code with the phone camera (or type the link into Chrome).
4. The browser warns that the connection is not private, because the laptop uses its own self-signed
   certificate. Tap **Advanced → Proceed**. You only need to do this again after clearing browser data.
5. Tap **Allow** for the camera and hold the phone sideways. The HUD starts on its own.
6. Optional: tap **HUD view** on the phone to see the HUD full-screen there (for a phone-in-helmet
   setup); swipe back to leave it.

Keep the page open and the screen on (the page keeps it awake). If the link drops, the HUD shows
`PHONE LINK LOST` and carries on as soon as frames arrive again.

The phone page shows the link at the top: codec (`H.264 HW` is best), camera FPS, upload Mbit/s,
HUD FPS and AI time. The laptop HUD shows `PHONE · H.264 HW · 30 FPS` under its telemetry.

Options: `--phone-mbps 5` (camera bitrate; lower it on weak Wi-Fi), `--phone-res 1280x720` (the AI
works at 960 px, so more resolution mostly costs bandwidth), `--phone-view-width 0` (HUD view
resolution, 0 = full), `--phone-port 8443`.

Calibrate ranging for the phone lens once: `python hud.py --source phone --calibrate`, stand exactly
2 m away, then always pass the printed number as `--focal <number>` (with the same `--phone-res`).

**Troubleshooting**
- *Page does not open:* check both devices are on the same network. Some public or campus Wi-Fi blocks
  devices from reaching each other: use the phone's hotspot instead. The first time, Windows may ask
  whether Python can accept connections; allow it.
- *"Camera blocked":* tap the icon left of the address → Permissions → Camera → Allow, then *Try again*.
- *Laptop not reachable* on the phone: the HUD is not running, or it was restarted. Each run uses a new
  link, so scan the new QR code.
- *Low camera FPS on the phone page:* if it says `JPEG` instead of `H.264`, update Chrome on the phone.
  If upload Mbit/s is far below the bitrate, the Wi-Fi is weak: move closer, use 5 GHz, or lower
  `--phone-mbps`. Adding `&codec=vp8` or `&codec=jpeg` to the link forces another codec for testing.

The link has a random key, so other devices on the network cannot send frames or watch the HUD.

**Other ways:** a webcam app such as DroidCam, or Windows 11 Phone Link → *Use as a connected camera*.
Find the camera number with `python hud.py --list-cameras` (use the one marked `LIVE`) and run
`python hud.py --source <number>`. If it shows `NO PICTURE` (black, or a crossed-out phone icon), the
app's PC client is not connected to the phone. IP-camera apps work with their URL:
`python hud.py --source http://<phone-ip>:<port>/video`.

## What the HUD shows
- **Targets**: people, vehicles and animals get corner brackets and a card (name, range, confidence,
  and closing speed / time to contact when something is approaching). Everyday objects get a quiet
  one-line label so they don't compete for attention.
- **Primary target** (left panel + rotating lock ring): the most threatening person, vehicle or animal.
  The lock only switches when another contact is clearly more threatening.
- **Contacts** (right panel): everything in view, highest threat first.
- **Alerts** (top centre, only when needed): `PROXIMITY WARNING` (closer than `--proximity`),
  `COLLISION RISK` (contact in under 2.5 s), `APPROACHING` (contact in under 6 s).
- **Threat**: `LOW` (cyan), `CAUTION` (amber), `HIGH` (red). Motion toward you counts most: something
  standing still nearby is at most CAUTION, something closing fast is HIGH.
- **Telemetry**: clock, model and GPU, frame rate and detection time, ranging mode.

## How accuracy is achieved
1. **The right model for the hardware**: YOLO26-L at 960 px on a GPU, YOLO26-S at 640 px on CPU.
   960 px tested better than 1280 px, which lowered confidence on large, close objects.
2. **Full camera resolution**: the webcam is opened at its best resolution (e.g. 1280x720) instead of the
   640x480 default.
3. **Track confirmation**: an object is shown only after several frames at a solid average confidence,
   so single-frame phantoms never appear.
4. **Label voting**: each track's label is a confidence-weighted vote over its history, so one bad frame
   cannot rename it. The confidence shown is the confidence in *that* label.
5. **One object, one label**: overlapping detections of the same region under different labels (e.g. the
   top of a head seen as both "person" and "cat") are reduced to the better-supported one.
6. **Tuned tracker** (`hud_tracker.yaml`): strict about starting tracks, forgiving about keeping them,
   with camera-motion compensation for head movement.
7. **Smoothing**: adaptive box smoothing (steady when still, responsive when moving), range smoothing
   and a noise deadband on closing speed.

## Ranging and its limits
Without `--depth`, range comes from the apparent size of objects of known size (a person is about
1.70 m tall). Edges cut off by the frame are handled: the other dimension is used, and if every side is
cut off the value is shown as an upper bound (`< 0.6 m`). Size-based ranging can't know when only part
of a body is visible (a hand or a head close to the lens), and it doesn't apply to objects without a
typical size; those show `—`. `--depth` measures depth directly for every object, at a frame-rate cost.

The detector knows the 80 COCO classes. Anything outside them (for example a hand on its own) is either
not shown or shown as the closest class it resembles.

## Training on your own data
The detector was trained on COCO, a general photo collection. It has never seen *your* camera, rooms,
streets and objects, which is where most wrong labels come from. Fine-tuning it on a few hundred of your
own frames, especially the ones it gets wrong, is the most effective way to improve accuracy.
Everything runs on this laptop; no other app or online service is needed.

**1. Collect** while you use the HUD normally:
```bash
python hud.py --source phone --collect
```
It saves raw camera frames (no HUD drawn on them) into `data/collect/`, choosing the ones the AI finds
hard: a label that flips, the detector disagreeing with a confirmed object, two labels on one object, an
object seen many times but never confident, a low-confidence detection, plus a routine frame every 10 s.
Blurred frames and repeats of the same scene are skipped; the HUD frame rate is unaffected.
**When the HUD shows something wrong, press `C`** (or **MARK** on the phone): that frame is saved and
reviewed first. The HUD shows `COLLECT · n FRAMES` at the top right.
Aim for 500-1,500 frames from different places, times of day and distances.
Own photos or videos can be added too: `python dataset.py import D:/my_photos`.

**2. Pre-label** with a stronger "teacher" AI (YOLO26-X at the image's own resolution and 1.25x,
mirrored, results fused; downloaded on first use; about 1 phone frame per second, so ~15 min per 1,000):
```bash
python dataset.py prelabel
```
Measured against COCO's official labels, the teacher's boxes needed 12% fewer corrections than the live
model's, with 38% fewer false boxes.

**3. Review**, the only manual step:
```bash
python review.py
```
Frames open hardest-first with the AI's boxes drawn; uncertain ones are marked `CHECK`. Fix what is
wrong and press **Space** to accept. Box **every** object of a known class in the frame, not just the
wrong one: an unboxed object teaches the AI that it is background.

| In review | Action |
|---|---|
| drag on empty space / on a corner or edge / inside a box | new box / resize / move |
| click / right-click | select / delete a box |
| `C` or `Tab` | change class: type to search; a new name creates a new class |
| `1`-`9` | the most-used classes |
| `X` / `Delete`, `Ctrl+Z` | delete box, undo |
| `Space` / `Enter` | accept the frame and go to the next |
| `B` | skip a useless frame (blurred, covered); it is left out of training |
| `R` | restore the AI's boxes |
| `←` `→`, wheel, `Shift`+drag, `Z` | previous / next frame, zoom, pan, reset zoom |
| `Q` | save and quit (labels are also saved as you go) |

`python dataset.py stats` shows progress and which classes need more examples.

**4. Build the dataset**: reviewed frames only, split into whole scenes, so near-identical neighbouring
frames never end up on both sides of the train / test line:
```bash
python dataset.py build                                   # 70 / 15 / 15 % of scenes
python dataset.py build --test-sessions session_20261230_101500   # best: a day / place kept for testing
```

**5. Train** (fine-tunes the current model; settings chosen for the 6 GB RTX 4050; plug the laptop in):
```bash
python train.py
```
Afterwards it saves the best epoch as `models/hud-<date>-<time>.pt`, compares it with the current model
on the held-out test frames, prints a verdict and the command that puts it into the HUD:
```bash
python hud.py --source phone --model models/hud-20261224-0130.pt --engine build
```
`--engine build` makes its TensorRT engine once (~10 min). Each engine remembers the weights it was
built from: after a retrain under the same file name the HUD never uses the old engine (it says so, runs
PyTorch, and `--engine build` makes the new one).

**Comparing models** at any time: `python evaluate.py --models yolo26l.pt models/hud-....pt`. Besides
mAP it reports what you would see in the HUD: wrong labels, false alarms and missed objects per 100
frames, the most common confusions ("chair -> couch"), the best `--conf` for each model, and a 95%
confidence interval. It only says "switch" when the improvement is larger than luck on your test set.

Notes:
- **New object types** (for example "door" or "stairs") can be created in the review tool. Give each at
  least 100 boxes. Adding a class retrains the model's class layer, so mix in COCO images to keep the old
  classes: `python dataset.py build --replay D:/coco/coco.yaml`. Add the new class's typical size to
  `REAL_SIZE_M` in `vision.py` for ranging.
- `data/` and `runs/` stay on this laptop; git ignores them.

## Files
- `hud.py`: entry point: camera capture, detection worker thread, main loop, controls, recording
- `vision.py`: perception: track confirmation, label voting, de-duplication, ranging, threat, alerts
- `render.py`: the Full-HD HUD renderer (and the phone pairing screen)
- `phonecam.py` + `phone.html`: phone camera link (HTTPS server on the laptop + the page the phone opens)
- `hud_tracker.yaml`: tracker settings
- `collect.py`: collect mode (chooses and saves the frames worth training on, with pre-labels)
- `dataset.py`: training data: `stats`, `import`, `prelabel` (teacher model), `build` (train / val / test split)
- `review.py`: the built-in labelling tool
- `train.py`: fine-tuning, then the automatic comparison with the current model
- `evaluate.py`: model comparison on your own frames (mAP, HUD mistakes, confusions, confidence interval)
- `tests/`: behaviour tests (`python -m pytest tests`, or run each file directly)
