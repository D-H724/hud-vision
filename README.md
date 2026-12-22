# HUD Vision

A helmet-style heads-up display ("Iron Man HUD") drawn over a live camera feed. It detects and tracks
people, vehicles, animals and everyday objects, estimates how far away they are and how fast they are
approaching, ranks them by threat, and shows only what the wearer needs, rendered at Full HD or the
screen's native resolution.

The camera can be a webcam, a video file, or **a phone's own camera through its web browser**, with no
app to install. The laptop's GPU runs the AI and can send the finished HUD back to the phone, so the
phone can be mounted in a helmet. The project also includes its own tools to **collect, label, train
and evaluate**, so the detector can be improved on footage from the places where it is actually used.

> **Not a safety device.** HUD Vision is a personal prototype. Its ranges are estimates, and it can
> miss objects or name them wrongly. Do not rely on it to avoid hazards.

## Contents
- [Purpose](#purpose)
- [Features](#features)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Setup](#setup)
- [Quick start](#quick-start)
- [Run](#run)
- [Using a phone as the camera](#using-a-phone-as-the-camera-nothing-to-install-on-the-phone)
- [What the HUD shows](#what-the-hud-shows)
- [How accuracy is achieved](#how-accuracy-is-achieved)
- [Ranging and its limits](#ranging-and-its-limits)
- [Performance](#performance)
- [Training on your own data](#training-on-your-own-data)
- [Development history](#development-history)
- [Key design decisions](#key-design-decisions)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Limitations](#limitations)
- [Possible next steps](#possible-next-steps)
- [Credits and licences](#credits-and-licences)

## Purpose
HUD Vision explores what a wearable, real-time situational-awareness display can do with consumer
hardware: a gaming laptop and an ordinary phone. The goals that shaped it:

- **Show the important things, clearly.** A cluttered overlay is worse than none. People, vehicles and
  animals get full target cards; everyday objects get a quiet label; alerts appear only when something
  is close or approaching.
- **Be right.** A label that flickers or a phantom box destroys trust in the display, so detections must
  hold up over several frames before they are shown, and one bad frame cannot rename an object.
- **Keep up with real time.** At 30 FPS from a phone over Wi-Fi, the picture must never lag behind
  reality.
- **Need nothing extra.** No phone app, no cloud service, no external labelling software. Everything
  runs on the laptop, and the phone only needs its browser.
- **Get better with use.** A general-purpose model makes mistakes in specific places. The HUD itself
  collects the frames it gets wrong, so the model can be fine-tuned on exactly those.

## Features
- **Detection and tracking:** YOLO26-L at 960 px with a tuned BoT-SORT tracker, including camera-motion
  compensation for head movement.
- **Accuracy filtering:** an object is shown only after several confident frames, labels are decided by
  a vote over the object's history, and duplicate labels on one object are removed.
- **Ranging:** distance comes from the apparent size of objects of known size (with special handling
  for objects cut off by the frame edge), or optionally from Depth Anything V2 metric depth.
- **Motion and threat:** closing speed, time to contact, a LOW / CAUTION / HIGH threat level, a
  primary-target lock, and PROXIMITY / COLLISION / APPROACHING alerts.
- **Full-HD futuristic HUD:** visor tint, translucent glass panels, glow, and sharp TrueType text, laid
  out so cards never cover each other or the panels.
- **Phone camera over Wi-Fi:** browser-only, using the phone's hardware H.264 encoder through
  WebCodecs. The laptop shows a QR code to pair, and the link is protected by HTTPS with a random key.
  An optional HUD view sends the finished HUD back to the phone as hardware (NVENC) H.264 video.
- **TensorRT acceleration:** a one-time FP16 engine build makes model inference about 4.5× faster than
  PyTorch (detection with tracking about 2×), with the same detections.
- **Recording and snapshots:** the HUD can be recorded to video in real time, encoded in the background.
- **Training toolkit:**
  - Collect mode picks the hard frames automatically.
  - A larger "teacher" model pre-labels them.
  - A built-in labelling tool is used to fix the labels.
  - A leak-free dataset split, fine-tuning, and a statistically honest comparison with the current model.

## How it works
```
 camera ── webcam / video file / phone browser (H.264 over a WebSocket, decoded with PyAV)
   │        newest frame only: lag never builds up
   ▼
 detection worker thread ── YOLO26-L (TensorRT FP16 or PyTorch) + BoT-SORT tracking
   │        boxes, classes, confidences, track ids
   ▼
 vision.TrackManager ── confirmation · label voting · de-duplication · ranging ·
   │                    closing speed · time to contact · threat · primary target · alerts
   ▼
 render.HUDRenderer ── Full-HD compositing: visor, glass panels, bloom, TrueType text
   │
   ├─► display thread (window)          ├─► Recorder (--save, background encoding)
   ├─► phone HUD view (NVENC H.264)     └─► Collector (--collect, saves frames for training)
```
The pipeline runs in two stages: while the worker thread detects frame *N*, the main thread renders
frame *N − 1* with that frame's own detections, so boxes always line up with the picture. Showing the
window (about 15 ms per Full-HD frame) happens on its own thread, so it overlaps with drawing the next
frame.

## Requirements
- Python 3.10 or newer (developed on 3.12)
- An NVIDIA GPU with the CUDA build of PyTorch is strongly recommended. Without one, the HUD falls back
  to a smaller model at lower resolution on the CPU.
- For the phone camera: Chrome or Samsung Internet on the phone, on the same Wi-Fi as the laptop (or
  the laptop on the phone's hotspot).

**Development and test machine:**
- Windows 11 laptop with an Intel i7-13700HX
- NVIDIA GeForce RTX 4050 Laptop GPU (6 GB)
- 16 GB RAM
- 1920×1200 display
- Ultralytics 8.4, PyTorch 2.16 (CUDA 13.2), OpenCV 5.1, TensorRT 10.16

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate             # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**NVIDIA GPU (strongly recommended).** The default `pip install torch` is CPU-only, which forces a small
model and low frame rates. Install the CUDA build instead. Pick the CUDA version your driver supports
(see pytorch.org), for example:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
```
Check it with `python -c "import torch; print(torch.cuda.is_available())"`, which should print `True`.

**TensorRT (recommended with an NVIDIA GPU): about 4.5× faster model inference, same detections.**
```bash
pip install tensorrt-cu13            # match your CUDA build (cu12 for CUDA 12)
python hud.py --engine build         # one time, about 10 minutes: compiles the model for this GPU
```
After that, the HUD uses the engine automatically and shows `YOLO26L TRT`. The engine is made for one
camera shape, for example `yolo26l_544x960.engine` for 16:9 cameras. A camera with another shape uses
PyTorch until you build again with `--engine build`. `--engine off` forces PyTorch.

**Laptops: run on mains power.** On battery, Windows and the GPU driver throttle heavily, and the
frame rate can drop by half or more.

The model weights (`yolo26l.pt` and others) download automatically on first use.

## Quick start
```bash
python hud.py --source phone --engine build   # first run: builds the TensorRT engine, then shows a QR code
```
Scan the QR code with the phone, tap **Advanced → Proceed** on the certificate warning, allow the
camera, and hold the phone sideways. After the first run, `python hud.py --source phone` is enough.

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
python hud.py --list-cameras       # list cameras, marked LIVE or NO PICTURE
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

Useful options:
- `--conf 0.45`: the confidence a track needs before it is shown
- `--proximity 1.0`: the proximity-warning distance in metres
- `--hfov 70`: the camera's field of view, used for ranging
- `--model yolo26x.pt`: the largest model (most accurate, slowest)

## Using a phone as the camera (nothing to install on the phone)
The phone's own camera streams to the laptop through the phone's normal browser (Chrome or Samsung
Internet). The laptop GPU runs the large, accurate model. The phone only supplies the video and, if
you want, shows the finished HUD full-screen.

The phone compresses the camera feed with its hardware video encoder (H.264, about 5 Mbit/s) and sends
it over a single connection. The HUD view comes back as H.264 from the laptop GPU (NVENC). That is
roughly a tenth of the data of sending separate JPEG pictures, so ordinary Wi-Fi or a phone hotspot
keeps up with 30 FPS. When the network falls behind, frames are skipped before they are compressed, so
the picture never lags behind reality.

1. Put the phone and the laptop on the **same Wi-Fi**, or connect the laptop to the **phone's hotspot**.
2. Run `python hud.py --source phone`. The HUD window shows a QR code and a link.
3. Scan the QR code with the phone camera, or type the link into Chrome.
4. The browser warns that the connection is not private, because the laptop uses its own self-signed
   certificate. Tap **Advanced → Proceed**. You only need to do this again after clearing browser data.
5. Tap **Allow** for the camera and hold the phone sideways. The HUD starts on its own.
6. Optional: tap **HUD view** on the phone to see the HUD full-screen there (for a phone-in-helmet
   setup). Swipe back to leave it.

Keep the page open; it keeps the screen awake. If the link drops, the HUD shows `PHONE LINK LOST` and
carries on as soon as frames arrive again.

The bar at the top of the phone page shows the codec (`H.264 HW` is best), camera FPS, upload Mbit/s,
HUD FPS and AI time. The laptop HUD shows `PHONE · H.264 HW · 30 FPS` under its telemetry.

Options:
- `--phone-mbps 5`: the camera bitrate; lower it on weak Wi-Fi.
- `--phone-res 1280x720`: the AI works at 960 px, so a higher resolution mostly costs bandwidth.
- `--phone-view-width 0`: the HUD view resolution (0 = full).
- `--phone-port 8443`

Calibrate ranging for the phone lens once: run `python hud.py --source phone --calibrate`, stand
exactly 2 m away, then always pass the printed number as `--focal <number>`, with the same
`--phone-res`.

**Troubleshooting**
- *The page does not open:* check that both devices are on the same network. Some public or campus
  Wi-Fi networks block devices from reaching each other; use the phone's hotspot instead. The first
  time, Windows may ask whether Python can accept connections; allow it.
- *"Camera blocked":* tap the icon left of the address, then Permissions → Camera → Allow, then
  *Try again*.
- *"Laptop not reachable" on the phone:* the HUD is not running, or it was restarted. Each run uses a
  new link, so scan the new QR code.
- *Low camera FPS on the phone page:* if it says `JPEG` instead of `H.264`, update Chrome on the phone.
  If upload Mbit/s is far below the bitrate, the Wi-Fi is weak: move closer, use 5 GHz, or lower
  `--phone-mbps`. Adding `&codec=vp8` or `&codec=jpeg` to the link forces another codec for testing.

The link has a random key, so other devices on the network can't send frames or watch the HUD.

**Other ways to use a phone:** a webcam app such as DroidCam, or Windows 11 Phone Link → *Use as a
connected camera*. Find the camera number with `python hud.py --list-cameras` (use the one marked
`LIVE`) and run `python hud.py --source <number>`. If it shows `NO PICTURE` (black, or a crossed-out
phone icon), the app's PC client is not connected to the phone. IP-camera apps work with their URL:
`python hud.py --source http://<phone-ip>:<port>/video`.

## What the HUD shows
- **Targets:** people, vehicles and animals get corner brackets and a card with their name, range,
  confidence, and closing speed or time to contact when something is approaching. Everyday objects get
  a quiet one-line label so they don't compete for attention.
- **Primary target** (left panel and rotating lock ring): the most threatening person, vehicle or
  animal. The lock only switches when another contact is clearly more threatening.
- **Contacts** (right panel): everything in view, highest threat first.
- **Alerts** (top centre, only when needed): `PROXIMITY WARNING` (closer than `--proximity`),
  `COLLISION RISK` (contact in under 2.5 s), `APPROACHING` (contact in under 6 s).
- **Threat:** `LOW` (cyan), `CAUTION` (amber), `HIGH` (red). Motion toward you counts most: something
  standing still nearby is at most CAUTION, and something closing fast is HIGH.
- **Telemetry:** clock, model and GPU, frame rate and detection time, ranging mode, phone link status,
  and training-frame count while collecting.

## How accuracy is achieved
1. **The right model for the hardware:** YOLO26-L at 960 px on a GPU, YOLO26-S at 640 px on a CPU.
   960 px tested better than 1280 px, which lowered confidence on large, close objects.
2. **Full camera resolution:** the webcam is opened at its best resolution (for example 1280×720)
   instead of the 640×480 default.
3. **Track confirmation:** an object is shown only after several frames at a solid average confidence,
   so single-frame phantoms never appear.
4. **Label voting:** each track's label is a confidence-weighted vote over its history, so one bad frame
   can't rename it. The confidence shown is the confidence in *that* label.
5. **One object, one label:** overlapping detections of the same region under different labels (for
   example the top of a head seen as both "person" and "cat") are reduced to the better-supported one.
6. **Tuned tracker** (`hud_tracker.yaml`): strict about starting tracks, forgiving about keeping them,
   with camera-motion compensation for head movement.
7. **Smoothing:** adaptive box smoothing (steady when still, responsive when moving), range smoothing,
   and a noise deadband on closing speed.
8. **Training on your own footage:** see [Training on your own data](#training-on-your-own-data).

## Ranging and its limits
Without `--depth`, range comes from the apparent size of objects of known size; a person is about
1.70 m tall. Edges cut off by the frame are handled: the other dimension is used, and if every side is
cut off, the value is shown as an upper bound (`< 0.6 m`). Size-based ranging can't know when only part
of a body is visible (a hand or a head close to the lens), and it doesn't apply to objects without a
typical size; those show `—`. `--depth` measures depth directly for every object, at a frame-rate cost.

The detector knows the 80 COCO classes. Anything outside them (for example a hand on its own) is either
not shown or shown as the closest class it resembles, unless you train new classes (see below).

## Performance
Measured on the development machine (RTX 4050 Laptop, mains power), YOLO26-L at 960×544:

| Stage | Before | After |
|---|---|---|
| Model inference | 26.5 ms (PyTorch) | **5.8 ms** (TensorRT FP16) |
| Detection + tracking | 25.2 ms | **13.6 ms** |
| HUD rendering at 1920×1200 | 28 ms | **14 ms** (preallocated buffers, faster bloom, display thread) |
| Phone camera → HUD, 30 FPS phone with HUD view on | about 10 FPS (first JPEG link) | **30 FPS** (H.264 link + TensorRT) |
| Same, with PyTorch instead of TensorRT | | 21 FPS |
| Collect mode overhead | | none measurable |

Detection accuracy on COCO128, measured with `evaluate.py` at 640 px (mAP50-95, one label per box):
YOLO26-S **0.564**, YOLO26-L **0.626**.

## Training on your own data
The detector was trained on COCO, a general photo collection. It has never seen *your* camera, rooms,
streets and objects, which is where most wrong labels come from. Fine-tuning it on a few hundred of
your own frames, especially the ones it gets wrong, is the most effective way to improve accuracy.
Everything runs on the laptop; no other app or online service is needed.

**1. Collect** while you use the HUD normally:
```bash
python hud.py --source phone --collect
```
It saves raw camera frames (with no HUD drawn on them) into `data/collect/`, choosing the ones the AI
finds hard:
- a label that flips
- the detector disagreeing with a confirmed object
- two labels on one object
- an object seen many times but never confident
- a low-confidence detection
- plus a routine frame every 10 s

Blurred frames, repeats of the same scene, and tracker mix-ups right after a scene cut or a fast head
turn are skipped. The HUD frame rate is unaffected.

**When the HUD shows something wrong, press `C`** (or **MARK** on the phone). That frame is saved and
reviewed first. The HUD shows `COLLECT · n FRAMES` at the top right.

Aim for 500–1,500 frames from different places, times of day and distances. You can add your own
photos or videos too: `python dataset.py import D:/my_photos`.

**2. Pre-label** with a stronger "teacher" AI:
```bash
python dataset.py prelabel
```
The teacher is YOLO26-X, which downloads on first use. It looks at each image at its own resolution
and at 1.25×, each also mirrored, and fuses the results. It processes about 1 phone frame per second,
so roughly 15 minutes per 1,000 frames. Against COCO's official labels, its boxes needed 12% fewer
corrections than the live model's, with 38% fewer false boxes.

**3. Review.** This is the only manual step:
```bash
python review.py
```
Frames open hardest-first with the AI's boxes drawn, and uncertain boxes are marked `CHECK`. Fix what is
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

**4. Build the dataset** from reviewed frames only. Frames are split by whole scenes, so near-identical
neighbouring frames never end up on both sides of the train/test line:
```bash
python dataset.py build                                   # 70 / 15 / 15 % of scenes
python dataset.py build --test-sessions session_20261230_101500   # best: a day or place kept for testing
```

**5. Train.** This fine-tunes the current model with settings chosen for a 6 GB GPU; keep the laptop
plugged in:
```bash
python train.py
```
Afterwards, it saves the best epoch as `models/hud-<date>-<time>.pt`, compares it with the current
model on the held-out test frames, and prints a verdict and the command that puts it into the HUD:
```bash
python hud.py --source phone --model models/hud-20261224-0130.pt --engine build
```
`--engine build` makes the new model's TensorRT engine once (about 10 minutes). Each engine records the
weights it was built from. After a retrain under the same file name, the HUD never uses the old engine:
it says so, runs PyTorch, and `--engine build` makes the new one.

**Comparing models** at any time: `python evaluate.py --models yolo26l.pt models/hud-....pt`. Besides
mAP, it reports what you would see in the HUD:
- wrong labels, false alarms and missed objects per 100 frames
- the most common confusions ("chair → couch")
- the best `--conf` for each model
- a 95% confidence interval for the difference

It only says "switch" when the improvement is larger than luck on your test set.

Notes:
- **New object types** (for example "door" or "stairs") can be created in the review tool. Give each
  at least 100 boxes. Adding a class retrains the model's class layer, so mix in COCO images to keep the
  old classes: `python dataset.py build --replay D:/coco/coco.yaml`. Add the new class's typical size to
  `REAL_SIZE_M` in `vision.py` for ranging.
- `data/` and `runs/` stay on the laptop; git ignores them.

## Development history
HUD Vision was built in five steps. Each step started from a concrete problem found while using it.

**1. Starter overlay** (`a2182e1`). A single-file webcam overlay: YOLO26-N at 640 px, the label from each
single frame drawn with OpenCV's built-in fonts, and distance from a fixed focal length. It worked, but
labels flickered and were often wrong, small or distant objects were missed, and it looked dated.

**2. Perception layer and Full-HD HUD** (`244c1c6`). Accuracy and presentation were rebuilt.
- `vision.py` added track confirmation, label voting, cross-label de-duplication, ranging that handles
  cut-off edges, closing speed, time to contact, and threat scoring with a primary-target lock.
- The model moved to YOLO26-L at 960 px on the GPU (960 px tested better than 1280 px), with a tuned
  BoT-SORT tracker.
- `render.py` replaced the overlay with a layered Full-HD renderer: visor tint, glass panels, bloom,
  TrueType text rasterised once and cached, and a layout engine that keeps cards from covering each
  other.
- 21 behaviour tests pin down the perception rules.

**3. Phone as the camera** (`8136619`). The first approach, DroidCam, proved fragile: USB debugging
authorisation failed, and the driver silently delivered black "no phone" placeholder frames. That led to
black-frame detection and the `LIVE` / `NO PICTURE` camera list. DroidCam was then replaced by a
browser-only link:
- the laptop serves a page over HTTPS (browsers only allow camera access on secure pages) with a
  self-signed certificate and a random per-run key
- a QR-code pairing screen shows in the HUD window while the model loads
- nothing is installed on the phone

**4. Real-time performance** (`e4f07ee`). On a real phone the first link reached only about 10 FPS. The
fixes:
- The phone now sends hardware-encoded H.264 through WebCodecs over one WebSocket, instead of separate
  JPEG pictures.
- The laptop decodes it with PyAV and sends the HUD view back as NVENC H.264.
- Both sides skip frames before encoding when the network falls behind.
- The model was compiled to a TensorRT FP16 engine.
- The window display moved to its own thread, and rendering was optimised.

Result: a steady 30 FPS.

**5. Training toolkit** (`466bac4`). Better runtime filtering can't fix a model that has never seen the
user's surroundings. The HUD gained collect mode (active learning with a MARK button on the phone), a
teacher model for pre-labels, a built-in labelling tool, a scene-aware dataset builder, a fine-tuning
script, and an evaluation that measures HUD-level mistakes with confidence intervals. 25 more tests
cover it.

## Key design decisions
Each of these was measured before it was adopted:

| Decision | Evidence |
|---|---|
| YOLO26-L at 960 px rather than 1280 px | 1280 px lowered confidence on large, close objects |
| TensorRT engine keeps the one-to-many head + NMS, not YOLO26's NMS-free head | COCO128 mAP50-95 0.6146 vs 0.6071; confidences match PyTorch within 0.01 |
| H.264 over a WebSocket instead of JPEG pictures | about a tenth of the data; together with TensorRT, 10 → 30 FPS end to end |
| Teacher at the image's own resolution and 1.25×, not at a fixed 1280 px | at 2× upscale the teacher was *worse* than the live model; at native + 1.25× it needed 12% fewer corrections |
| Evaluation counts one label per box | that is what the HUD shows; Ultralytics' `val` lets a box count under several labels and scores 0.005–0.02 higher |
| Dataset split by whole scenes | neighbouring frames are near-identical; splitting them would make test scores measure memory |
| Collect mode ignores label changes right after a scene cut | the tracker can reuse an id for a different object there; tested on real cuts |
| Verdict needs a 95% bootstrap interval above zero | on small test sets, small mAP differences are often luck |

## Project structure
```
hud.py              entry point: capture, detection worker, main loop, keys, recording, TensorRT build
vision.py           perception: confirmation, label voting, de-duplication, ranging, threat, alerts
render.py           Full-HD HUD renderer and the phone pairing screen
hud_tracker.yaml    BoT-SORT tracker settings
phonecam.py         phone link: HTTPS + WebSocket server, H.264 decode, NVENC HUD view
phone.html          the page the phone opens (camera, encoder, HUD view, MARK button)
collect.py          collect mode: chooses and saves the frames worth training on, with pre-labels
dataset.py          training data: stats, import, prelabel (teacher), build (train/val/test split)
review.py           built-in labelling tool
train.py            fine-tuning, then the automatic comparison with the current model
evaluate.py         model comparison: mAP, HUD mistakes, confusions, best --conf, confidence interval
tests/              behaviour tests for perception and the training tools
data/  runs/  models/   created by the training tools (data/ and runs/ are git-ignored)
```

## Testing
```bash
python tests/test_vision.py
python tests/test_training.py
# or, with pytest installed (pip install pytest):  python -m pytest tests
```
The 46 tests need no camera, GPU or model download:
- `tests/test_vision.py` (21 tests): track confirmation, label voting, de-duplication, ranging, threat
  and alerts.
- `tests/test_training.py` (25 tests):
  - the collect-mode triggers and filters
  - label files and the dataset split
  - the labelling tool's editing logic
  - stale TensorRT engine detection
  - the evaluation metrics, whose AP matches Ultralytics' own `ap_per_class` to 1e-9

Beyond the unit tests, the system was checked end to end:
- a simulated 30 FPS phone streaming H.264
- real headless Chrome using a fake camera, including clicking MARK
- the labelling tool driven by real keystrokes
- a full collect → pre-label → build → train → evaluate run on COCO128

## Limitations
- **Ranging is an estimate.** Size-based ranging assumes typical sizes and needs calibration per camera
  (`--calibrate`). It can't range partly visible bodies or objects without a typical size.
- **80 COCO classes** unless you train new ones. Hands, doors, stairs and similar are not detected by
  default.
- **TensorRT engines are tied to one GPU, one camera shape and one set of weights.** Build a new one
  after changing any of them.
- **The phone link needs a network where devices can reach each other.** Some public or campus Wi-Fi
  networks block this; the phone hotspot works.
- **The browser shows a certificate warning** the first time, because the laptop's certificate is
  self-signed.
- **Training needs your effort:** a few hundred reviewed frames before fine-tuning pays off.

## Possible next steps
- Fine-tune on real collected footage, then set `--conf` from `evaluate.py`'s recommendation.
- Train classes that matter on foot or on a bike (stairs, doors, curbs, poles), with their real sizes
  for ranging.
- Use a depth model faster than Depth Anything V2 Small so metric depth can run on every frame.
- Add audio or haptic alerts on the phone for `COLLISION RISK`.

## Credits and licences
- [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) for detection, tracking (BoT-SORT),
  training and TensorRT export. Ultralytics is licensed under AGPL-3.0, which affects how software
  built on it may be distributed.
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (metric, indoor, small) through
  Hugging Face Transformers, for `--depth`.
- [COCO](https://cocodataset.org) for the classes the base models know; COCO128 for testing the tools.
- NVIDIA TensorRT and NVENC, PyAV (FFmpeg), OpenCV, NumPy and Pillow.
- HUD text uses the Bahnschrift font that ships with Windows.

This project has no licence file yet.
