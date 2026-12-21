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

**Laptops: run on mains power.** On battery, Windows and the GPU driver throttle heavily, and the
frame rate can drop by half or more.

## Run
```bash
python hud.py                      # webcam, fullscreen, best model for your hardware
python hud.py --windowed           # in a window
python hud.py --depth              # add Depth Anything V2 metric depth (better ranging, slower)
python hud.py --source clip.mp4    # a video file (or an image) instead of the webcam
python hud.py --save demo.mp4      # record the HUD (real-time speed, encoded in the background)
python hud.py --display 1920x1080  # force a render resolution (default: native screen resolution)
python hud.py --calibrate          # stand exactly 2 m away; pass the printed number as --focal
```

| Key | Action |
|---|---|
| `Q` / `Esc` | quit |
| `F` | fullscreen on/off |
| `O` | filter: all objects / priority only (people, vehicles, animals) |
| `S` | save a snapshot (PNG) |
| `D` | depth view on/off (with `--depth`) |
| `H` | show the key help again |

Useful options: `--conf 0.45` (confidence a track needs before it is shown), `--proximity 1.0`
(proximity-warning distance in metres), `--hfov 70` (camera field of view, used for ranging),
`--model yolo26x.pt` (largest model: most accurate, slowest).

## Using a phone as the camera
The laptop GPU does the detection (large, accurate model); the phone only supplies the video.
1. Connect the phone as a webcam: a USB webcam app such as DroidCam (lowest latency), or Windows 11
   Phone Link → *Use as a connected camera* (wireless, Android 10+).
2. Find its camera number: `python hud.py --list-cameras`
3. Run with it: `python hud.py --source 1` (use the number from step 2)
4. Calibrate ranging for the phone lens once: `python hud.py --source 1 --calibrate`, stand 2 m away,
   then always pass the printed value: `--focal <number>`.

Wi-Fi IP-camera apps also work with their stream URL: `python hud.py --source http://<phone-ip>:<port>/video`
(the HUD always takes the newest frame, so delay never builds up).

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

## Files
- `hud.py`: entry point: camera capture, detection worker thread, main loop, controls, recording
- `vision.py`: perception: track confirmation, label voting, de-duplication, ranging, threat, alerts
- `render.py`: the Full-HD HUD renderer
- `hud_tracker.yaml`: tracker settings
- `tests/test_vision.py`: behaviour tests (`python -m pytest tests` or `python tests/test_vision.py`)
