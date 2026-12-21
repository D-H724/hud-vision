# HUD Vision Overlay (starter)

Iron Man-style heads-up display on your webcam: YOLO26 detection + tracking, distance to each target,
closing speed, a threat score with colours, a lock-on reticle on the top target and a proximity warning.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
On a laptop with an NVIDIA GPU, install the CUDA build of torch first (see pytorch.org) for 30+ FPS.

## Run
```bash
python hud.py                    # webcam, distance from box size (pinhole)
python hud.py --calibrate        # stand exactly 2 m away; use the printed number as --focal
python hud.py --focal 920        # with your calibrated focal length
python hud.py --depth            # add Depth Anything V2 metric depth for every object
python hud.py --source clip.mp4 --save demo.mp4   # record a demo video
```
Keys: `q` quit, `d` toggle depth thumbnail, `s` save screenshot.

The first run downloads `yolo26n.pt` (a few MB). `--depth` downloads the Depth Anything model from Hugging Face.

## How it works
webcam frame -> YOLO26 track (boxes + IDs) -> distance (depth model or pinhole) -> closing speed per ID ->
threat score -> HUD layers (brackets, labels, trails, reticle, target list, status).

Threat score = 50 x class weight + 30 x proximity + 20 x closing speed (0-100). Green < 35, amber 35-65, red > 65.

## Next steps
See the project guide for the 2-week plan: pose overlay, voice callouts, open-vocabulary "find" mode.
