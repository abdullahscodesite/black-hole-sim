# Black hole simulator

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white) ![pygame](https://img.shields.io/badge/pygame--ce-green)

![Black hole render](docs/screenshot.png)

A real-time black hole in Python. Light paths are ray traced through Schwarzschild geometry, so the picture behaves like the real thing rather than a drawing of it:

- the far side of the accretion disk is bent up over the top of the shadow and under the bottom
- the side of the disk spinning towards you is brighter and bluer (Doppler beaming)
- the starfield behind the hole is warped around it

## Why it's fast

Tracing light through curved space-time is slow, so it is done once at startup. The result is a lookup table that maps each pixel to where its light came from. Every frame after that only spins the disk texture through that map with NumPy, which is how it reaches around 200 fps in plain Python.

## Run it

```
python -m venv .venv
.venv\Scripts\pip install pygame-ce numpy      # Windows
python black_hole.py
```

On Windows you can also double-click `run_black_hole.bat` once the `.venv` is set up.

## Controls

| Key | Action |
|---|---|
| Up / Down | Tilt the camera (re-traces when you let go) |
| Mouse wheel | Zoom |
| H | Toggle the FPS overlay |
| F | Toggle fullscreen |
| Esc | Quit |

## How it works

| Part | What it does |
|---|---|
| `trace_geodesics` | Integrates photon paths around a mass `M = 0.5` (event horizon at r = 1) and stores the bend for each impact parameter |
| `make_disk_texture` | Builds the accretion disk from layered FFT noise |
| `make_galaxy_band`, `stars_at` | Generates the background sky |
| `build` / `_render_disk` | Combines the lookup table with the spinning disk, beaming and bloom each frame |

Built with Python, NumPy and pygame-ce.
