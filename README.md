# Paintable Area Estimator

A Python CLI that estimates total paintable surface area from a single image using OpenCV, Transformers (SegFormer + DPT), and PyTorch.

## Features
- Segmentation (ADE20K) to identify paintable vs non-paintable regions (defaults: wall, ceiling)
- Depth estimation (DPT) for optional depth-aware scaling
- Calibration via ArUco marker or a user-provided reference rectangle
- Planar wall assumption by default; optional per-pixel depth correction
- Visual overlay + JSON report outputs

## Installation
```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage
- ArUco calibration (recommended):
```bash
python -m src.paint_area.cli path/to/image.jpg --calib-mode aruco --aruco-size-m 0.20 --unit sqft
```
- Reference rectangle calibration:
```bash
python -m src.paint_area.cli path/to/image.jpg --calib-mode rectangle --ref-rect 200 300 400 100 --ref-rect-width-m 0.9 --unit sqm
```
- With depth correction:
```bash
python -m src.paint_area.cli path/to/image.jpg --calib-mode aruco --aruco-size-m 0.20 --use-depth-correction
```

Outputs are saved under `outputs/` by default: an overlay image and a JSON report.

## Notes and Assumptions
- For accurate scaling, place an ArUco marker of known side length on the wall. Use OpenCV contrib build for `cv2.aruco`.
- Without an ArUco marker, you can supply a pixel rectangle (`--ref-rect x y w h`) with known real-world width (`--ref-rect-width-m`). Keep the rectangle on the same plane as the wall.
- Depth values from DPT are relative; we use the reference to anchor scale. For predominantly flat walls, planar assumption is typically sufficient.
- Default paintable classes: `wall`, `ceiling`. You can override via `--paintable-labels` (e.g., `wall`).

## Recommended Marker
- `aruco.DICT_4X4_50` (default). Print a 4x4 marker with a measured side length (e.g., 0.20 m).

## License
MIT


