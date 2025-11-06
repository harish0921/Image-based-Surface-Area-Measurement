import argparse
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import PipelineConfig, SegmentationConfig, DepthConfig, CalibrationConfig
from .preprocess import load_image_bgr, preprocess_for_models
from .depth import DepthEstimator
from .segment import Segmenter
from .calibrate import calibrate_mpp_with_aruco, calibrate_mpp_with_rect
from .area import compute_area_planar, compute_area_with_depth
from .visualize import overlay_mask, render_legend_panel, annotate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute paintable area from a room/wall image.")
    p.add_argument("image", type=str, help="Path to input image")
    p.add_argument("--out-dir", type=str, default="outputs", help="Directory to store outputs")
    p.add_argument("--unit", type=str, choices=["sqft", "sqm"], default="sqft", help="Output unit")
    p.add_argument("--max-dim", type=int, default=1280, help="Max image dimension for processing")

    # Segmentation
    p.add_argument("--seg-model", type=str, default="nvidia/segformer-b0-finetuned-ade-512-512")
    p.add_argument("--seg-device", type=str, default="cuda")
    p.add_argument("--paintable-labels", type=str, nargs="*", default=None, help="Override list, e.g., wall ceiling")

    # Depth
    p.add_argument("--depth-model", type=str, default="Intel/dpt-large")
    p.add_argument("--depth-device", type=str, default="cuda")
    p.add_argument("--use-depth-correction", action="store_true")

    # Calibration
    p.add_argument("--calib-mode", type=str, choices=["aruco", "rectangle"], default="aruco")
    p.add_argument("--aruco-size-m", type=float, default=None, help="Physical side length of the ArUco marker in meters")
    p.add_argument("--aruco-dict-id", type=int, default=0, help="ArUco dictionary selector")
    p.add_argument("--ref-rect", type=int, nargs=4, default=None, help="x y w h of a reference rectangle in pixels")
    p.add_argument("--ref-rect-width-m", type=float, default=None, help="Real-world width of the reference rectangle in meters")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build config
    seg_cfg = SegmentationConfig(model_name=args.seg_model, device=args.seg_device, paintable_labels=args.paintable_labels)
    depth_cfg = DepthConfig(model_name=args.depth_model, device=args.depth_device)
    calib_cfg = CalibrationConfig(
        mode=args.calib_mode,
        aruco_dict=args.aruco_dict_id,
        aruco_marker_size_m=args.aruco_size_m,
        ref_rect_xywh=tuple(args.ref_rect) if args.ref_rect is not None else None,
        ref_rect_width_m=args.ref_rect_width_m,
    )
    cfg = PipelineConfig(
        segmentation=seg_cfg,
        depth=depth_cfg,
        calibration=calib_cfg,
        input_max_size=args.max_dim,
        use_depth_correction=bool(args.use_depth_correction),
    )

    # Load and preprocess
    image_bgr = load_image_bgr(args.image)
    image_bgr = preprocess_for_models(image_bgr, cfg.input_max_size)
    image_rgb = image_bgr[..., ::-1]

    # Models
    segmenter = Segmenter(cfg.segmentation.model_name, cfg.segmentation.device)
    labels_map = segmenter.predict(image_rgb)
    mask = segmenter.get_paintable_mask(labels_map, cfg.segmentation.paintable_labels)

    depth_map = None
    if cfg.use_depth_correction:
        depth_est = DepthEstimator(cfg.depth.model_name, cfg.depth.device)
        depth_map = depth_est.predict(image_rgb)

    # Calibration to get meters-per-pixel at reference
    meters_per_pixel: Optional[float] = None
    if cfg.calibration.mode == "aruco" and cfg.calibration.aruco_marker_size_m is not None:
        meters_per_pixel = calibrate_mpp_with_aruco(image_bgr, cfg.calibration.aruco_marker_size_m, cfg.calibration.aruco_dict)
    elif cfg.calibration.mode == "rectangle" and cfg.calibration.ref_rect_xywh is not None and cfg.calibration.ref_rect_width_m is not None:
        meters_per_pixel = calibrate_mpp_with_rect(cfg.calibration.ref_rect_xywh, cfg.calibration.ref_rect_width_m)

    if meters_per_pixel is None:
        raise RuntimeError("Calibration failed. Provide a valid ArUco marker size or reference rectangle and size.")

    # Area computation
    if cfg.use_depth_correction and depth_map is not None:
        area_info = compute_area_with_depth(mask, depth_map, meters_per_pixel, depth_ref=None)
    else:
        area_info = compute_area_planar(mask, meters_per_pixel)

    area_m2 = float(area_info["area_m2"])
    # Visualization
    vis = overlay_mask(image_bgr, mask, color=(0, 180, 0), alpha=0.45)
    legend = render_legend_panel(area_m2, 0.0, to_unit="sqft" if args.unit == "sqft" else "sqm")
    vis = annotate(vis, legend)

    # Save
    stem = Path(args.image).stem
    out_image_path = out_dir / f"{stem}_paintable_overlay.jpg"
    out_json_path = out_dir / f"{stem}_report.json"

    cv2.imwrite(str(out_image_path), vis)
    report = {
        "image": str(args.image),
        "unit": args.unit,
        "meters_per_pixel": meters_per_pixel,
        "paintable_pixels": area_info["num_pixels"],
        "paintable_area_m2": area_m2,
        "paintable_area_sqft": area_m2 * 10.7639,
        "config": {
            "seg_model": cfg.segmentation.model_name,
            "depth_model": cfg.depth.model_name,
            "calibration_mode": cfg.calibration.mode,
            "use_depth_correction": cfg.use_depth_correction,
        },
    }
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(legend)
    print(f"Saved overlay: {out_image_path}")
    print(f"Saved report: {out_json_path}")


if __name__ == "__main__":
    main()


