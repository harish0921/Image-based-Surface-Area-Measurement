from typing import Optional, Dict

import numpy as np


def compute_area_planar(mask: np.ndarray, meters_per_pixel: float) -> Dict[str, float]:
    # mask: uint8 {0,1}
    num_pixels = int(np.count_nonzero(mask))
    area_m2 = float(num_pixels) * (meters_per_pixel ** 2)
    return {"num_pixels": float(num_pixels), "area_m2": area_m2}


def compute_area_with_depth(
    mask: np.ndarray,
    depth_norm01: np.ndarray,
    meters_per_pixel_at_ref: float,
    depth_ref: Optional[float] = None,
) -> Dict[str, float]:
    # Simple scaling: mpp ~ mpp_ref * (depth / depth_ref)
    # If depth_ref not provided, use masked median
    valid = mask.astype(bool)
    if depth_ref is None:
        if np.count_nonzero(valid) == 0:
            return {"num_pixels": 0.0, "area_m2": 0.0}
        depth_ref = float(np.median(depth_norm01[valid]))
        depth_ref = max(depth_ref, 1e-6)

    depth = depth_norm01.copy()
    depth = np.clip(depth, 1e-6, 1.0)
    scale = depth / depth_ref
    mpp_map = meters_per_pixel_at_ref * scale
    pixel_area_m2 = (mpp_map ** 2)
    total_area_m2 = float(np.sum(pixel_area_m2[valid]))
    return {"num_pixels": float(np.count_nonzero(valid)), "area_m2": total_area_m2}


