from typing import Dict, Tuple

import cv2
import numpy as np


def overlay_mask(image_bgr: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int] = (0, 200, 0), alpha: float = 0.5) -> np.ndarray:
    overlay = image_bgr.copy()
    color_map = np.zeros_like(image_bgr)
    color_map[mask.astype(bool)] = color
    blended = cv2.addWeighted(overlay, 1.0, color_map, alpha, 0)
    return blended


def render_legend_panel(area_m2: float, non_paintable_area_m2: float = 0.0, to_unit: str = "sqft") -> str:
    if to_unit == "sqft":
        factor = 10.7639
        unit = "sq ft"
    else:
        factor = 1.0
        unit = "sq m"
    paintable_val = area_m2 * factor
    non_paintable_val = non_paintable_area_m2 * factor
    return f"Total Paintable Area: {paintable_val:.2f} {unit}  |  Non-paintable: {non_paintable_val:.2f} {unit}"


def annotate(image_bgr: np.ndarray, text: str) -> np.ndarray:
    out = image_bgr.copy()
    cv2.rectangle(out, (10, 10), (10 + 660, 50), (0, 0, 0), thickness=-1)
    cv2.putText(out, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


