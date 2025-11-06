from typing import Optional, Tuple

import cv2
import numpy as np


def detect_aruco_side_pixels(image_bgr: np.ndarray, aruco_dict_id: int = 0) -> Optional[float]:
    # aruco_dict_id: 0 implies DICT_4X4_50 as a sensible default
    try:
        aruco = cv2.aruco  # type: ignore[attr-defined]
    except AttributeError:
        return None

    dict_map = {
        0: aruco.DICT_4X4_50,
        1: aruco.DICT_5X5_100,
        2: aruco.DICT_6X6_100,
        3: aruco.DICT_APRILTAG_36h11,
    }
    dictionary = aruco.getPredefinedDictionary(dict_map.get(aruco_dict_id, aruco.DICT_4X4_50))
    parameters = aruco.DetectorParameters()
    detector = aruco.ArucoDetector(dictionary, parameters)
    corners, ids, _ = detector.detectMarkers(image_bgr)
    if ids is None or len(corners) == 0:
        return None
    # Use the largest detected marker by area
    max_side = None
    for c in corners:
        pts = c.reshape(-1, 2)
        # side lengths in pixels (assume quadrilateral in order)
        side_lengths = [
            np.linalg.norm(pts[1] - pts[0]),
            np.linalg.norm(pts[2] - pts[1]),
            np.linalg.norm(pts[3] - pts[2]),
            np.linalg.norm(pts[0] - pts[3]),
        ]
        side = float(np.mean(side_lengths))
        if max_side is None or side > max_side:
            max_side = side
    return max_side


def calibrate_mpp_with_aruco(image_bgr: np.ndarray, marker_size_m: float, aruco_dict_id: int = 0) -> Optional[float]:
    side_px = detect_aruco_side_pixels(image_bgr, aruco_dict_id)
    if side_px is None or side_px <= 0:
        return None
    meters_per_pixel = marker_size_m / float(side_px)
    return meters_per_pixel


def calibrate_mpp_with_rect(ref_rect_xywh: Tuple[int, int, int, int], ref_rect_width_m: float) -> Optional[float]:
    x, y, w, _ = ref_rect_xywh
    if w <= 0:
        return None
    return ref_rect_width_m / float(w)


