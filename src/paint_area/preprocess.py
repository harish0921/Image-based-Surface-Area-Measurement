import cv2
import numpy as np


def load_image_bgr(path: str) -> np.ndarray:
    """
    Loads an image from the given path in BGR color format.
    Raises an error if the image cannot be read.
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def resize_max_dim(image: np.ndarray, max_dim: int = 1280) -> np.ndarray:
    """
    Resizes the image so that its largest dimension does not exceed `max_dim`,
    maintaining aspect ratio.
    """
    h, w = image.shape[:2]
    scale = float(max_dim) / float(max(h, w))
    if scale >= 1.0:
        return image  # No resize needed
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def denoise(image: np.ndarray) -> np.ndarray:
    """
    Applies gentle denoising to reduce sensor noise
    without losing too much detail or edges.
    """
    return cv2.fastNlMeansDenoisingColored(image, None, 3, 3, 7, 21)


def preprocess_for_models(image_bgr: np.ndarray, max_dim: int) -> np.ndarray:
    """
    Full preprocessing pipeline:
    1. Resize image to limit max dimension
    2. Apply denoising
    Returns the processed image ready for model inference.
    """
    resized = resize_max_dim(image_bgr, max_dim)
    return denoise(resized)
