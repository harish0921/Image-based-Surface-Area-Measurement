from typing import Tuple

import numpy as np
import torch
from transformers import DPTImageProcessor, DPTForDepthEstimation


class DepthEstimator:
    def __init__(self, model_name: str = "Intel/dpt-large", device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.processor = DPTImageProcessor.from_pretrained(model_name)
        self.model = DPTForDepthEstimation.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, image_rgb: np.ndarray) -> np.ndarray:
        # image_rgb: HxWx3 in RGB
        inputs = self.processor(images=image_rgb, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        predicted_depth = outputs.predicted_depth
        depth = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=image_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        )
        depth = depth.squeeze().cpu().numpy()
        # Normalize to [0,1] for stability; relative scale only
        depth_min, depth_max = float(np.min(depth)), float(np.max(depth))
        if depth_max - depth_min > 1e-6:
            depth = (depth - depth_min) / (depth_max - depth_min)
        return depth

    @staticmethod
    def to_rgb(bgr: np.ndarray) -> np.ndarray:
        return bgr[..., ::-1]


