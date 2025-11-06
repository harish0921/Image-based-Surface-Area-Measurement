from typing import List, Dict, Optional

import numpy as np
import torch
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation


class Segmenter:
    def __init__(self, model_name: str = "nvidia/segformer-b0-finetuned-ade-512-512", device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.processor = SegformerImageProcessor.from_pretrained(model_name)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.id2label: Dict[int, str] = self.model.config.id2label

    @torch.inference_mode()
    def predict(self, image_rgb: np.ndarray) -> np.ndarray:
        inputs = self.processor(images=image_rgb, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        logits = outputs.logits  # (B, num_labels, h/4, w/4)
        upsampled_logits = torch.nn.functional.interpolate(
            logits,
            size=image_rgb.shape[:2],
            mode="bilinear",
            align_corners=False,
        )
        pred = upsampled_logits.argmax(dim=1)[0].cpu().numpy().astype(np.int32)
        return pred

    def get_paintable_mask(self, labels_map: np.ndarray, paintable_labels: Optional[List[str]] = None) -> np.ndarray:
        if paintable_labels is None:
            # Default: consider only walls and ceilings as paintable
            paintable_labels = ["wall", "ceiling"]
        paintable_ids = [k for k, v in self.id2label.items() if v in paintable_labels]
        mask = np.isin(labels_map, np.array(paintable_ids, dtype=np.int32))
        return mask.astype(np.uint8)


