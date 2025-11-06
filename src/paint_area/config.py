from dataclasses import dataclass, field
from typing import Optional, Tuple, List


@dataclass
class SegmentationConfig:
    model_name: str = "nvidia/segformer-b0-finetuned-ade-512-512"
    device: str = "cuda"
    paintable_labels: Optional[List[str]] = None


@dataclass
class DepthConfig:
    model_name: str = "Intel/dpt-large"
    device: str = "cuda"


@dataclass
class CalibrationConfig:
    mode: str = "aruco"
    aruco_dict: int = 0
    aruco_marker_size_m: Optional[float] = None
    ref_rect_xywh: Optional[Tuple[int, int, int, int]] = None
    ref_rect_width_m: Optional[float] = None


@dataclass
class PipelineConfig:
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    input_max_size: int = 1280
    use_depth_correction: bool = False
