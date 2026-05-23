from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    # Model
    model_name: str = "deeplabv3_resnet50"
    device: str = "cuda"
    person_class_id: int = 15
    confidence_threshold: float = 0.5

    # Instance separation
    min_area: int = 500
    kernel_size: int = 3

    # Tracking
    iou_threshold: float = 0.3
    max_lost_frames: int = 30
    min_hits: int = 3

    # Video
    input_path: str = ""
    output_path: str = "output.mp4"
    frame_skip: int = 0
    target_size: tuple = (640, 480)

    # Visualization
    show_mask: bool = True
    show_box: bool = True
    show_id: bool = True
    show_fps: bool = True
    mask_alpha: float = 0.4
