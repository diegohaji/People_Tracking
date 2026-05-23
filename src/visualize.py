import cv2
import numpy as np


_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
    (128, 0, 255), (255, 0, 128), (0, 128, 255), (0, 255, 128),
    (128, 128, 255), (128, 255, 128), (255, 128, 128),
    (64, 255, 0), (255, 64, 0), (0, 64, 255), (0, 255, 64), (64, 0, 255),
]


def _get_color(idx: int) -> tuple:
    return _COLORS[idx % len(_COLORS)]


def draw_overlay(frame: np.ndarray, tracked_instances: list,
                 show_mask: bool = True, show_box: bool = True,
                 show_id: bool = True, mask_alpha: float = 0.4) -> np.ndarray:
    overlay = frame.copy()
    output = frame.copy()

    for inst in tracked_instances:
        tid = inst["id"]
        color = _get_color(tid)

        if show_mask and inst.get("mask") is not None and inst["mask"].sum() > 0:
            colored_mask = np.zeros_like(frame, dtype=np.uint8)
            colored_mask[inst["mask"] > 0] = color
            overlay = cv2.addWeighted(overlay, 1.0, colored_mask, mask_alpha, 0)

        bbox = inst.get("bbox")
        if show_box and bbox is not None:
            x1, y1, x2, y2 = map(int, bbox)
            thickness = 2 if not inst.get("lost", False) else 1
            cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)

        if show_id and bbox is not None:
            x1, y1 = int(bbox[0]), int(bbox[1])
            label = f"ID:{tid}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(output, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(output, label, (x1 + 2, y1 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if show_mask:
        output = cv2.addWeighted(overlay, 1.0, output, 1.0, 0)

    return output


def draw_fps(frame: np.ndarray, fps: float) -> np.ndarray:
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame


def draw_counts(frame: np.ndarray, count: int) -> np.ndarray:
    cv2.putText(frame, f"People: {count}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame
