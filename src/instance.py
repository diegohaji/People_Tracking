import cv2
import numpy as np


def extract_instances(mask: np.ndarray, min_area: int = 500,
                      kernel_size: int = 3) -> list:
    mask = (mask > 0).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    instances = []
    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]
        if area < min_area:
            continue

        instance_mask = (labels == label_id).astype(np.uint8) * 255
        x, y, bw, bh = (stats[label_id, cv2.CC_STAT_LEFT],
                         stats[label_id, cv2.CC_STAT_TOP],
                         stats[label_id, cv2.CC_STAT_WIDTH],
                         stats[label_id, cv2.CC_STAT_HEIGHT])

        instances.append({
            "mask": instance_mask,
            "bbox": [x, y, x + bw, y + bh],
            "bbox_xywh": [x, y, bw, bh],
            "area": area,
            "centroid": (x + bw // 2, y + bh // 2),
        })

    instances.sort(key=lambda d: d["area"], reverse=True)
    return instances


def masks_to_rle(mask: np.ndarray) -> dict:
    mask_flat = mask.ravel(order="F")
    diff = np.diff(np.concatenate(([0], mask_flat, [0])))
    starts = np.where(diff == 1)[0]
    lengths = np.where(diff == -1)[0] - starts
    return {"size": mask.shape, "counts": list(zip(starts.tolist(), lengths.tolist()))}
