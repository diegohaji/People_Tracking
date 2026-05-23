import numpy as np
from scipy.optimize import linear_sum_assignment
from collections import deque
from dataclasses import dataclass, field


@dataclass
class TrackState:
    bbox: np.ndarray
    age: int = 0
    hit_count: int = 0
    lost_count: int = 0
    centroid_history: deque = field(default_factory=lambda: deque(maxlen=30))


class KalmanBoxTracker:
    def __init__(self, bbox: np.ndarray, track_id: int):
        self.id = track_id
        self.history = deque(maxlen=30)
        self.state = TrackState(bbox=np.array(bbox, dtype=np.float64))
        self._init_kalman(bbox)

    def _init_kalman(self, bbox: np.ndarray):
        x, y, w, h = bbox
        cx, cy = x + w / 2, y + h / 2
        self.x = np.array([cx, cy, w, h, 0, 0, 0, 0], dtype=np.float64)
        self.P = np.eye(8) * 10
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = 1
        self.H = np.eye(4, 8)
        self.R = np.eye(4) * 10
        self.Q = np.eye(8) * 0.01
        for i in range(4):
            self.Q[i, i] = 0.1

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, bbox: np.ndarray):
        z = np.array([bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2, bbox[2], bbox[3]], dtype=np.float64)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P

        self.state.bbox = np.array(bbox, dtype=np.float64)
        self.state.hit_count += 1
        self.state.lost_count = 0
        self.history.append(self.get_state())

    def get_state(self) -> np.ndarray:
        cx, cy, w, h = self.x[0], self.x[1], self.x[2], self.x[3]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float64)


class Tracker:
    def __init__(self, iou_threshold: float = 0.3,
                 max_lost_frames: int = 30, min_hits: int = 3):
        self.tracks = []
        self.next_id = 0
        self.iou_threshold = iou_threshold
        self.max_lost_frames = max_lost_frames
        self.min_hits = min_hits

    def update(self, detections: list) -> list:
        for trk in self.tracks:
            trk.predict()

        det_boxes = np.array([d["bbox_xywh"] for d in detections])
        det_confs = np.array([d.get("confidence", 1.0) for d in detections])

        if len(self.tracks) > 0 and len(detections) > 0:
            trk_boxes = np.array([t.get_state() for t in self.tracks])
            det_boxes_xyxy = np.array([d["bbox"] for d in detections])
            iou_matrix = self._compute_iou_matrix(trk_boxes, det_boxes_xyxy)
            trk_indices, det_indices = linear_sum_assignment(-iou_matrix)

            matched_dets = set()
            for ti, di in zip(trk_indices, det_indices):
                if iou_matrix[ti, di] >= self.iou_threshold:
                    self.tracks[ti].update(det_boxes[di])
                    matched_dets.add(di)

            unmatched_dets = [i for i in range(len(detections)) if i not in matched_dets]
        elif len(detections) > 0:
            unmatched_dets = list(range(len(detections)))
        else:
            unmatched_dets = []

        for di in unmatched_dets:
            self._create_track(det_boxes[di])

        active = []
        for trk in self.tracks:
            if trk.get_state() is not None:
                trk.state.lost_count += 1
                if trk.state.lost_count > self.max_lost_frames:
                    continue
                if trk.state.hit_count < self.min_hits:
                    continue
                bbox = trk.get_state()
                active.append({
                    "id": trk.id,
                    "bbox": bbox,
                    "mask": None,
                    "lost": trk.state.lost_count > 0,
                })

        self.tracks = [t for t in self.tracks if t.state.lost_count <= self.max_lost_frames]
        return active

    def _create_track(self, bbox: np.ndarray):
        trk = KalmanBoxTracker(bbox, self.next_id)
        self.tracks.append(trk)
        self.next_id += 1

    @staticmethod
    def _compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
        x1_a, y1_a = boxes_a[:, 0], boxes_a[:, 1]
        x2_a, y2_a = boxes_a[:, 2], boxes_a[:, 3]
        x1_b, y1_b = boxes_b[:, 0], boxes_b[:, 1]
        x2_b, y2_b = boxes_b[:, 2], boxes_b[:, 3]

        inter_x1 = np.maximum(x1_a[:, None], x1_b[None, :])
        inter_y1 = np.maximum(y1_a[:, None], y1_b[None, :])
        inter_x2 = np.minimum(x2_a[:, None], x2_b[None, :])
        inter_y2 = np.minimum(y2_a[:, None], y2_b[None, :])

        inter = np.maximum(0, inter_x2 - inter_x1) * np.maximum(0, inter_y2 - inter_y1)
        area_a = (x2_a - x1_a) * (y2_a - y1_a)
        area_b = (x2_b - x1_b) * (y2_b - y1_b)
        union = area_a[:, None] + area_b[None, :] - inter
        return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
