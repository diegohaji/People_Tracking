import cv2
import numpy as np
import time

from src.segmentation import SegmentationModel
from src.instance import extract_instances
from src.tracker import Tracker
from src.visualize import draw_overlay, draw_fps, draw_counts
from config import Config


class TrackingPipeline:
    def __init__(self, config: Config):
        self.cfg = config
        self.segmenter = SegmentationModel(
            model_name=config.model_name,
            device=config.device,
            confidence_threshold=config.confidence_threshold,
        )
        self.tracker = Tracker(
            iou_threshold=config.iou_threshold,
            max_lost_frames=config.max_lost_frames,
            min_hits=config.min_hits,
        )

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        if self.cfg.target_size:
            disp = cv2.resize(frame, self.cfg.target_size)
        else:
            disp = frame.copy()

        mask = self.segmenter.get_person_mask(disp, self.cfg.person_class_id)
        instances = extract_instances(mask, self.cfg.min_area, self.cfg.kernel_size)
        tracked = self.tracker.update(instances)

        for trk in tracked:
            tb = trk["bbox"]
            best_iou, best_inst = 0.0, None
            for inst in instances:
                ib = inst["bbox"]
                inter_x1 = max(tb[0], ib[0])
                inter_y1 = max(tb[1], ib[1])
                inter_x2 = min(tb[2], ib[2])
                inter_y2 = min(tb[3], ib[3])
                inter = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
                union = (tb[2] - tb[0]) * (tb[3] - tb[1]) + (ib[2] - ib[0]) * (ib[3] - ib[1]) - inter
                iou = inter / union if union > 0 else 0
                if iou > best_iou:
                    best_iou = iou
                    best_inst = inst
            trk["mask"] = best_inst["mask"] if best_inst and best_iou > 0.3 else None

        result = draw_overlay(
            disp, tracked,
            show_mask=self.cfg.show_mask,
            show_box=self.cfg.show_box,
            show_id=self.cfg.show_id,
            mask_alpha=self.cfg.mask_alpha,
        )
        return result, len(tracked)

    def run_video(self, source: str = "", output: str = "output.mp4",
                  display: bool = True):
        cap = cv2.VideoCapture(source if source else 0)
        if not cap.isOpened():
            raise IOError(f"Cannot open video source: {source or 'webcam'}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if self.cfg.target_size:
            out_w, out_h = self.cfg.target_size
        else:
            out_w, out_h = w, h

        writer = cv2.VideoWriter(
            output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h)
        )

        frame_count = 0
        proc_times = []

        print(f"Processing video -> {output}")
        print(f"Output size: {out_w}x{out_h} @ {fps:.1f} FPS")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if self.cfg.frame_skip > 0 and (frame_count - 1) % (self.cfg.frame_skip + 1) != 0:
                continue

            t0 = time.perf_counter()
            result, people_count = self._process_frame(frame)
            elapsed = time.perf_counter() - t0
            proc_times.append(elapsed)

            if self.cfg.show_fps:
                avg_fps = 1.0 / (sum(proc_times[-30:]) / max(len(proc_times[-30:]), 1))
                result = draw_fps(result, avg_fps)
                result = draw_counts(result, people_count)

            writer.write(result)

            if display:
                cv2.imshow("People Tracking", result)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

            if frame_count % 100 == 0:
                avg = sum(proc_times[-100:]) / len(proc_times[-100:])
                print(f"  Frame {frame_count} | {1/avg:.1f} FPS | {people_count} people")

        cap.release()
        writer.release()
        cv2.destroyAllWindows()

        total = len(proc_times)
        avg_fps = total / sum(proc_times) if proc_times else 0
        print(f"\nDone. Processed {frame_count} frames in {sum(proc_times):.1f}s")
        print(f"Average throughput: {avg_fps:.1f} FPS")
