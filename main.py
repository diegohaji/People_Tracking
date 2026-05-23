import argparse
import sys

from config import Config
from src.pipeline import TrackingPipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="People Tracking with Semantic Segmentation"
    )
    parser.add_argument("--input", "-i", type=str, default="",
                        help="Input video path (empty = webcam)")
    parser.add_argument("--output", "-o", type=str, default="output.mp4",
                        help="Output video path")
    model_choices = [
        "deeplabv3_resnet50", "deeplabv3_resnet101",
        "fcn_resnet50", "fcn_resnet101", "lraspp_mobilenetv3",
        "smp_unet_resnet50", "smp_unet_resnet101",
        "smp_unetplusplus_resnet50", "smp_deeplabv3plus_resnet50",
        "smp_deeplabv3plus_resnet101", "smp_manet_resnet50",
        "smp_linknet_resnet50", "smp_fpn_resnet50", "smp_pspnet_resnet50",
    ]
    parser.add_argument("--model", type=str, default="deeplabv3_resnet50",
                        choices=model_choices,
                        help="Segmentation model (smp_* = segmentation_models_pytorch)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (cuda / cpu)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Confidence threshold")
    parser.add_argument("--target-size", type=int, nargs=2,
                        default=(640, 480), metavar=("W", "H"),
                        help="Resize frame to WxH for processing")
    parser.add_argument("--min-area", type=int, default=500,
                        help="Minimum pixel area for a person instance")
    parser.add_argument("--no-display", action="store_true",
                        help="Disable real-time display")
    parser.add_argument("--no-mask", action="store_true",
                        help="Hide mask overlay")
    parser.add_argument("--no-box", action="store_true",
                        help="Hide bounding boxes")
    parser.add_argument("--no-id", action="store_true",
                        help="Hide ID labels")
    parser.add_argument("--no-fps", action="store_true",
                        help="Hide FPS counter")
    parser.add_argument("--iou-threshold", type=float, default=0.3,
                        help="IoU threshold for tracker matching")
    parser.add_argument("--max-lost", type=int, default=30,
                        help="Max frames to keep a lost track")
    parser.add_argument("--min-hits", type=int, default=3,
                        help="Min detections before track is shown")
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = Config(
        model_name=args.model,
        device=args.device,
        confidence_threshold=args.threshold,
        min_area=args.min_area,
        input_path=args.input,
        output_path=args.output,
        target_size=tuple(args.target_size),
        show_mask=not args.no_mask,
        show_box=not args.no_box,
        show_id=not args.no_id,
        show_fps=not args.no_fps,
        iou_threshold=args.iou_threshold,
        max_lost_frames=args.max_lost,
        min_hits=args.min_hits,
    )

    pipeline = TrackingPipeline(cfg)
    pipeline.run_video(
        source=cfg.input_path,
        output=cfg.output_path,
        display=not args.no_display,
    )


if __name__ == "__main__":
    main()
