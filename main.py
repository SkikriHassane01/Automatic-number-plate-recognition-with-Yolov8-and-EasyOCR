"""Automatic Number Plate Recognition (ANPR) pipeline with YOLOv8, SORT, and EasyOCR.

Pipeline stages:
1. Detect vehicles (car, motorcycle, bus, truck) with a COCO-pretrained YOLOv8 model.
2. Track vehicle identities across frames via the SORT Kalman/Hungarian tracker.
3. Localize license plates with a dedicated YOLOv8 plate detector.
4. Associate each plate with its parent vehicle track, crop + preprocess, and run EasyOCR.
5. Export structured detections and confidence metrics to CSV (and optional annotated video).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from logger import logger
from sort import Sort
from utils import get_car, read_license_plate, write_result_csv_file

# COCO vehicle class IDs: car (2), motorcycle (3), bus (5), truck (7)
VEHICLE_CLASS_IDS = {2, 3, 5, 7}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLOv8 + SORT + EasyOCR Automatic Number Plate Recognition."
    )
    parser.add_argument(
        "--video",
        default="./Video/video1.mp4",
        help="Input video path or camera index (e.g. 0).",
    )
    parser.add_argument(
        "--vehicle-model",
        default="./models/yolov8n.pt",
        help="Path to YOLOv8 COCO vehicle detector weights.",
    )
    parser.add_argument(
        "--plate-model",
        default="./models/license_plate_detector.pt",
        help="Path to fine-tuned YOLOv8 license plate detector weights.",
    )
    parser.add_argument(
        "--output",
        default="./results.csv",
        help="Destination CSV path for recognition logs.",
    )
    parser.add_argument(
        "--save-video",
        default=None,
        help="Optional output path to save annotated MP4 video.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Minimum YOLOv8 confidence threshold.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame limit for quick benchmarking.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV preview window (recommended for headless environments).",
    )
    return parser.parse_args()


def _annotate_frame(
    frame: np.ndarray,
    car_bbox: Tuple[float, float, float, float],
    plate_bbox: Tuple[float, float, float, float],
    car_id: float,
    plate_text: str,
    confidence: float,
) -> None:
    """Draw vehicle track box, plate box, and OCR badge directly onto the frame."""
    cx1, cy1, cx2, cy2 = map(int, car_bbox)
    px1, py1, px2, py2 = map(int, plate_bbox)

    cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (232, 192, 168), 2)
    cv2.rectangle(frame, (px1, py1), (px2, py2), (128, 168, 197), 2)

    label = f"ID {int(car_id)} | {plate_text} ({confidence * 100:.0f}%)"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    y_top = max(th + 8, py1 - 6)
    cv2.rectangle(frame, (px1, y_top - th - 8), (px1 + tw + 10, y_top + 2), (18, 20, 28), -1)
    cv2.putText(
        frame,
        label,
        (px1 + 5, y_top - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (244, 241, 234),
        2,
        cv2.LINE_AA,
    )


def run_anpr(
    video_source: str,
    vehicle_model_path: str,
    plate_model_path: str,
    output_csv: str,
    conf: float = 0.25,
    display: bool = True,
    save_video: Optional[str] = None,
    max_frames: Optional[int] = None,
) -> Dict[int, Dict[float, dict]]:
    """Execute end-to-end vehicle tracking and license plate recognition."""
    source: object = int(video_source) if video_source.isdigit() else video_source
    if isinstance(source, str) and not Path(source).exists():
        raise FileNotFoundError(f"Video file not found: {source}")

    for weight_path in (vehicle_model_path, plate_model_path):
        if not Path(weight_path).exists():
            raise FileNotFoundError(f"Model weights not found: {weight_path}")

    logger.info("Loading YOLOv8 models: vehicle=%s plate=%s", vehicle_model_path, plate_model_path)
    yolo_model = YOLO(vehicle_model_path)
    license_plate_detector = YOLO(plate_model_path)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {video_source}")

    writer: Optional[cv2.VideoWriter] = None
    if save_video:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_video, fourcc, fps, (w, h))

    tracker = Sort()
    results: Dict[int, Dict[float, dict]] = {}
    frame_number = -1

    try:
        while True:
            success, img = cap.read()
            if not success:
                logger.info("End of video stream reached at frame %d.", frame_number + 1)
                break

            frame_number += 1
            if max_frames is not None and frame_number >= max_frames:
                break

            results[frame_number] = {}
            frame_h, frame_w = img.shape[:2]

            # 1. Vehicle detection
            detections = yolo_model(img, conf=conf, verbose=False)[0]
            vehicle_boxes: List[List[float]] = []
            for x1, y1, x2, y2, score, class_id in detections.boxes.data.tolist():
                if int(class_id) in VEHICLE_CLASS_IDS:
                    vehicle_boxes.append([x1, y1, x2, y2, score])

            if not vehicle_boxes:
                if writer:
                    writer.write(img)
                continue

            # 2. Multi-object SORT tracking
            tracker_ids = tracker.update(np.asarray(vehicle_boxes, dtype=np.float32))

            # 3. License plate detection
            plate_detections = license_plate_detector(img, conf=conf, verbose=False)[0]
            for plate in plate_detections.boxes.data.tolist():
                x1, y1, x2, y2, score, _ = plate
                x1car, y1car, x2car, y2car, car_id = get_car(plate, tracker_ids)
                if car_id == -1:
                    continue

                # Safe clamped crop
                cy1, cy2 = max(0, int(y1)), min(frame_h, int(y2))
                cx1, cx2 = max(0, int(x1)), min(frame_w, int(x2))
                plate_crop = img[cy1:cy2, cx1:cx2]
                if plate_crop.size == 0:
                    continue

                plate_gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
                _, plate_thresh = cv2.threshold(plate_gray, 64, 255, cv2.THRESH_BINARY_INV)

                # Try OCR on original crop first, fall back to binary thresholded crop
                plate_text, plate_conf = read_license_plate(plate_crop)
                if plate_text is None:
                    plate_text, plate_conf = read_license_plate(plate_thresh)

                if plate_text is not None and plate_conf is not None:
                    results[frame_number][car_id] = {
                        "car": {"bbox": [x1car, y1car, x2car, y2car]},
                        "license_plate": {
                            "bbox": [x1, y1, x2, y2],
                            "text": plate_text,
                            "bbox_score": score,
                            "text_score": plate_conf,
                        },
                    }
                    _annotate_frame(
                        img,
                        (x1car, y1car, x2car, y2car),
                        (x1, y1, x2, y2),
                        car_id,
                        plate_text,
                        plate_conf,
                    )

            if writer:
                writer.write(img)

            if display:
                cv2.imshow("ANPR — YOLOv8 + EasyOCR", img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    write_result_csv_file(results, output_csv)
    logger.info("Saved ANPR results for %d frames to %s", frame_number + 1, output_csv)
    return results


if __name__ == "__main__":
    cli_args = parse_args()
    run_anpr(
        video_source=cli_args.video,
        vehicle_model_path=cli_args.vehicle_model,
        plate_model_path=cli_args.plate_model,
        output_csv=cli_args.output,
        conf=cli_args.conf,
        display=not cli_args.no_display,
        save_video=cli_args.save_video,
        max_frames=cli_args.max_frames,
    )
