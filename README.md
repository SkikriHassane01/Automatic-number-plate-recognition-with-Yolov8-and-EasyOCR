# Automatic Number Plate Recognition (YOLOv8 + SORT + EasyOCR)

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-A8C0E8)](https://docs.ultralytics.com/)
[![EasyOCR](https://img.shields.io/badge/OCR-EasyOCR-10B981)](https://github.com/JaidedAI/EasyOCR)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV-C5A880)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B)](LICENSE)

End-to-end **Automatic Number Plate Recognition (ANPR)** pipeline combining dual-stage **YOLOv8** object detection (vehicle localization + fine-tuned plate detector), **SORT** Kalman/Hungarian multi-object tracking, **OpenCV** plate preprocessing, and **EasyOCR** character decoding with positional format validation (`LLNNLLL`) and structured CSV logging.

<p align="center">
  <img src="assets/demo.gif" alt="ANPR YOLOv8 + EasyOCR Pipeline Demo" width="720" />
</p>

---

## Architecture & Pipeline Stages

```text
Video / Camera Stream
   │
   ├─► 1. Vehicle Detection     (YOLOv8n COCO classes: car, motorcycle, bus, truck)
   ├─► 2. Multi-Object Tracking (SORT Kalman filter + IoU Hungarian assignment)
   ├─► 3. Plate Localization    (Fine-tuned YOLOv8 license plate detector)
   ├─► 4. Plate–Car Association (Spatial containment check via utils.get_car)
   ├─► 5. Crop & Preprocessing  (Safe ROI clamp + grayscale + THRESH_BINARY_INV fallback)
   ├─► 6. OCR & Format Cleaning (EasyOCR + positional digit/letter disambiguation)
   └─► 7. Structured Export     (Frame-by-frame bounding boxes & confidence scores → results.csv)
```

### Plate Format Disambiguation (`utils.py`)
To reduce classic OCR confusions (`O ↔ 0`, `I ↔ 1`, `J ↔ 3`, `A ↔ 4`, `G ↔ 6`, `S ↔ 5`), every decoded candidate is validated against the 7-character UK plate structure (`LL NN LLL` — see [`example_number_plate.png`](example_number_plate.png)) before normalization and logging.

---

## Quick Start

```bash
git clone https://github.com/SkikriHassane01/Automatic-number-plate-recognition-with-Yolov8-and-EasyOCR.git
cd Automatic-number-plate-recognition-with-Yolov8-and-EasyOCR

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Place your YOLOv8 weights under `./models/` (`yolov8n.pt` and `license_plate_detector.pt`), then run:

```bash
# Process a video file and export structured results to CSV
python main.py \
  --video ./Video/video1.mp4 \
  --vehicle-model ./models/yolov8n.pt \
  --plate-model ./models/license_plate_detector.pt \
  --output ./results.csv \
  --save-video ./annotated_output.mp4

# Headless server / batch mode (no OpenCV GUI window)
python main.py --video ./Video/video1.mp4 --no-display
```

### CLI Options

| Flag | Default | Description |
|---|---|---|
| `--video` | `./Video/video1.mp4` | Video file path or webcam index (`0`) |
| `--vehicle-model` | `./models/yolov8n.pt` | YOLOv8 COCO vehicle detector weights |
| `--plate-model` | `./models/license_plate_detector.pt` | Fine-tuned YOLOv8 license plate detector weights |
| `--output` | `./results.csv` | Output CSV file path |
| `--save-video` | `None` | Optional path to save annotated MP4 video |
| `--conf` | `0.25` | Minimum YOLOv8 detection confidence threshold |
| `--max-frames` | `None` | Optional frame limit for quick benchmarking |
| `--no-display` | `False` | Run without `cv2.imshow` window |

---

## Sample Output (`results.csv`)

| `frame_number` | `car_id` | `license_number` | `bbox_score` | `text_score` |
|---:|---:|:---:|---:|---:|
| 25 | `3.0` | `NA13NRU` | `0.541` | `0.765` |
| 61 | `5.0` | `WI51VSU` | `0.610` | `0.631` |
| 74 | `6.0` | `GX15OGJ` | `0.582` | `0.623` |

---

## Repository Structure

```text
├── main.py                  # CLI ANPR inference, annotation & video export pipeline
├── utils.py                 # Lazy EasyOCR reader, UK format validator & CSV writer
├── sort.py                  # SORT Kalman-filter multi-object vehicle tracker
├── logger.py                # Structured file logging configuration
├── coco_model.md            # COCO 80-class index reference for YOLOv8
├── results.csv              # Recorded sample inference output across tracked vehicles
├── example_number_plate.png # Reference UK plate syntax diagram
├── assets/demo.gif          # Live pipeline demo preview
└── requirements.txt         # Python dependencies
```

---

## License

MIT License — see [LICENSE](LICENSE).
