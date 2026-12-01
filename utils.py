"""OCR post-processing, vehicle-to-plate association, and CSV export helpers."""
from __future__ import annotations

import string
from typing import Dict, Optional, Sequence, Tuple

import easyocr

# Lazy-initialized EasyOCR reader so importing helpers does not trigger model downloads immediately.
_reader: Optional[easyocr.Reader] = None

# Character disambiguation tables for 7-character UK-format license plates (LLNNLLL)
dict_char_to_int = {"O": "0", "I": "1", "J": "3", "A": "4", "G": "6", "S": "5"}
dict_int_to_char = {"0": "O", "1": "I", "3": "J", "4": "A", "6": "G", "5": "S"}


def _get_reader() -> easyocr.Reader:
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(["en"], gpu=False)
    return _reader


def format_license(text: str) -> str:
    """Normalize ambiguous OCR glyphs using positional letter/digit rules."""
    mapping = {
        0: dict_int_to_char,
        1: dict_int_to_char,
        2: dict_char_to_int,
        3: dict_char_to_int,
        4: dict_int_to_char,
        5: dict_int_to_char,
        6: dict_int_to_char,
    }
    return "".join(mapping[idx].get(text[idx], text[idx]) for idx in range(7))


def license_complies_format(text: str) -> bool:
    """Verify whether normalized OCR text matches the 7-character LLNNLLL format."""
    if len(text) != 7:
        return False

    digits = set(string.digits) | set(dict_char_to_int.keys())
    letters = set(string.ascii_uppercase) | set(dict_int_to_char.keys())

    return (
        text[0] in letters
        and text[1] in letters
        and text[2] in digits
        and text[3] in digits
        and text[4] in letters
        and text[5] in letters
        and text[6] in letters
    )


def get_car(
    license_plate: Sequence[float], vehicle_track_ids: Sequence[Sequence[float]]
) -> Tuple[float, float, float, float, float]:
    """Match a detected plate bounding box to its enclosing tracked vehicle."""
    x1, y1, x2, y2, _, _ = license_plate
    for vehicle in vehicle_track_ids:
        x1car, y1car, x2car, y2car, car_id = vehicle
        if x1 > x1car and y1 > y1car and x2 < x2car and y2 < y2car:
            return x1car, y1car, x2car, y2car, car_id
    return -1, -1, -1, -1, -1


def read_license_plate(license_plate_crop) -> Tuple[Optional[str], Optional[float]]:
    """Run EasyOCR on a cropped plate image and return (formatted_plate, confidence)."""
    detections = _get_reader().readtext(license_plate_crop)
    for _, text, score in detections:
        normalized = text.upper().replace(" ", "")
        if license_complies_format(normalized):
            return format_license(normalized), float(score)
    return None, None


def write_result_csv_file(results: Dict[int, Dict[float, dict]], output_path: str) -> None:
    """Write frame-level vehicle tracking and plate OCR results to CSV."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(
            "frame_number,car_id,car_bbox,license_plate_bbox,"
            "license_plate_bbox_score,license_number,license_number_score\n"
        )
        for frame_number, cars in results.items():
            for car_id, entry in cars.items():
                if (
                    "car" in entry
                    and "license_plate" in entry
                    and "text" in entry["license_plate"]
                ):
                    cb = entry["car"]["bbox"]
                    pb = entry["license_plate"]["bbox"]
                    f.write(
                        f"{frame_number},{car_id},"
                        f"[{cb[0]} {cb[1]} {cb[2]} {cb[3]}],"
                        f"[{pb[0]} {pb[1]} {pb[2]} {pb[3]}],"
                        f"{entry['license_plate']['bbox_score']},"
                        f"{entry['license_plate']['text']},"
                        f"{entry['license_plate']['text_score']}\n"
                    )
