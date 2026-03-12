# ─────────────────────────────────────────────────────────────────────────────
# ML PIPELINE — YOLO + EasyOCR License Plate Detection
# Models are loaded GLOBALLY so they stay in memory across requests.
# ─────────────────────────────────────────────────────────────────────────────

import cv2
import numpy as np
import re
import os
from pathlib import Path
from ultralytics import YOLO
import easyocr

# ── Global Model Loading ────────────────────────────────────────────────────
# Loaded once at module import — shared by both the FastAPI server and
# the Celery worker (whichever process imports this file first).

# Default: resolve best.pt from "Training files/" in the project root
# (one level above the Backend/ directory)
_BACKEND_DIR = Path(__file__).resolve().parent
_DEFAULT_MODEL = str(_BACKEND_DIR.parent / "Training files" / "best.pt")
MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", _DEFAULT_MODEL)
print(f"[ml_pipeline] Loading YOLO model from: {MODEL_PATH}")
detector = YOLO(MODEL_PATH)

print("[ml_pipeline] Loading EasyOCR readers...")
# Chinese + English reader for general use
reader_general = easyocr.Reader(["ch_sim", "en"], gpu=True)
# English-only reader with plate-character allowlist (much more accurate for Latin plates)
reader_latin = easyocr.Reader(["en"], gpu=True)
print("[ml_pipeline] ✅ Models loaded!\n")

# Characters valid on license plates (for allowlist-based OCR)
_PLATE_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# Minimum crop width for reliable OCR (upscale if smaller)
_MIN_OCR_WIDTH = 300

# Common OCR misreads — position-aware correction
_DIGIT_TO_LETTER = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G"}
_LETTER_TO_DIGIT = {"O": "0", "I": "1", "S": "5", "B": "8", "Z": "2", "G": "6", "D": "0", "Q": "0"}


# ═════════════════════════════════════════════════════════════════════════════
# OCR PREPROCESSING — Multi-strategy approach
# ═════════════════════════════════════════════════════════════════════════════

def _upscale_crop(crop: np.ndarray) -> np.ndarray:
    """Upscale small plate crops so OCR has enough pixel detail."""
    h, w = crop.shape[:2]
    if w >= _MIN_OCR_WIDTH:
        return crop
    scale = _MIN_OCR_WIDTH / w
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)


def _deskew_plate(crop: np.ndarray) -> np.ndarray:
    """
    Attempt to straighten a skewed plate using contour analysis.
    Falls back to the original crop if no good contour is found.
    """
    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        # Dilate to connect edges
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        edges = cv2.dilate(edges, kernel, iterations=1)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return crop

        # Find the largest rectangular contour
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        angle = rect[-1]

        # Correct angle
        if angle < -45:
            angle += 90
        elif angle > 45:
            angle -= 90

        # Only correct if skew is modest (< 15 degrees)
        if abs(angle) < 1 or abs(angle) > 15:
            return crop

        h, w = crop.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(crop, M, (w, h), flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)
        return rotated
    except Exception:
        return crop


def _preprocess_variants(crop: np.ndarray) -> list[np.ndarray]:
    """
    Generate multiple preprocessed versions of a plate crop.
    OCR runs on each; the best result (highest confidence) wins.
    """
    crop = _upscale_crop(crop)
    crop = _deskew_plate(crop)
    variants = []

    # ── Variant 1: Original color ───────────────────────────────────────
    variants.append(crop.copy())

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # ── Variant 2: CLAHE contrast enhancement ───────────────────────────
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    variants.append(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR))

    # ── Variant 3: Strong CLAHE + sharpen ───────────────────────────────
    clahe_strong = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4, 4))
    strong = clahe_strong.apply(gray)
    sharp_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    strong = cv2.filter2D(strong, -1, sharp_kernel)
    variants.append(cv2.cvtColor(strong, cv2.COLOR_GRAY2BGR))

    # ── Variant 4: Bilateral denoised + Otsu ────────────────────────────
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)
    _, otsu = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel)
    variants.append(cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR))

    # ── Variant 5: Inverted (white-on-dark plates) ──────────────────────
    _, inv = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    inv = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel)
    variants.append(cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR))

    # ── Variant 6: Gamma correction (brighten dark plates) ──────────────
    gamma = 1.5
    lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255
                     for i in range(256)]).astype("uint8")
    bright = cv2.LUT(gray, lut)
    variants.append(cv2.cvtColor(bright, cv2.COLOR_GRAY2BGR))

    return variants


def _clean_plate_text(raw_text: str) -> str:
    """
    Post-process OCR text: uppercase, strip noise characters,
    and apply common character corrections.
    """
    text = raw_text.upper().strip()
    # Keep only alphanumeric and spaces
    text = re.sub(r"[^A-Z0-9 ]", "", text)
    text = re.sub(r" +", " ", text).strip()
    return text


def _ocr_plate_crop(crop: np.ndarray) -> tuple[str, float]:
    """
    Run EasyOCR on multiple preprocessed variants of a plate crop
    with BOTH the general and Latin-allowlisted readers.
    Returns the (text, avg_confidence) with the best score.
    """
    variants = _preprocess_variants(crop)

    best_text = ""
    best_score = 0.0

    for variant in variants:
        # Run BOTH readers on each variant
        for rdr, use_allowlist in [(reader_latin, True), (reader_general, False)]:
            try:
                kwargs = {
                    "detail": 1,
                    "paragraph": False,
                    "width_ths": 0.8,      # merge nearby text boxes
                    "mag_ratio": 1.5,       # internal magnification
                }
                if use_allowlist:
                    kwargs["allowlist"] = _PLATE_ALLOWLIST

                ocr_results = rdr.readtext(variant, **kwargs)
                if not ocr_results:
                    continue

                # Sort left-to-right by x-position
                ocr_results.sort(key=lambda r: r[0][0][0])

                text_parts = []
                conf_sum = 0.0
                for (_, text, conf) in ocr_results:
                    text_parts.append(text)
                    conf_sum += conf

                combined = " ".join(text_parts).strip()
                avg_conf = conf_sum / len(ocr_results) if ocr_results else 0.0

                # Clean for Latin reader
                if use_allowlist:
                    combined = _clean_plate_text(combined)

                # Score: confidence × text-length bonus
                # Typical plates are 5-10 chars — reward being in that range
                clean_len = len(combined.replace(" ", ""))
                length_bonus = 1.0
                if 5 <= clean_len <= 10:
                    length_bonus = 1.3
                elif 3 <= clean_len < 5:
                    length_bonus = 1.1

                score = avg_conf * length_bonus * (1 + 0.05 * clean_len)

                if score > best_score and clean_len >= 2:
                    best_score = score
                    best_text = combined

            except Exception:
                continue

    return best_text, best_score


# ═════════════════════════════════════════════════════════════════════════════
# IMAGE PROCESSING
# ═════════════════════════════════════════════════════════════════════════════

def process_image_frame(image_path: str, conf_threshold: float = 0.25) -> list[dict]:
    """
    Run YOLO detection + EasyOCR on a single image.

    Returns:
        List of dicts: [{"bbox": [x1,y1,x2,y2], "text": "ABC123", "confidence": 0.85}, ...]
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    h, w = img.shape[:2]

    # Step 1: YOLO detection
    results = detector(image_path, conf=conf_threshold, iou=0.45, imgsz=640, verbose=False)

    detections = []

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = round(box.conf[0].item(), 4)

            # Step 2: Crop the plate region with padding
            pad = 8
            crop = img[
                max(0, y1 - pad) : min(h, y2 + pad),
                max(0, x1 - pad) : min(w, x2 + pad),
            ]

            # Step 3: Multi-strategy OCR
            plate_text, _ = _ocr_plate_crop(crop)

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "text": plate_text,
                "confidence": confidence,
            })

    return detections


# ═════════════════════════════════════════════════════════════════════════════
# VIDEO PROCESSING
# ═════════════════════════════════════════════════════════════════════════════

def _iou(box_a: list, box_b: list) -> float:
    """Intersection-over-Union between two [x1,y1,x2,y2] boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter == 0:
        return 0.0
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / float(area_a + area_b - inter)


def _process_single_frame(
    frame: np.ndarray,
    conf_threshold: float = 0.25,
) -> tuple[np.ndarray, list[dict]]:
    """
    Process one video frame: detect plates, OCR, annotate.

    Returns:
        (annotated_frame, detections_list)
    """
    h, w = frame.shape[:2]
    annotated = frame.copy()

    results = detector(frame, conf=conf_threshold, iou=0.45, imgsz=640, verbose=False)

    # Collect raw detections
    raw = []
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            raw.append((x1, y1, x2, y2, box.conf[0].item()))

    # Intra-frame NMS — suppress weaker overlapping boxes
    keep = [True] * len(raw)
    for i in range(len(raw)):
        for j in range(len(raw)):
            if i == j or not keep[j]:
                continue
            if _iou(raw[i][:4], raw[j][:4]) > 0.35 and raw[i][4] < raw[j][4]:
                keep[i] = False
                break

    detections = []
    sf = max(w, h) / 1280  # scale factor for annotation sizing

    for idx, (x1, y1, x2, y2, confidence) in enumerate(raw):
        if not keep[idx]:
            continue

        # OCR the plate crop
        pad = 8
        crop = frame[
            max(0, y1 - pad) : min(h, y2 + pad),
            max(0, x1 - pad) : min(w, x2 + pad),
        ]
        plate_text, _ = _ocr_plate_crop(crop)

        detections.append({
            "bbox": [x1, y1, x2, y2],
            "text": plate_text,
            "confidence": round(confidence, 4),
        })

        # ── Draw annotation on frame ────────────────────────────────────
        box_th = max(2, int(2 * sf))
        fs_box = 0.6 * sf
        txt_th = max(1, int(1.5 * sf))
        color = (0, 255, 0)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, box_th)

        label = plate_text if plate_text else "Plate"
        label_str = f"{label} ({confidence:.2f})"
        (tw, th_t), _ = cv2.getTextSize(
            label_str, cv2.FONT_HERSHEY_SIMPLEX, fs_box, txt_th
        )
        gap = int(4 * sf)
        ly = y1 - gap
        if ly - th_t - int(6 * sf) < 0:
            ly = y1 + th_t + int(6 * sf) + gap

        pb = int(6 * sf)
        cv2.rectangle(
            annotated,
            (x1, ly - th_t - pb),
            (x1 + tw + pb * 2, ly + int(2 * sf)),
            (0, 0, 0), -1,
        )
        cv2.putText(
            annotated, label_str, (x1 + pb, ly),
            cv2.FONT_HERSHEY_SIMPLEX, fs_box, color, txt_th,
        )

    return annotated, detections


def process_video_file(
    input_path: str,
    output_path: str,
    conf_threshold: float = 0.25,
    skip_frames: int = 2,
    progress_callback=None,
) -> dict:
    """
    Process an entire video file: detect + OCR every Nth frame, annotate,
    and write the result to output_path.

    Args:
        input_path:        Path to input .mp4
        output_path:       Path to write annotated output .mp4
        conf_threshold:    YOLO confidence threshold
        skip_frames:       Process every (skip_frames+1)th frame
        progress_callback: Optional callable(current_frame, total_frames)

    Returns:
        {"total_frames": int, "detections_count": int, "output_file": str}
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {input_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    total_detections = 0
    last_annotated = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % (skip_frames + 1) == 0:
            annotated, detections = _process_single_frame(frame, conf_threshold)
            last_annotated = annotated
            total_detections += len(detections)
        else:
            annotated = last_annotated if last_annotated is not None else frame

        writer.write(annotated)

        if progress_callback and frame_idx % 30 == 0:
            progress_callback(frame_idx, total_frames)

        frame_idx += 1

    cap.release()
    writer.release()

    return {
        "total_frames": frame_idx,
        "detections_count": total_detections,
        "output_file": output_path,
    }
