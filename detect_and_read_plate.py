# ─────────────────────────────────────────────────────────────────────────────
# LICENSE PLATE DETECTION + OCR (Text Recognition)
# Detects plates with trained YOLO → Reads text with EasyOCR → Draws on image
# ─────────────────────────────────────────────────────────────────────────────

import cv2
import numpy as np
import random
from pathlib import Path
from ultralytics import YOLO
import easyocr
import matplotlib.pyplot as plt
import matplotlib

# Use a font that supports Chinese characters
matplotlib.rcParams['font.family'] = ['Microsoft YaHei', 'SimHei', 'sans-serif']

# ── Load Models ──────────────────────────────────────────────────────────────

# 1. Load your trained YOLO plate detector
BEST_PT = Path("runs/detect/runs/detect/lsvlp_plate_detector/weights/best.pt")
assert BEST_PT.exists(), f"best.pt not found at {BEST_PT}"
detector = YOLO(str(BEST_PT))

# 2. Initialize EasyOCR (Chinese + English — covers Chinese license plates)
#    First run will download language models (~100MB), then cached for future use
print("Loading EasyOCR (first run downloads language models)...")
reader = easyocr.Reader(['ch_sim', 'en'], gpu=True)
print("✅ Both models loaded!")


# ── Main Function ────────────────────────────────────────────────────────────

def detect_and_read_plates(image_path, conf_threshold=0.25, show=True, save_path=None):
    """
    Full pipeline: Detect license plates → Read plate text → Draw on image.

    Args:
        image_path      : Path to input image (.jpg)
        conf_threshold  : YOLO confidence threshold
        show            : Display result with matplotlib
        save_path       : If provided, save annotated image to this path

    Returns:
        List of dicts with 'bbox', 'confidence', 'plate_text'
    """
    image_path = Path(image_path)
    img = cv2.imread(str(image_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    # ── Step 1: Detect plates with YOLO ──────────────────────────────────────
    results = detector(str(image_path), conf=conf_threshold, iou=0.45, imgsz=640, verbose=False)

    plates = []
    annotated_img = img_rgb.copy()

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = box.conf[0].item()

            # ── Step 2: Crop the plate region ────────────────────────────────
            # Add a small padding around the crop for better OCR
            pad = 5
            crop_y1 = max(0, y1 - pad)
            crop_y2 = min(h, y2 + pad)
            crop_x1 = max(0, x1 - pad)
            crop_x2 = min(w, x2 + pad)
            plate_crop = img[crop_y1:crop_y2, crop_x1:crop_x2]

            # ── Step 2.5: Preprocess crop for better OCR ─────────────────────
            # Grayscale → Bilateral Filter (denoise, keep edges) → Binarize
            gray_crop = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
            gray_crop = cv2.bilateralFilter(gray_crop, 11, 17, 17)
            gray_crop = cv2.adaptiveThreshold(
                gray_crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )

            # ── Step 3: OCR the preprocessed plate ───────────────────────────
            ocr_results = reader.readtext(gray_crop)

            # Combine all detected text pieces into one string
            plate_text = ""
            if ocr_results:
                # Sort by x-position (left to right) for proper reading order
                ocr_results.sort(key=lambda x: x[0][0][0])
                plate_text = " ".join([text for (_, text, _) in ocr_results])

            plates.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": confidence,
                "plate_text": plate_text.strip()
            })

            # ── Step 4: Draw on the image ────────────────────────────────────
            # Draw bounding box (green)
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Prepare label text
            label = plate_text.strip() if plate_text.strip() else "Plate"
            label_with_conf = f"{label} ({confidence:.2f})"

            # Draw label background (dark box above the plate for readability)
            font_scale = 0.7
            thickness = 2
            (tw, th), _ = cv2.getTextSize(label_with_conf, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

            # Position: above the bounding box
            label_y = max(y1 - 10, th + 5)

            cv2.rectangle(annotated_img,
                         (x1, label_y - th - 8),
                         (x1 + tw + 8, label_y + 4),
                         (0, 0, 0), -1)  # Black background
            cv2.putText(annotated_img, label_with_conf,
                       (x1 + 4, label_y - 2),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                       (0, 255, 0), thickness)  # Green text

    # ── Display ──────────────────────────────────────────────────────────────
    if show:
        fig, ax = plt.subplots(1, 1, figsize=(14, 8))
        ax.imshow(annotated_img)

        # Add plate text annotations using matplotlib (supports Chinese fonts)
        for p in plates:
            x1, y1, x2, y2 = p["bbox"]
            if p["plate_text"]:
                ax.text(x1, y1 - 15, p["plate_text"],
                       color='lime', fontsize=14, fontweight='bold',
                       bbox=dict(facecolor='black', alpha=0.8, pad=3, edgecolor='lime'))

        ax.set_title(f"{image_path.name} — {len(plates)} plate(s) detected", fontsize=13)
        ax.axis("off")
        plt.tight_layout()
        plt.show()

    # ── Save ─────────────────────────────────────────────────────────────────
    if save_path:
        save_img = cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(save_path), save_img)
        print(f"💾 Saved annotated image to: {save_path}")

    # ── Print results ────────────────────────────────────────────────────────
    print(f"\n📸 {image_path.name}: {len(plates)} plate(s) found")
    for i, p in enumerate(plates):
        print(f"   [{i+1}] Text: {p['plate_text'] or '(unreadable)'}  |  Conf: {p['confidence']:.2f}  |  Box: {p['bbox']}")

    return plates


# ═════════════════════════════════════════════════════════════════════════════
# RUN ON MANY TEST IMAGES
# ═════════════════════════════════════════════════════════════════════════════

OUTPUT_PATH = Path(r"C:\Users\Pradeep S\Downloads\yolo_dataset")
test_images = list((OUTPUT_PATH / "images" / "test").glob("*.jpg"))

# ── How many images to test ──────────────────────────────────────────────────
# Change NUM_IMAGES to test more or fewer images
# Set to None to run on ALL test images

NUM_IMAGES = None  # None = ALL images, or set a number like 10, 20, 50, etc.

if test_images:
    if NUM_IMAGES is None:
        # Run on ALL test images
        samples = test_images
        print(f"🚀 Running on ALL {len(samples)} test images...\n")
    else:
        samples = random.sample(test_images, min(NUM_IMAGES, len(test_images)))
        print(f"🚀 Running on {len(samples)} random test images...\n")

    all_results = []
    for i, img_path in enumerate(samples):
        print(f"\n{'─'*60}")
        print(f"  Image {i+1}/{len(samples)}")
        print(f"{'─'*60}")
        result = detect_and_read_plates(img_path, conf_threshold=0.25)
        all_results.append({"image": img_path.name, "plates": result})

    # ── Summary ──────────────────────────────────────────────────────────────
    total_plates = sum(len(r["plates"]) for r in all_results)
    plates_with_text = sum(
        1 for r in all_results
        for p in r["plates"]
        if p["plate_text"]
    )
    print(f"\n{'═'*60}")
    print(f"  SUMMARY")
    print(f"{'═'*60}")
    print(f"  Images processed  : {len(samples)}")
    print(f"  Total plates found: {total_plates}")
    print(f"  Plates with text  : {plates_with_text}")
    print(f"  OCR success rate  : {plates_with_text/max(total_plates,1)*100:.1f}%")
    print(f"{'═'*60}")
else:
    print("No test images found. Point to any .jpg manually:")
    print('  detect_and_read_plates(r"C:\\path\\to\\your\\image.jpg")')
