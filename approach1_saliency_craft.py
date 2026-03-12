# ═══════════════════════════════════════════════════════════════════════════════
#  APPROACH 1: Video Saliency + CRAFT Text Detection + OCR
# ═══════════════════════════════════════════════════════════════════════════════
#
#  EasyOCR uses CRAFT internally as its text detector!
#  So we use EasyOCR for BOTH detection (CRAFT) and recognition (OCR).
#  No extra packages needed.
#
#  Pipeline:
#    Video Frame → Saliency Map → Salient ROIs → CRAFT/EasyOCR Detect+Read → Output
# ═══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# CELL 1: Imports (no extra installs needed!)
# ─────────────────────────────────────────────────────────────────────────────
import cv2
import numpy as np
import random
from pathlib import Path
import easyocr
import matplotlib.pyplot as plt
import matplotlib.patches as patches

print("✅ All imports successful!")

# ─────────────────────────────────────────────────────────────────────────────
# CELL 2: Initialize EasyOCR (uses CRAFT internally for detection)
# ─────────────────────────────────────────────────────────────────────────────

# EasyOCR uses CRAFT as its text detection backbone internally.
# So calling reader.readtext() = CRAFT detection + OCR recognition in one step.
reader = easyocr.Reader(['ch_sim', 'en'], gpu=True)
print("✅ EasyOCR loaded (CRAFT detector + Chinese/English OCR)")


# ─────────────────────────────────────────────────────────────────────────────
# CELL 3: Saliency Function (manual Spectral Residual — works on any OpenCV)
# ─────────────────────────────────────────────────────────────────────────────

def compute_saliency_spectral_residual(image):
    """
    Spectral Residual Saliency (Hou & Zhang, CVPR 2007).
    Finds visually prominent regions using frequency analysis.
    Works on ANY OpenCV version — no contrib needed.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (64, 64)).astype(np.float64)

    # FFT → Log Amplitude → Spectral Residual
    fft = np.fft.fft2(small)
    amplitude = np.abs(fft)
    phase = np.angle(fft)

    log_amp = np.log(amplitude + 1e-10)
    avg_kernel = np.ones((3, 3)) / 9.0
    avg_log_amp = cv2.filter2D(log_amp, -1, avg_kernel)
    spectral_residual = log_amp - avg_log_amp

    # Reconstruct saliency map
    saliency_fft = np.exp(spectral_residual) * np.exp(1j * phase)
    saliency_small = np.abs(np.fft.ifft2(saliency_fft)) ** 2

    h, w = image.shape[:2]
    saliency_map = cv2.resize(saliency_small, (w, h))
    saliency_map = cv2.GaussianBlur(saliency_map, (9, 9), 2.5)
    saliency_map = (saliency_map - saliency_map.min()) / (saliency_map.max() - saliency_map.min() + 1e-10)
    saliency_map = (saliency_map * 255).astype(np.uint8)

    return saliency_map


def get_saliency_regions(image, min_area=500):
    """
    STEP 1: Generate saliency map and extract salient ROIs.
    """
    saliency_map = compute_saliency_spectral_residual(image)

    _, thresh = cv2.threshold(saliency_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    dilated = cv2.dilate(thresh, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rois = []
    for cnt in contours:
        if cv2.contourArea(cnt) > min_area:
            x, y, w, h = cv2.boundingRect(cnt)
            rois.append((x, y, w, h))

    return saliency_map, rois


# ─────────────────────────────────────────────────────────────────────────────
# CELL 4: CRAFT Detection + OCR via EasyOCR
# ─────────────────────────────────────────────────────────────────────────────

def detect_text_in_roi(image, roi, reader):
    """
    STEP 2 & 3: Run CRAFT detection + OCR on a salient region.

    EasyOCR uses CRAFT internally, so reader.readtext() does:
      CRAFT text detection → character recognition → returns text + boxes
    """
    x, y, w, h = roi
    crop = image[y:y+h, x:x+w]

    if crop.size == 0:
        return []

    # EasyOCR: CRAFT detects text regions, then OCR reads them
    results = reader.readtext(crop, detail=1)

    plates = []
    for (bbox_points, text, confidence) in results:
        # bbox_points = [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] relative to crop
        pts = np.array(bbox_points).astype(int)
        bx1 = int(pts[:, 0].min()) + x
        by1 = int(pts[:, 1].min()) + y
        bx2 = int(pts[:, 0].max()) + x
        by2 = int(pts[:, 1].max()) + y

        bw = bx2 - bx1
        bh = by2 - by1

        if bh == 0:
            continue

        aspect = bw / bh

        # Filter for license plate shape (wider than tall)
        if 1.5 < aspect < 7.0 and bw > 30 and bh > 8:
            plates.append({
                "bbox": [bx1, by1, bx2, by2],
                "plate_text": text.strip(),
                "confidence": confidence
            })

    return plates


# ─────────────────────────────────────────────────────────────────────────────
# CELL 5: Full Approach 1 Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def approach1_pipeline(image_path, show=True):
    """
    FULL APPROACH 1 PIPELINE:
      Frame → Saliency → Salient ROIs → CRAFT+OCR (EasyOCR) → Annotated Output
    """
    image_path = Path(image_path)
    img = cv2.imread(str(image_path))

    if img is None:
        print(f"❌ Could not read: {image_path}")
        return []

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    # ── STEP 1: Saliency ────────────────────────────────────────────────────
    saliency_map, rois = get_saliency_regions(img)

    if not rois:
        rois = [(0, 0, w, h)]  # Fallback: use whole image

    # ── STEP 2 & 3: CRAFT + OCR on each salient region ─────────────────────
    all_plates = []
    for roi in rois:
        plates = detect_text_in_roi(img, roi, reader)
        all_plates.extend(plates)

    # ── DISPLAY ──────────────────────────────────────────────────────────────
    if show:
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))

        # (a) Original
        axes[0].imshow(img_rgb)
        axes[0].set_title("Original Frame", fontsize=11)
        axes[0].axis("off")

        # (b) Saliency map with ROIs
        axes[1].imshow(saliency_map, cmap='hot')
        for (rx, ry, rw, rh) in rois:
            rect = patches.Rectangle((rx, ry), rw, rh,
                linewidth=2, edgecolor='cyan', facecolor='none', linestyle='--')
            axes[1].add_patch(rect)
        axes[1].set_title(f"Saliency Map ({len(rois)} ROIs)", fontsize=11)
        axes[1].axis("off")

        # (c) Final result with plate text above vehicle
        axes[2].imshow(img_rgb)
        for p in all_plates:
            x1, y1, x2, y2 = p["bbox"]
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                linewidth=2, edgecolor='lime', facecolor='none')
            axes[2].add_patch(rect)

            label = p["plate_text"] if p["plate_text"] else "Detected"
            axes[2].text(x1, y1 - 8, f'{label} ({p["confidence"]:.2f})',
                color='lime', fontsize=12, fontweight='bold',
                bbox=dict(facecolor='black', alpha=0.8, pad=2, edgecolor='lime'))

        axes[2].set_title(f"Result: {len(all_plates)} plate(s)", fontsize=11)
        axes[2].axis("off")

        plt.suptitle(f"Approach 1: Saliency + CRAFT + OCR  |  {image_path.name}", fontsize=13)
        plt.tight_layout()
        plt.show()

    # ── Print ────────────────────────────────────────────────────────────────
    print(f"\n📸 {image_path.name}: {len(all_plates)} plate(s) detected")
    for i, p in enumerate(all_plates):
        print(f"   [{i+1}] Text: {p['plate_text'] or '(unreadable)'}  |  Conf: {p['confidence']:.2f}  |  Box: {p['bbox']}")

    return all_plates


# ─────────────────────────────────────────────────────────────────────────────
# CELL 6: Run on test images
# ─────────────────────────────────────────────────────────────────────────────

OUTPUT_PATH = Path(r"C:\Users\Pradeep S\Downloads\yolo_dataset")
test_images = list((OUTPUT_PATH / "images" / "test").glob("*.jpg"))

NUM_IMAGES = 10  # Change to None for ALL

if test_images:
    if NUM_IMAGES is None:
        samples = test_images
    else:
        samples = random.sample(test_images, min(NUM_IMAGES, len(test_images)))

    print(f"🚀 Running Approach 1 on {len(samples)} images...\n")

    all_results = []
    for i, img_path in enumerate(samples):
        print(f"\n{'─'*60}")
        print(f"  Image {i+1}/{len(samples)}: {img_path.name}")
        print(f"{'─'*60}")
        result = approach1_pipeline(img_path, show=True)
        all_results.append({"image": img_path.name, "plates": result})

    # ── Summary ──
    total_plates = sum(len(r["plates"]) for r in all_results)
    plates_with_text = sum(1 for r in all_results for p in r["plates"] if p["plate_text"])

    print(f"\n{'═'*60}")
    print(f"  APPROACH 1 SUMMARY")
    print(f"{'═'*60}")
    print(f"  Images processed  : {len(samples)}")
    print(f"  Total plates found: {total_plates}")
    print(f"  Plates with text  : {plates_with_text}")
    print(f"  OCR success rate  : {plates_with_text/max(total_plates,1)*100:.1f}%")
    print(f"{'═'*60}")
else:
    print("No test images found.")
    print('  approach1_pipeline(r"C:\\path\\to\\image.jpg")')
