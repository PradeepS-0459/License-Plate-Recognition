
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import easyocr
import time
import csv
import re

BEST_PT = Path("runs/detect/uk_plate_finetuned/weights/best.pt")
assert BEST_PT.exists(), f"best.pt not found at {BEST_PT}"
detector = YOLO(str(BEST_PT))

print("Loading EasyOCR...")
reader = easyocr.Reader(['en'], gpu=True)
print("✅ Both models loaded!\n")

CAPTURE_CONFIDENCE = 0.70
ID_MIN_CONFIDENCE  = 0.65   # minimum confidence to assign a #ID


# ═════════════════════════════════════════════════════════════════════════════
# FUZZY HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def normalize(text):
    return text.replace(" ", "").upper()

def levenshtein(s1, s2):
    if len(s1) < len(s2):
        return levenshtein(s2, s1)
    if not s2:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j] + (c1 != c2), curr[j] + 1, prev[j + 1] + 1))
        prev = curr
    return prev[-1]

def fuzzy_match_plate(new_text, registry, max_edit_dist=2):
    new_norm  = normalize(new_text)
    best_key  = None
    best_dist = max_edit_dist + 1
    for key, entry in registry.items():
        existing_norm = normalize(entry["plate_text"])
        len_diff = abs(len(new_norm) - len(existing_norm))
        if len_diff > 2:
            continue
        max_len = max(len(new_norm), len(existing_norm))
        if max_len == 0:
            continue
        if 1 - (len_diff / max_len) < 0.6:
            continue
        dist = levenshtein(new_norm, existing_norm)
        if dist <= max_edit_dist and dist < best_dist:
            best_dist = dist
            best_key  = key
    return best_key

box_tracks     = []
box_id_counter = [0]
IOU_THRESHOLD  = 0.35
TRACK_TIMEOUT  = 30

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0]);  yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]);  yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return inter / float(areaA + areaB - inter)

def get_or_create_box_id(bbox, plate_text, frame_idx):
    global box_tracks
    box_tracks = [t for t in box_tracks
                  if frame_idx - t["last_frame"] <= TRACK_TIMEOUT]

    best_score = 0;  best_track = None
    for t in box_tracks:
        s = iou(bbox, t["bbox"])
        if s > best_score:
            best_score = s;  best_track = t

    if best_track and best_score >= IOU_THRESHOLD:
        best_track["bbox"]       = bbox
        best_track["last_frame"] = frame_idx
        if plate_text:
            best_track["plate_text"] = plate_text
        return best_track["box_id"]
    else:
        box_id_counter[0] += 1
        new_id = box_id_counter[0]
        box_tracks.append({
            "box_id":     new_id,
            "bbox":       bbox,
            "plate_text": plate_text,
            "last_frame": frame_idx
        })
        return new_id


# ═════════════════════════════════════════════════════════════════════════════
# PLATE REGISTRY — only high-confidence plates (≥ 0.70) logged here
# ═════════════════════════════════════════════════════════════════════════════

plate_registry = {}

def register_plate(plate_text, confidence, box_id, frame_idx):
    new_norm = normalize(plate_text)

    # Exact match
    if new_norm in plate_registry:
        entry = plate_registry[new_norm]
        entry["hits"] += 1
        if confidence > entry["confidence"]:
            old_key = normalize(entry["plate_text"])
            entry.update({"confidence": confidence, "plate_text": plate_text,
                          "frame": frame_idx, "box_id": box_id})
            new_key = normalize(plate_text)
            if new_key != old_key:
                plate_registry[new_key] = plate_registry.pop(old_key)
            return False, True
        return False, False

    # Fuzzy match
    fuzzy_key = fuzzy_match_plate(plate_text, plate_registry)
    if fuzzy_key is not None:
        entry = plate_registry[fuzzy_key]
        entry["hits"] += 1
        if confidence > entry["confidence"]:
            entry.update({"confidence": confidence, "plate_text": plate_text,
                          "frame": frame_idx, "box_id": box_id})
            new_key = normalize(plate_text)
            plate_registry[new_key] = plate_registry.pop(fuzzy_key)
            return False, True
        return False, False

    # New plate
    plate_registry[new_norm] = {
        "box_id":     box_id,
        "plate_text": plate_text,
        "confidence": confidence,
        "frame":      frame_idx,
        "hits":       1
    }
    return True, False

def get_hud_log():
    return sorted(plate_registry.values(), key=lambda x: x["box_id"])


# ═════════════════════════════════════════════════════════════════════════════
# HUD PANEL — top-right corner, shows only captured plates (≥ 0.70)
# ═════════════════════════════════════════════════════════════════════════════

def draw_hud_panel(frame, max_entries=8):
    h, w = frame.shape[:2]
    sf   = max(w, h) / 1280

    panel_w  = int(380 * sf);  row_h    = int(32  * sf)
    header_h = int(38  * sf);  padding  = int(10  * sf)
    fs       = 0.55 * sf;      th       = max(1, int(1.5 * sf))

    log     = get_hud_log()
    entries = log[-max_entries:]
    panel_h = header_h + int(22 * sf) + len(entries) * row_h + padding

    xs = w - panel_w - int(15 * sf)
    ys = int(15 * sf)

    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (xs, ys), (xs+panel_w, ys+panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Border
    cv2.rectangle(frame, (xs, ys), (xs+panel_w, ys+panel_h),
                  (0, 215, 255), max(1, int(sf)))

    # Header
    cv2.rectangle(frame, (xs, ys), (xs+panel_w, ys+header_h), (0, 140, 180), -1)
    cv2.putText(frame, f"CAPTURED PLATES  [{len(plate_registry)}]",
                (xs+padding, ys+header_h-int(10*sf)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th)

    # Column headers
    col_y = ys + header_h + int(15*sf)
    for lbl, xo in [("#ID", 0), ("PLATE", int(55*sf)),
                    ("HITS", int(200*sf)), ("CONF", int(295*sf))]:
        cv2.putText(frame, lbl, (xs+padding+xo, col_y),
                    cv2.FONT_HERSHEY_SIMPLEX, fs*0.8, (180, 180, 180), th)
    cv2.line(frame,
             (xs+1,         ys+header_h+int(20*sf)),
             (xs+panel_w-1, ys+header_h+int(20*sf)),
             (80, 80, 80), 1)

    col_off = int(22 * sf)
    for i, entry in enumerate(entries):
        ry  = ys + header_h + col_off + i * row_h
        cv2.rectangle(frame, (xs+1, ry), (xs+panel_w-1, ry+row_h),
                      (30, 30, 30) if i % 2 == 0 else (45, 45, 45), -1)

        conf = entry["confidence"]
        hits = entry.get("hits", 1)
        ty   = ry + row_h - int(9*sf)
        bc   = (0, 200, 80) if conf >= 0.85 else (0, 215, 255)

        # #ID (gold)
        cv2.putText(frame, f"#{entry['box_id']}",
                    (xs+padding, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 200, 0), th)
        # Plate text (white)
        cv2.putText(frame, entry["plate_text"][:12],
                    (xs+padding+int(55*sf), ty),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th)
        # Hit count (cyan)
        cv2.putText(frame, f"x{hits}",
                    (xs+padding+int(200*sf), ty),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 230, 230), th)
        # Confidence (yellow/green)
        ct = f"{conf:.2f}"
        (ctw, _), _ = cv2.getTextSize(ct, cv2.FONT_HERSHEY_SIMPLEX, fs*0.9, th)
        cv2.putText(frame, ct, (xs+panel_w-ctw-int(14*sf), ty),
                    cv2.FONT_HERSHEY_SIMPLEX, fs*0.9, bc, th)

    return frame


# ═════════════════════════════════════════════════════════════════════════════
# PROCESS FRAME
# ═════════════════════════════════════════════════════════════════════════════

def process_frame(frame, conf_threshold=0.25, capture_confidence=0.70, frame_idx=0):
    h, w      = frame.shape[:2]
    annotated = frame.copy()
    sf        = max(w, h) / 1280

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
            if i == j or not keep[j]: continue
            if (iou(raw[i][:4], raw[j][:4]) > IOU_THRESHOLD
                    and raw[i][4] < raw[j][4]):
                keep[i] = False; break

    plates = [];  captured_plates = []

    for idx, (x1, y1, x2, y2, confidence) in enumerate(raw):
        if not keep[idx]: continue

        # OCR the plate crop
        pad  = 5
        crop = frame[max(0,y1-pad):min(h,y2+pad),
                     max(0,x1-pad):min(w,x2+pad)]
        plate_text = ""
        try:
            # Preprocess: Grayscale → Bilateral Filter → Binarize
            gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray_crop = cv2.bilateralFilter(gray_crop, 11, 17, 17)
            gray_crop = cv2.adaptiveThreshold(
                gray_crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )
            ocr_res = reader.readtext(gray_crop)
            if ocr_res:
                ocr_res.sort(key=lambda x: x[0][0][0])
                plate_text = " ".join([t for (_, t, _) in ocr_res])
                # Clean: uppercase + remove special symbols (keep A-Z, 0-9, space)
                plate_text = plate_text.upper()
                plate_text = re.sub(r'[^A-Z0-9 ]', '', plate_text)
                plate_text = re.sub(r' +', ' ', plate_text).strip()

                # ── UK plate format enforcement: AA99 AAA ────────────────
                raw = plate_text.replace(" ", "")
                if len(raw) == 7:
                    # Fix common OCR misreads based on position
                    # Positions 0,1 = LETTERS | 2,3 = DIGITS | 4,5,6 = LETTERS
                    digit_to_letter = {'0':'O','1':'I','5':'S','8':'B','2':'Z','6':'G'}
                    letter_to_digit = {'O':'0','I':'1','S':'5','B':'8','Z':'2','G':'6','D':'0','Q':'0'}

                    corrected = list(raw)
                    # Positions 0,1 must be letters
                    for i in [0, 1]:
                        if corrected[i].isdigit():
                            corrected[i] = digit_to_letter.get(corrected[i], corrected[i])
                    # Positions 2,3 must be digits
                    for i in [2, 3]:
                        if corrected[i].isalpha():
                            corrected[i] = letter_to_digit.get(corrected[i], corrected[i])
                    # Positions 4,5,6 must be letters
                    for i in [4, 5, 6]:
                        if corrected[i].isdigit():
                            corrected[i] = digit_to_letter.get(corrected[i], corrected[i])

                    plate_text = "".join(corrected[:4]) + " " + "".join(corrected[4:])

                # ── STRICT VALIDATION: only accept AA99 AAA format ────
                # Must be exactly: 2 letters + 2 digits + space + 3 letters
                if not re.match(r'^[A-Z]{2}[0-9]{2} [A-Z]{3}$', plate_text):
                    plate_text = ""  # Reject — doesn't match UK format
        except Exception:
            plate_text = ""

        # ── Assign #ID only if confidence >= 0.65 ────────────────────
        box_id = None
        if confidence >= ID_MIN_CONFIDENCE:
            box_id = get_or_create_box_id(
                [x1, y1, x2, y2], plate_text.strip(), frame_idx
            )

        # ── Log to registry if confidence >= 0.70 ────────────────────
        is_new = was_updated = False
        if confidence >= capture_confidence and plate_text.strip() and box_id is not None:
            is_new, was_updated = register_plate(
                plate_text.strip(), confidence, box_id, frame_idx
            )
            captured_plates.append({
                "plate_text":  plate_text.strip(),
                "confidence":  confidence,
                "box_id":      box_id,
                "is_new":      is_new,
                "was_updated": was_updated
            })

        plates.append({
            "bbox": [x1,y1,x2,y2], "confidence": confidence,
            "plate_text": plate_text.strip(), "box_id": box_id,
            "captured": confidence >= capture_confidence
        })

        box_th = max(2, int(2*sf))
        fs_box = 0.6 * sf
        txt_th = max(1, int(1.5*sf))
        box_col = (0, 215, 255) if confidence >= capture_confidence else (0, 255, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_col, box_th)
        label = plate_text.strip() if plate_text.strip() else "Plate"
        mark  = " ✓" if confidence >= capture_confidence else ""
        lstr  = f"{label} ({confidence:.2f}){mark}"

        (tw, tht), _ = cv2.getTextSize(lstr, cv2.FONT_HERSHEY_SIMPLEX, fs_box, txt_th)
        gap = int(4 * sf);  ly = y1 - gap;  lx = x1;  pb = int(6 * sf)

        # Flip label inside box if too close to top of frame
        if ly - tht - pb < 0:
            ly = y1 + tht + pb + gap

        cv2.rectangle(annotated,
                      (lx, ly-tht-pb),
                      (lx+tw+pb*2, ly+int(2*sf)),
                      (0, 0, 0), -1)
        cv2.putText(annotated, lstr, (lx+pb, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, fs_box, box_col, txt_th)

        # ── #ID badge BELOW the box — only if box_id assigned ────────
        if box_id is not None:
            id_str = f"#{box_id}"
            id_fs  = fs_box;  id_th = max(1, txt_th)
            (idtw, idth), _ = cv2.getTextSize(id_str, cv2.FONT_HERSHEY_SIMPLEX, id_fs, id_th)

            ip       = int(5 * sf)
            id_x     = x1 + ((x2 - x1) - idtw) // 2   # centred under box
            id_y_top = y2 + int(4 * sf)
            id_y_txt = id_y_top + idth + ip

            # Blue badge for captured (≥0.70), grey for mid-range (0.65–0.69)
            badge_bg = (0, 140, 200) if confidence >= capture_confidence else (60, 60, 60)
            cv2.rectangle(annotated,
                          (id_x-ip,      id_y_top),
                          (id_x+idtw+ip, id_y_top+idth+ip*2),
                          badge_bg, -1)
            cv2.putText(annotated, id_str, (id_x, id_y_txt),
                        cv2.FONT_HERSHEY_SIMPLEX, id_fs, (255, 255, 255), id_th)

    return annotated, plates, captured_plates


# ═════════════════════════════════════════════════════════════════════════════
# MAIN: VIDEO PROCESSING
# ═════════════════════════════════════════════════════════════════════════════

def process_video(input_path, output_path=None, conf_threshold=0.25,
                  capture_confidence=0.70, skip_frames=0, show=True, save_csv=True):

    # Reset all state for a fresh run
    plate_registry.clear()
    box_tracks.clear()
    box_id_counter[0] = 0

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f" Cannot open video: {input_path}"); return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f" Video : {input_path}")
    print(f"   Res       : {width}x{height}  |  FPS: {fps:.1f}  |  Frames: {total_frames}")
    print(f"   Duration  : {total_frames/fps:.1f}s  |  Skip: every {skip_frames+1} frame(s)")
    print(f"   #ID from  : conf >= {ID_MIN_CONFIDENCE}")
    print(f"   Capture   : conf >= {capture_confidence}  |  Fuzzy edit dist: 2\n")

    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        print(f" Saving to: {output_path}\n")

    csv_file = csv_obj = None
    if save_csv:
        csv_path = Path(input_path).stem + "_captured_plates.csv"
        csv_file = open(csv_path, "w", newline="")
        csv_obj  = csv.writer(csv_file)
        csv_obj.writerow(["Timestamp(s)", "Frame", "#ID",
                          "Plate Text", "Confidence", "Event"])
        print(f" CSV: {csv_path}\n")

    frame_idx = total_det = total_cap = 0
    start_time = time.time();  last_annotated = None

    while True:
        ret, frame = cap.read()
        if not ret: break

        if frame_idx % (skip_frames+1) == 0:
            annotated, plates, captured = process_frame(
                frame, conf_threshold, capture_confidence, frame_idx)
            last_annotated  = annotated
            total_det      += len(plates)
            total_cap      += len(captured)
            ts              = frame_idx / fps

            for cp in captured:
                event = "NEW" if cp["is_new"] else ("UPDATED" if cp["was_updated"] else "")
                if event:
                    tag = "🟡 NEW    " if event == "NEW" else "🔄 UPDATED"
                    print(f"\n  {tag} #{cp['box_id']} → '{cp['plate_text']}' "
                          f"(conf: {cp['confidence']:.2f})")
                if csv_obj and event:
                    csv_obj.writerow([f"{ts:.2f}", frame_idx, f"#{cp['box_id']}",
                                      cp["plate_text"], f"{cp['confidence']:.4f}", event])

            elapsed  = time.time() - start_time
            progress = (frame_idx+1) / total_frames * 100
            print(f"\r  Frame {frame_idx+1}/{total_frames} ({progress:.0f}%)"
                  f" | Detected: {total_det}"
                  f" | Unique: {len(plate_registry)}"
                  f" | Elapsed: {elapsed:.1f}s", end="", flush=True)
        else:
            annotated = last_annotated if last_annotated is not None else frame

        annotated = draw_hud_panel(annotated, max_entries=8)

        if writer: writer.write(annotated)
        if show:
            disp = annotated
            if width > 1280:
                sc = 1280/width
                disp = cv2.resize(annotated, (1280, int(height*sc)))
            cv2.imshow("License Plate Detection", disp)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n\n⚠️  Stopped by user"); break

        frame_idx += 1

    cap.release()
    if writer:    writer.release()
    if csv_file:  csv_file.close()
    if show:      cv2.destroyAllWindows()

    elapsed   = time.time() - start_time
    final_log = get_hud_log()

    print(f"\n\n{'═'*65}")
    print(f"  VIDEO PROCESSING SUMMARY")
    print(f"{'═'*65}")
    print(f"  Frames    : {frame_idx}  |  Detections: {total_det}"
          f"  |  Unique captured: {len(plate_registry)}")
    print(f"  Time      : {elapsed:.1f}s  |  Avg FPS: {frame_idx/elapsed:.1f}")
    print(f"{'═'*65}")
    print(f"\n  {'#ID':<7}{'Plate':<18}{'Hits':<8}{'Best Conf':<12}{'Frame'}")
    print(f"  {'─'*52}")
    for e in final_log:
        print(f"  #{e['box_id']:<6}{e['plate_text']:<18}"
              f"x{e.get('hits',1):<7}{e['confidence']:.4f}   @ frame {e['frame']}")
    if output_path: print(f"\n  💾 {output_path}")
    if save_csv:    print(f"  📋 {csv_path}")
    print()
    return final_log


# ═════════════════════════════════════════════════════════════════════════════
# RUN
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    INPUT_VIDEO  = r"C:\Users\Pradeep S\Downloads\LSV-LP\Traffic Control CCTV.mp4"
    OUTPUT_VIDEO = r"C:\Users\Pradeep S\Downloads\LSV-LP\output_result.mp4"

    CONF_THRESHOLD     = 0.25   # minimum for YOLO to draw a box at all
    CAPTURE_CONFIDENCE = 0.65   # minimum to log plate to HUD + CSV
    SKIP_FRAMES        = 3      # process every 3rd frame
    SHOW_PREVIEW       = False
    SAVE_CSV           = True

    process_video(
        input_path=INPUT_VIDEO,
        output_path=OUTPUT_VIDEO,
        conf_threshold=CONF_THRESHOLD,
        capture_confidence=CAPTURE_CONFIDENCE,
        skip_frames=SKIP_FRAMES,
        show=SHOW_PREVIEW,
        save_csv=SAVE_CSV,
    )