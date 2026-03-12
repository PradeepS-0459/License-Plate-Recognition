# ─────────────────────────────────────────────────────────────────────────────
# FINE-TUNE YOLO FOR UK/GENERAL LICENSE PLATES
# Uses your existing Chinese-trained model as a starting point
# Downloads a plate dataset from Kaggle and fine-tunes for ~20 epochs
# ─────────────────────────────────────────────────────────────────────────────
#
# Usage:
#   python finetune_uk_plates.py
#
# Requirements:
#   pip install ultralytics opendatasets
# ─────────────────────────────────────────────────────────────────────────────

import os
import shutil
import glob
import xml.etree.ElementTree as ET
from pathlib import Path
from ultralytics import YOLO

# ═══════════════════════════════════════════════════════════════════════════
# SETTINGS
# ═══════════════════════════════════════════════════════════════════════════

BASE_DIR = Path(r"C:\Users\Pradeep S\Downloads\LSV-LP")
OLD_MODEL = BASE_DIR / "runs/detect/runs/detect/lsvlp_plate_detector/weights/best.pt"
KAGGLE_DIR = BASE_DIR / "car-plate-detection"    # Where Kaggle downloads to
DATASET_DIR = BASE_DIR / "uk_plate_dataset"      # YOLO-formatted dataset
EPOCHS = 20           # Fine-tuning needs fewer epochs
BATCH_SIZE = 8        # Lower to 4 if GPU memory error
IMG_SIZE = 640
DEVICE = 0            # 0 = GPU, 'cpu' = CPU

# ═══════════════════════════════════════════════════════════════════════════


def download_dataset():
    """Download license plate dataset from Kaggle."""
    print("=" * 60)
    print("  STEP 1: Downloading License Plate Dataset from Kaggle")
    print("=" * 60)

    if KAGGLE_DIR.exists() and any(KAGGLE_DIR.rglob("*.png")):
        print("✅ Dataset already downloaded! Skipping...\n")
        return

    try:
        import opendatasets as od
    except ImportError:
        print("📦 Installing opendatasets...")
        import subprocess
        subprocess.check_call(["pip", "install", "opendatasets"])
        import opendatasets as od

    print("\n📋 Downloading from Kaggle (433 images, ~50 MB)...")
    print("   You'll need your Kaggle credentials (one time only):")
    print("   1. Go to: https://www.kaggle.com/settings")
    print("   2. Scroll to 'API' section → Click 'Create New Token'")
    print("   3. It downloads kaggle.json — open it to find username & key\n")

    od.download(
        "https://www.kaggle.com/datasets/andrewmvd/car-plate-detection",
        data_dir=str(BASE_DIR)
    )
    print("✅ Dataset downloaded!\n")


def convert_to_yolo():
    """Convert XML annotations to YOLO format and organize into train/val splits."""
    print("=" * 60)
    print("  STEP 2: Converting to YOLO Format")
    print("=" * 60)

    if (DATASET_DIR / "data.yaml").exists():
        print("✅ Already converted! Skipping...\n")
        return

    # Find downloaded files
    images_dir = KAGGLE_DIR / "images"
    annots_dir = KAGGLE_DIR / "annotations"

    if not images_dir.exists():
        # Maybe different folder structure
        for d in KAGGLE_DIR.rglob("images"):
            images_dir = d
            break
    if not annots_dir.exists():
        for d in KAGGLE_DIR.rglob("annotations"):
            annots_dir = d
            break

    image_files = sorted(glob.glob(str(images_dir / "*.png")))
    if not image_files:
        image_files = sorted(glob.glob(str(images_dir / "*.jpg")))

    print(f"   Found {len(image_files)} images")
    print(f"   Images dir: {images_dir}")
    print(f"   Annotations dir: {annots_dir}")

    # Create YOLO directory structure
    for split in ["train", "val"]:
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Split: 80% train, 20% val
    import random
    random.seed(42)
    random.shuffle(image_files)
    split_idx = int(0.8 * len(image_files))
    train_imgs = image_files[:split_idx]
    val_imgs = image_files[split_idx:]

    converted = 0
    for split_name, img_list in [("train", train_imgs), ("val", val_imgs)]:
        for img_path in img_list:
            img_path = Path(img_path)
            img_name = img_path.stem

            # Find matching XML annotation
            xml_path = annots_dir / f"{img_name}.xml"
            if not xml_path.exists():
                continue

            # Parse XML annotation
            tree = ET.parse(xml_path)
            root = tree.getroot()

            img_w = int(root.find(".//size/width").text)
            img_h = int(root.find(".//size/height").text)

            yolo_lines = []
            for obj in root.findall("object"):
                bbox = obj.find("bndbox")
                xmin = int(bbox.find("xmin").text)
                ymin = int(bbox.find("ymin").text)
                xmax = int(bbox.find("xmax").text)
                ymax = int(bbox.find("ymax").text)

                # Convert to YOLO format: class x_center y_center width height (normalized)
                x_center = ((xmin + xmax) / 2) / img_w
                y_center = ((ymin + ymax) / 2) / img_h
                width = (xmax - xmin) / img_w
                height = (ymax - ymin) / img_h

                yolo_lines.append(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

            if yolo_lines:
                # Copy image
                dest_img = DATASET_DIR / "images" / split_name / img_path.name
                shutil.copy2(img_path, dest_img)

                # Write YOLO label file
                label_path = DATASET_DIR / "labels" / split_name / f"{img_name}.txt"
                label_path.write_text("\n".join(yolo_lines))
                converted += 1

    # Create data.yaml
    data_yaml = DATASET_DIR / "data.yaml"
    data_yaml.write_text(
        f"path: {DATASET_DIR}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: 1\n"
        f"names: ['license_plate']\n"
    )

    print(f"   ✅ Converted {converted} images to YOLO format")
    print(f"   Train: {len(train_imgs)} | Val: {len(val_imgs)}")
    print(f"   data.yaml saved to: {data_yaml}\n")


def finetune():
    """Fine-tune the existing Chinese plate model on the new dataset."""
    print("=" * 60)
    print("  STEP 3: Fine-Tuning YOLO Model")
    print("=" * 60)

    # Verify old model exists
    assert OLD_MODEL.exists(), f"❌ Old model not found at: {OLD_MODEL}"
    print(f"📦 Loading base model: {OLD_MODEL}")
    print(f"   This model was trained on Chinese plates (LSV-LP)")
    print(f"   We'll teach it UK/general plates on top of that!\n")

    # Load existing model
    model = YOLO(str(OLD_MODEL))

    # Find data.yaml
    data_yaml = DATASET_DIR / "data.yaml"
    assert data_yaml.exists(), f"❌ data.yaml not found at: {data_yaml}"

    # Fine-tune
    print(f"🚀 Starting fine-tuning for {EPOCHS} epochs...")
    print(f"   Batch size: {BATCH_SIZE}")
    print(f"   Image size: {IMG_SIZE}")
    print(f"   Device: {'GPU' if DEVICE == 0 else 'CPU'}\n")

    results = model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        project=str(BASE_DIR / "runs/detect"),
        name="uk_plate_finetuned",
        exist_ok=True,
        lr0=0.001,          # Lower learning rate for fine-tuning
        lrf=0.01,           # Final learning rate factor
        warmup_epochs=2,    # Short warmup since model is already trained
        patience=10,        # Early stopping if no improvement
        verbose=True,
    )

    # New model path
    new_model = BASE_DIR / "runs/detect/uk_plate_finetuned/weights/best.pt"
    print(f"\n✅ Fine-tuning complete!")
    print(f"📍 New model saved at: {new_model}")

    return new_model


def cleanup_old_model(new_model_path):
    """Delete the old model and downloaded raw files to save space."""
    print("\n" + "=" * 60)
    print("  STEP 4: Cleanup")
    print("=" * 60)

    # Delete old Chinese-only model runs
    old_runs_dir = BASE_DIR / "runs/detect/runs"
    if old_runs_dir.exists():
        old_size = sum(f.stat().st_size for f in old_runs_dir.rglob("*") if f.is_file())
        print(f"🗑️ Deleting old model: {old_runs_dir}")
        print(f"   Freeing up: {old_size / 1e6:.1f} MB")
        shutil.rmtree(old_runs_dir)

    # Delete raw Kaggle download (we already converted it)
    if KAGGLE_DIR.exists():
        raw_size = sum(f.stat().st_size for f in KAGGLE_DIR.rglob("*") if f.is_file())
        print(f"🗑️ Deleting raw Kaggle download: {KAGGLE_DIR}")
        print(f"   Freeing up: {raw_size / 1e6:.1f} MB")
        shutil.rmtree(KAGGLE_DIR)

    print("✅ Cleanup done!")
    print(f"\n🎉 Your new fine-tuned model is at:")
    print(f"   {new_model_path}")


# ═══════════════════════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "═" * 60)
    print("  YOLO FINE-TUNING: Chinese Plates → + UK/General Plates")
    print("═" * 60 + "\n")

    # Step 1: Download dataset from Kaggle
    download_dataset()

    # Step 2: Convert XML annotations to YOLO format
    convert_to_yolo()

    # Step 3: Fine-tune
    new_model = finetune()

    # Step 4: Cleanup old model + raw files
    cleanup_old_model(new_model)

    print("\n" + "═" * 60)
    print("  ALL DONE! 🎉")
    print("═" * 60)
    print("  Next steps:")
    print(f"  1. Your new model: {new_model}")
    print("  2. Update BEST_PT in detect_plate_video.py")
    print("  3. Change PaddleOCR lang from 'ch' to 'en'")
    print("  4. Run: python detect_plate_video.py")
    print("═" * 60 + "\n")
