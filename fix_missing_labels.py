import os
from pathlib import Path
from tqdm import tqdm

# ======================================
# MODIFY ONLY IF YOU CHANGE STRUCTURE
# ======================================

PROJECT_ROOT = Path(r"C:\Users\Dr-ShalluSharma\Desktop\BDDK_project")

TRAIN_IMAGES = PROJECT_ROOT / "dataset" / "images" / "train"
VAL_IMAGES   = PROJECT_ROOT / "dataset" / "images" / "val"

TRAIN_LABELS = PROJECT_ROOT / "dataset" / "labels_yolo" / "train"
VAL_LABELS   = PROJECT_ROOT / "dataset" / "labels_yolo" / "val"

# ======================================
# FUNCTION TO FIX A SPLIT
# ======================================

def fix_split(images_dir, labels_dir, split_name):

    print(f"\nChecking {split_name} split...")

    images = list(images_dir.glob("*.jpg"))
    created_count = 0

    for img_path in tqdm(images):
        label_name = img_path.stem + ".txt"
        label_path = labels_dir / label_name

        if not label_path.exists():
            # Create empty label file
            label_path.touch()
            created_count += 1

    print(f"{split_name} → Created {created_count} missing label files")
    print(f"{split_name} → Total images: {len(images)}")
    print(f"{split_name} → Total labels now: {len(list(labels_dir.glob('*.txt')))}")


# ======================================
# RUN
# ======================================

if __name__ == "__main__":

    # Ensure label directories exist
    TRAIN_LABELS.mkdir(parents=True, exist_ok=True)
    VAL_LABELS.mkdir(parents=True, exist_ok=True)

    fix_split(TRAIN_IMAGES, TRAIN_LABELS, "TRAIN")
    fix_split(VAL_IMAGES, VAL_LABELS, "VAL")

    print("\nDone. Dataset is now YOLO-compliant.")