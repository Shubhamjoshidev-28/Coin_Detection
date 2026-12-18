import os
import random
import shutil
from pathlib import Path

# Paths (adjust if your extracted folder has a different name)
source_dir = Path("E:/coin_Yolo/exported_data")
output_dir = Path("E:/coin_Yolo/dataset")
train_ratio = 0.8  # 80% train, 20% val

# Create destination folders
for split in ["train", "val"]:
    (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

# Gather all images and shuffle them reproducibly
image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
images = [
    f for f in (source_dir / "images").iterdir()
    if f.suffix.lower() in image_extensions
]

random.seed(42)
random.shuffle(images)

# Calculate split index (ensures at least 1 validation image if dataset is tiny)
split_idx = int(len(images) * train_ratio)
if split_idx == len(images) and len(images) > 1:
    split_idx -= 1

splits = {
    "train": images[:split_idx],
    "val": images[split_idx:]
}

# Copy images and matching labels
for split, files in splits.items():
    for img_path in files:
        shutil.copy(img_path, output_dir / "images" / split / img_path.name)
        
        label_path = source_dir / "labels" / f"{img_path.stem}.txt"
        if label_path.exists():
            shutil.copy(label_path, output_dir / "labels" / split / label_path.name)

print(f"Done! Split {len(splits['train'])} train and {len(splits['val'])} val images into {output_dir}")
