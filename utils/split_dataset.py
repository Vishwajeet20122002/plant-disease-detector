"""
Split a single folder-of-classes dataset into train/valid subsets.

Usage:
    python utils/split_dataset.py --source path/to/PlantVillage --dest data --split 0.8
"""

import os
import shutil
import random
import argparse


def split_dataset(source_dir, dest_dir, split_ratio=0.8, seed=42):
    random.seed(seed)
    classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]

    train_dir = os.path.join(dest_dir, "train")
    valid_dir = os.path.join(dest_dir, "valid")

    for cls in classes:
        cls_path = os.path.join(source_dir, cls)
        images = [f for f in os.listdir(cls_path) if os.path.isfile(os.path.join(cls_path, f))]
        random.shuffle(images)

        split_point = int(len(images) * split_ratio)
        train_images = images[:split_point]
        valid_images = images[split_point:]

        os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
        os.makedirs(os.path.join(valid_dir, cls), exist_ok=True)

        for img in train_images:
            shutil.copy2(os.path.join(cls_path, img), os.path.join(train_dir, cls, img))
        for img in valid_images:
            shutil.copy2(os.path.join(cls_path, img), os.path.join(valid_dir, cls, img))

        print(f"{cls}: {len(train_images)} train / {len(valid_images)} valid")

    print(f"\nDone. Data written to '{train_dir}' and '{valid_dir}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Folder containing one subfolder per class")
    parser.add_argument("--dest", default="data", help="Destination root (will create train/ and valid/)")
    parser.add_argument("--split", type=float, default=0.8, help="Fraction of images used for training")
    args = parser.parse_args()

    split_dataset(args.source, args.dest, args.split)
