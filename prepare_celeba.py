"""
Prepare CelebA dataset from Kaggle archive.zip for torchvision compatibility.

Usage:
    python prepare_celeba.py
    python prepare_celeba.py --zip data/celeba/archive.zip
"""

import zipfile
import os
import csv
import argparse
from pathlib import Path

def convert_partition(src_csv: str, dst_txt: str):
    """list_eval_partition.csv -> list_eval_partition.txt (space-separated, no header)"""
    with open(src_csv, newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    with open(dst_txt, 'w') as f:
        for row in rows:
            f.write(f"{row['image_id']} {row['partition']}\n")
    print(f"  Converted partition: {len(rows)} rows")

def convert_attr(src_csv: str, dst_txt: str):
    """list_attr_celeba.csv -> list_attr_celeba.txt (torchvision format)"""
    with open(src_csv, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    attr_names = header[1:]  
    with open(dst_txt, 'w') as f:
        f.write(f"{len(rows)}\n")
        f.write(" ".join(attr_names) + "\n")
        for row in rows:
            f.write(" ".join(row) + "\n")
    print(f"  Converted attrs: {len(rows)} rows, {len(attr_names)} attributes")

def convert_bbox(src_csv: str, dst_txt: str):
    """list_bbox_celeba.csv -> list_bbox_celeba.txt"""
    with open(src_csv, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    with open(dst_txt, 'w') as f:
        f.write(f"{len(rows)}\n")
        f.write(" ".join(header) + "\n")
        for row in rows:
            f.write(" ".join(row) + "\n")
    print(f"  Converted bbox: {len(rows)} rows")

def convert_landmarks(src_csv: str, dst_txt: str):
    """list_landmarks_align_celeba.csv -> list_landmarks_align_celeba.txt"""
    with open(src_csv, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    landmark_names = header[1:]
    with open(dst_txt, 'w') as f:
        f.write(f"{len(rows)}\n")
        f.write(" ".join(landmark_names) + "\n")
        for row in rows:
            f.write(" ".join(row) + "\n")
    print(f"  Converted landmarks: {len(rows)} rows")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--zip', default='data/celeba/archive.zip')
    args = parser.parse_args()

    zip_path = Path(args.zip)
    celeba_dir = Path('data/celeba')
    celeba_dir.mkdir(parents=True, exist_ok=True)

    print(f"Source zip: {zip_path}")
    print(f"Target dir: {celeba_dir.resolve()}")
    print()

    csv_files = [
        'list_attr_celeba.csv',
        'list_bbox_celeba.csv',
        'list_eval_partition.csv',
        'list_landmarks_align_celeba.csv',
    ]

    print("Step 1: Extracting annotation CSV files...")
    with zipfile.ZipFile(zip_path) as zf:
        for csv_name in csv_files:
            dest = celeba_dir / csv_name
            if dest.exists():
                print(f"  Skipping {csv_name} (already exists)")
                continue
            print(f"  Extracting {csv_name}...")
            with zf.open(csv_name) as src, open(dest, 'wb') as dst:
                dst.write(src.read())

    print("\nStep 2: Converting CSV to torchvision TXT format...")
    convert_partition(celeba_dir / 'list_eval_partition.csv',
                      celeba_dir / 'list_eval_partition.txt')
    convert_attr(celeba_dir / 'list_attr_celeba.csv',
                 celeba_dir / 'list_attr_celeba.txt')
    convert_bbox(celeba_dir / 'list_bbox_celeba.csv',
                 celeba_dir / 'list_bbox_celeba.txt')
    convert_landmarks(celeba_dir / 'list_landmarks_align_celeba.csv',
                      celeba_dir / 'list_landmarks_align_celeba.txt')

    img_dir = celeba_dir / 'img_align_celeba'
    if img_dir.exists() and len(list(img_dir.glob('*.jpg'))) > 0:
        count = len(list(img_dir.glob('*.jpg')))
        print(f"\nStep 3: Skipping image extraction ({count} images already present)")
    else:
        img_dir.mkdir(exist_ok=True)
        print(f"\nStep 3: Extracting images to {img_dir} ...")
        print("  This may take 5-15 minutes for 200k images...")
        with zipfile.ZipFile(zip_path) as zf:
            entries = [e for e in zf.infolist()
                       if e.filename.startswith('img_align_celeba/') and e.filename.endswith('.jpg')]
            total = len(entries)
            for i, entry in enumerate(entries):
                filename = Path(entry.filename).name
                dest = img_dir / filename
                if not dest.exists():
                    with zf.open(entry) as src, open(dest, 'wb') as dst:
                        dst.write(src.read())
                if (i + 1) % 10000 == 0:
                    print(f"  {i+1}/{total} images extracted...")
        print(f"  Done! {total} images extracted.")

    print("\nVerification:")
    for txt in ['list_eval_partition.txt', 'list_attr_celeba.txt',
                'list_bbox_celeba.txt', 'list_landmarks_align_celeba.txt']:
        path = celeba_dir / txt
        exists = "OK" if path.exists() else "MISSING"
        print(f"  {txt}: {exists}")

    img_count = len(list(img_dir.glob('*.jpg'))) if img_dir.exists() else 0
    print(f"  img_align_celeba/: {img_count} images")

    if img_count >= 202599:
        print("\nDataset ready! You can now run:")
        print("  python src/train.py --config configs/celeba_ncsnv2.yaml --device cuda")
    else:
        print(f"\nWarning: Expected 202599 images, got {img_count}")

if __name__ == '__main__':
    main()
