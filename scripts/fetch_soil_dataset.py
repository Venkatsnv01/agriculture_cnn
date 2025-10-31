import argparse
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import List, Tuple

import requests
from tqdm import tqdm


DEFAULT_DATASET_URL = (
    "https://github.com/Phantom-fs/Soil-Classification-Dataset/archive/refs/heads/main.zip"
)


def download_file(url: str, dst_path: Path) -> Path:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dst_path, "wb") as f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=f"Downloading {url.split('/')[-1]}",
        ) as pbar:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    return dst_path


def extract_zip(zip_path: Path, extract_to: Path) -> Path:
    extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    return extract_to


def find_class_dirs(root: Path) -> List[Path]:
    # Locate first level with multiple class subfolders containing images
    candidates = []
    for dirpath, dirnames, _ in os.walk(root):
        if not dirnames:
            continue
        subdirs = [Path(dirpath) / d for d in dirnames]
        # Heuristic: at least 3 subdirs, each with some image files
        valid = 0
        for sd in subdirs:
            if any(sd.glob("*.jpg")) or any(sd.glob("*.jpeg")) or any(sd.glob("*.png")):
                valid += 1
        if valid >= 3:
            candidates = subdirs
            break
    return candidates


def split_indices(n_items: int, split: Tuple[float, float, float]) -> Tuple[List[int], List[int], List[int]]:
    import random

    idxs = list(range(n_items))
    random.shuffle(idxs)
    n_train = int(n_items * split[0])
    n_val = int(n_items * split[1])
    n_test = n_items - n_train - n_val
    train_idx = idxs[:n_train]
    val_idx = idxs[n_train:n_train + n_val]
    test_idx = idxs[n_train + n_val:]
    return train_idx, val_idx, test_idx


def copy_split(class_dir: Path, out_root: Path, split: Tuple[float, float, float]):
    images = sorted(
        list(class_dir.glob("*.jpg"))
        + list(class_dir.glob("*.jpeg"))
        + list(class_dir.glob("*.png"))
    )
    if not images:
        return
    train_idx, val_idx, test_idx = split_indices(len(images), split)

    def copy_to(indices: List[int], split_name: str):
        dst = out_root / split_name / class_dir.name
        dst.mkdir(parents=True, exist_ok=True)
        for i in indices:
            shutil.copy2(images[i], dst / images[i].name)

    copy_to(train_idx, "train")
    copy_to(val_idx, "val")
    copy_to(test_idx, "test")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, default=DEFAULT_DATASET_URL,
                        help="Zip URL containing class subfolders with images")
    parser.add_argument("--output_dir", type=str, default="data",
                        help="Output root directory to place train/val/test folders")
    parser.add_argument("--split", type=float, nargs=3, default=(0.7, 0.15, 0.15),
                        help="Train/val/test split fractions, must sum to 1")
    parser.add_argument("--filter_classes", type=str, nargs="*", default=None,
                        help="Optional subset of class folder names to keep (e.g., clay sand silt loam)")
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    if abs(sum(args.split) - 1.0) > 1e-6:
        raise ValueError("--split fractions must sum to 1.0")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        zip_path = tmpdir / "dataset.zip"
        download_file(args.url, zip_path)
        extracted_root = extract_zip(zip_path, tmpdir)

        class_dirs = find_class_dirs(extracted_root)
        if not class_dirs:
            raise RuntimeError("Could not find class directories with images in the downloaded archive")

        if args.filter_classes:
            wanted = set([c.lower() for c in args.filter_classes])
            class_dirs = [cd for cd in class_dirs if cd.name.lower() in wanted]
            if not class_dirs:
                raise RuntimeError("After filtering, no matching class directories found")

        # Clean output dirs if already exist to avoid mixing old/new
        for part in ("train", "val", "test"):
            p = out_root / part
            if p.exists():
                shutil.rmtree(p)

        for cd in class_dirs:
            copy_split(cd, out_root, tuple(args.split))

        print(f"Prepared dataset at: {out_root.resolve()}\nSplits: {args.split}\nClasses: {[cd.name for cd in class_dirs]}")


if __name__ == "__main__":
    main()


