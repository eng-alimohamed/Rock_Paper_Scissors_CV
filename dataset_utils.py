"""
Dataset loading and inspection utilities for Rock-Paper-Scissors images.
Supports both extracted folders and .zip archives.
"""

import os
import zipfile
from typing import Dict, List, Tuple

import cv2
import numpy as np

from config import CATEGORIES, IMAGE_EXTENSIONS


def prepare_dataset_folder(data_path: str) -> str:
    """
    Accepts either a ZIP file or an already-extracted folder.
    Returns the path of the folder that contains the extracted data.
    """
    if os.path.isdir(data_path):
        return data_path

    if os.path.isfile(data_path) and data_path.lower().endswith(".zip"):
        extract_path = os.path.splitext(data_path)[0] + "_extracted"
        if not os.path.exists(extract_path):
            with zipfile.ZipFile(data_path, "r") as zip_ref:
                zip_ref.extractall(extract_path)
        return extract_path

    raise FileNotFoundError(
        f"Dataset not found: {data_path}. Pass a ZIP file or a folder."
    )


def find_dataset_root(search_path: str) -> str:
    """Walks the folder tree until it finds the folder holding paper/rock/scissors."""
    for root, dirs, _files in os.walk(search_path):
        lower_dirs = {d.lower(): d for d in dirs}
        if all(category in lower_dirs for category in CATEGORIES):
            return root

    raise FileNotFoundError(
        "Could not find paper, rock, and scissors folders. Check dataset structure."
    )


def list_images(dataset_root: str) -> Tuple[List[str], np.ndarray]:
    """Returns (image_paths, labels) for every readable image in the class folders."""
    image_paths: List[str] = []
    labels: List[int] = []

    existing_dirs = {d.lower(): d for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root, d))}

    for label, category in enumerate(CATEGORIES):
        actual_dir = existing_dirs.get(category, category)
        category_path = os.path.join(dataset_root, actual_dir)
        if not os.path.isdir(category_path):
            continue

        for filename in sorted(os.listdir(category_path)):
            if not filename.lower().endswith(IMAGE_EXTENSIONS):
                continue

            image_path = os.path.join(category_path, filename)
            if os.path.getsize(image_path) <= 0:
                continue

            image_paths.append(image_path)
            labels.append(label)

    if not image_paths:
        raise RuntimeError(f"No readable images found in {dataset_root}.")

    return image_paths, np.array(labels, dtype=np.int64)


def get_dataset_summary(image_paths: List[str], y: np.ndarray) -> Dict[str, object]:
    """Computes real counts and sample image metadata from loaded paths."""
    counts = {cat: int(np.sum(y == idx)) for idx, cat in enumerate(CATEGORIES)}
    sample_dims = []
    for path in image_paths[: min(30, len(image_paths))]:
        img = cv2.imread(path)
        if img is not None:
            sample_dims.append(img.shape)

    unique_shapes = sorted({(int(s[0]), int(s[1]), int(s[2]) if len(s) > 2 else 1) for s in sample_dims})
    return {
        "total_images": len(image_paths),
        "class_counts": counts,
        "sample_shapes": unique_shapes,
    }
