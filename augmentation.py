"""
Data Augmentation module with strict train-only execution to prevent Data Leakage.

Data Leakage Prevention Contract:
- Dataset splitting (train/test or K-fold train/val) MUST happen BEFORE augmentation.
- Only training split indices are ever passed to `build_augmented_training_set`.
- Validation and test images are NEVER augmented.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import RANDOM_STATE


@dataclass
class AugmentationConfig:
    """Configuration for training-only image augmentation."""

    enabled: bool = False
    copies_per_image: int = 1
    horizontal_flip: bool = True
    max_rotation_deg: float = 18.0
    brightness_delta: float = 0.15
    contrast_delta: float = 0.15
    zoom_range: float = 0.08
    gaussian_noise_std: float = 4.0
    seed: int = RANDOM_STATE

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "AugmentationConfig":
        if not data:
            return cls()
        valid_keys = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


def augment_image(
    image: np.ndarray,
    rng: np.random.Generator,
    config: Optional[AugmentationConfig] = None,
) -> np.ndarray:
    """Applies randomized, realistic visual augmentations to a single BGR image."""
    cfg = config or AugmentationConfig(enabled=True)
    out = image.copy()
    h, w = out.shape[:2]

    # 1. Random horizontal flip
    if cfg.horizontal_flip and rng.random() < 0.5:
        out = cv2.flip(out, 1)

    # 2. Random rotation + zoom around image center (BORDER_REPLICATE avoids black corners)
    angle = float(rng.uniform(-cfg.max_rotation_deg, cfg.max_rotation_deg)) if cfg.max_rotation_deg > 0 else 0.0
    scale = float(rng.uniform(1.0 - cfg.zoom_range, 1.0 + cfg.zoom_range)) if cfg.zoom_range > 0 else 1.0
    if abs(angle) > 0.1 or abs(scale - 1.0) > 0.005:
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        out = cv2.warpAffine(
            out,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    # 3. Random brightness & contrast adjustment
    alpha = float(rng.uniform(1.0 - cfg.contrast_delta, 1.0 + cfg.contrast_delta)) if cfg.contrast_delta > 0 else 1.0
    beta = float(rng.uniform(-cfg.brightness_delta, cfg.brightness_delta) * 255.0) if cfg.brightness_delta > 0 else 0.0
    if abs(alpha - 1.0) > 0.01 or abs(beta) > 1.0:
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    # 4. Optional subtle Gaussian noise (float32 for speed)
    if cfg.gaussian_noise_std > 0 and rng.random() < 0.5:
        noise = rng.standard_normal(out.shape, dtype=np.float32) * float(cfg.gaussian_noise_std)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out


def preview_augmentations(
    image: np.ndarray,
    config: Optional[AugmentationConfig] = None,
    count: int = 4,
) -> List[Tuple[str, np.ndarray]]:
    """Generates sample augmented variants of one image for GUI inspection."""
    cfg = config or AugmentationConfig(enabled=True)
    rng = np.random.default_rng(cfg.seed)
    previews: List[Tuple[str, np.ndarray]] = []
    for i in range(max(1, count)):
        aug = augment_image(image, rng, cfg)
        previews.append((f"Augmented #{i + 1}", aug))
    return previews


def build_augmented_training_set(
    image_paths: Sequence[str],
    train_indices: Sequence[int],
    y_all: np.ndarray,
    config: AugmentationConfig,
) -> Tuple[List[np.ndarray], np.ndarray, Dict[str, int]]:
    """
    Loads ONLY `train_indices` from disk and optionally appends augmented copies.

    Returns:
        train_images: list of BGR numpy arrays (originals + augmented copies)
        y_train_aug:  1D int64 label array aligned with `train_images`
        stats:        dict with original_count, augmented_added, total_count
    """
    train_images: List[np.ndarray] = []
    train_labels: List[int] = []

    for idx in train_indices:
        img = cv2.imread(image_paths[int(idx)])
        if img is None:
            continue
        train_images.append(img)
        train_labels.append(int(y_all[int(idx)]))

    original_count = len(train_images)
    augmented_added = 0

    if config.enabled and config.copies_per_image > 0:
        rng = np.random.default_rng(config.seed)
        base_images = list(train_images)
        base_labels = list(train_labels)
        for img, label in zip(base_images, base_labels):
            for _ in range(int(config.copies_per_image)):
                train_images.append(augment_image(img, rng, config))
                train_labels.append(label)
                augmented_added += 1

    stats = {
        "original_count": original_count,
        "augmented_added": augmented_added,
        "total_count": len(train_images),
    }
    return train_images, np.array(train_labels, dtype=np.int64), stats
