"""
Image processing operations, configurable preprocessing pipeline,
and visual computer vision detectors (Contours, Harris Corner Detection).

Supported preprocessing operations:
- Grayscale conversion
- Gaussian Blur
- Thresholding (Binary, Binary Inv, Otsu, Otsu Inv, Adaptive Mean, Adaptive Gaussian)
- Canny Edge Detection

Supported visual feature detectors:
- Hand Contour detection (OpenCV findContours + convex hull & bounding box)
- Harris Corner Detection (cv2.cornerHarris)
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class ProcessingConfig:
    """Configuration for the sequential image processing pipeline."""

    use_grayscale: bool = True
    use_gaussian: bool = False
    gaussian_kernel: int = 5
    gaussian_sigma: float = 0.0

    use_threshold: bool = False
    threshold_method: str = "otsu_inv"  # binary, binary_inv, otsu, otsu_inv, adaptive_mean, adaptive_gaussian
    threshold_value: int = 127
    threshold_block_size: int = 11
    threshold_c: int = 2

    use_canny: bool = False
    canny_threshold1: int = 50
    canny_threshold2: int = 150

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ProcessingConfig":
        if not data:
            return cls()
        valid_keys = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    def has_active_filters(self) -> bool:
        """True if any non-trivial image filter beyond basic grayscale is enabled."""
        return any(
            [
                self.use_gaussian,
                self.use_threshold,
                self.use_canny,
            ]
        )


def ensure_odd(value: int, minimum: int = 3) -> int:
    """Ensures kernel/block size is an odd integer >= minimum."""
    val = max(int(value), minimum)
    if val % 2 == 0:
        val += 1
    return val


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Converts a BGR or BGRA image to single-channel uint8 grayscale."""
    if image is None:
        raise ValueError("Input image is None.")
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_gaussian_blur(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 0.0,
) -> np.ndarray:
    """Applies Gaussian smoothing with an odd kernel size."""
    k = ensure_odd(kernel_size, minimum=3)
    return cv2.GaussianBlur(image, (k, k), float(sigma))


def apply_thresholding(
    image: np.ndarray,
    method: str = "otsu_inv",
    thresh_val: int = 127,
    max_val: int = 255,
    block_size: int = 11,
    c_val: int = 2,
) -> np.ndarray:
    """
    Applies thresholding on grayscale image.
    Supported methods:
      - binary
      - binary_inv
      - otsu
      - otsu_inv
      - adaptive_mean
      - adaptive_gaussian
    """
    gray = to_grayscale(image)
    method = (method or "otsu_inv").lower()
    t = int(np.clip(thresh_val, 0, 255))
    m = int(np.clip(max_val, 1, 255))

    if method == "binary":
        _, out = cv2.threshold(gray, t, m, cv2.THRESH_BINARY)
        return out
    if method == "binary_inv":
        _, out = cv2.threshold(gray, t, m, cv2.THRESH_BINARY_INV)
        return out
    if method == "otsu":
        _, out = cv2.threshold(gray, 0, m, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return out
    if method == "otsu_inv":
        _, out = cv2.threshold(gray, 0, m, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return out
    if method == "adaptive_mean":
        b = ensure_odd(block_size, minimum=3)
        return cv2.adaptiveThreshold(
            gray, m, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, b, int(c_val)
        )
    if method == "adaptive_gaussian":
        b = ensure_odd(block_size, minimum=3)
        return cv2.adaptiveThreshold(
            gray, m, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, b, int(c_val)
        )

    raise ValueError(f"Unsupported thresholding method: {method}")


def apply_canny(
    image: np.ndarray,
    threshold1: int = 50,
    threshold2: int = 150,
    aperture_size: int = 3,
) -> np.ndarray:
    """Applies Canny edge detection on grayscale representation."""
    gray = to_grayscale(image)
    t1 = int(np.clip(threshold1, 0, 500))
    t2 = int(np.clip(threshold2, 0, 500))
    if t2 < t1:
        t1, t2 = t2, t1
    return cv2.Canny(gray, t1, t2, apertureSize=aperture_size)


def process_image_pipeline(
    image: np.ndarray,
    config: Optional[ProcessingConfig] = None,
) -> Tuple[np.ndarray, List[Tuple[str, np.ndarray]]]:
    """
    Runs the configured preprocessing stages in order and returns:
      (final_image, list_of_(stage_name, stage_image))
    """
    if image is None:
        raise ValueError("Input image is None.")

    cfg = config or ProcessingConfig()
    steps: List[Tuple[str, np.ndarray]] = [("Original", image.copy())]
    current = image.copy()

    if cfg.use_grayscale:
        current = to_grayscale(current)
        steps.append(("Grayscale", current.copy()))

    if cfg.use_gaussian:
        current = apply_gaussian_blur(
            current,
            kernel_size=cfg.gaussian_kernel,
            sigma=cfg.gaussian_sigma,
        )
        steps.append((f"Gaussian ({ensure_odd(cfg.gaussian_kernel)}x{ensure_odd(cfg.gaussian_kernel)})", current.copy()))

    if cfg.use_threshold:
        current = apply_thresholding(
            current,
            method=cfg.threshold_method,
            thresh_val=cfg.threshold_value,
            block_size=cfg.threshold_block_size,
            c_val=cfg.threshold_c,
        )
        steps.append((f"Threshold ({cfg.threshold_method})", current.copy()))

    if cfg.use_canny:
        current = apply_canny(
            current,
            threshold1=cfg.canny_threshold1,
            threshold2=cfg.canny_threshold2,
        )
        steps.append((f"Canny ({cfg.canny_threshold1}, {cfg.canny_threshold2})", current.copy()))

    return current, steps


def prepare_gray_for_features(
    image: np.ndarray,
    config: Optional[ProcessingConfig] = None,
) -> np.ndarray:
    """
    Applies optional preprocessing and guarantees a 2D uint8 grayscale image
    suitable for classical CV feature extractors.
    """
    if config is None or not config.has_active_filters():
        return to_grayscale(image)

    processed, _ = process_image_pipeline(image, config)
    return to_grayscale(processed)


# ---------------------------------------------------------------------------
# Visual Computer Vision Detectors: Contours & Harris Corner Detection
# ---------------------------------------------------------------------------
def detect_hand_contours(
    image: np.ndarray,
    min_area_ratio: float = 0.01,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Detects hand boundaries using OpenCV findContours after Otsu segmentation.
    Draws the detected contour (emerald), convex hull (amber), and bounding box (sky).
    Returns (annotated_bgr_image, info_dict).
    """
    if image is None:
        raise ValueError("Input image is None.")

    vis = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    gray = to_grayscale(image)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Segment foreground hand from bright studio background
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    fg_ratio = float(np.count_nonzero(mask)) / float(mask.size)
    if fg_ratio < 0.01 or fg_ratio > 0.95:
        mask = cv2.Canny(blurred, 40, 120)
        mask = cv2.dilate(mask, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = float(gray.shape[0] * gray.shape[1]) * float(min_area_ratio)
    valid = [c for c in contours if cv2.contourArea(c) >= min_area]

    if not valid and contours:
        valid = [max(contours, key=cv2.contourArea)]

    largest_area = 0.0
    perimeter = 0.0
    bbox = (0, 0, 0, 0)

    if valid:
        cv2.drawContours(vis, valid, -1, (248, 189, 56), 1)
        largest = max(valid, key=cv2.contourArea)
        largest_area = float(cv2.contourArea(largest))
        perimeter = float(cv2.arcLength(largest, True))
        hull = cv2.convexHull(largest)
        x, y, w, h = cv2.boundingRect(largest)
        bbox = (int(x), int(y), int(w), int(h))

        cv2.drawContours(vis, [largest], -1, (129, 185, 16), 2)   # emerald green contour
        cv2.drawContours(vis, [hull], -1, (11, 158, 245), 1)      # amber convex hull
        cv2.rectangle(vis, (x, y), (x + w, y + h), (248, 189, 56), 2)  # sky bounding box

    info = {
        "contour_count": len(valid),
        "largest_area": round(largest_area, 1),
        "perimeter": round(perimeter, 1),
        "bbox": bbox,
    }
    return vis, info


def detect_harris_corners(
    image: np.ndarray,
    block_size: int = 2,
    ksize: int = 3,
    k: float = 0.04,
    thresh_ratio: float = 0.01,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Detects corners using OpenCV Harris Corner Detection (cv2.cornerHarris).
    Marks strong corners on a copy of the image and returns (annotated_bgr, info_dict).
    """
    if image is None:
        raise ValueError("Input image is None.")

    vis = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    gray = to_grayscale(image)
    gray_f32 = np.float32(gray)

    dst = cv2.cornerHarris(gray_f32, blockSize=int(block_size), ksize=int(ksize), k=float(k))
    dst_dilated = cv2.dilate(dst, None)

    max_resp = float(dst_dilated.max()) if dst_dilated.size > 0 else 0.0
    corner_count = 0
    if max_resp > 0.0:
        corner_mask = dst_dilated > (float(thresh_ratio) * max_resp)
        ys, xs = np.where(corner_mask)
        corner_count = int(len(xs))
        # Highlight detected corners cleanly
        vis[corner_mask] = [11, 158, 245]  # amber/orange in BGR
        # Draw crisp markers on strongest peak subset so corners stand out clearly
        step = max(1, corner_count // 120)
        for x, y in zip(xs[::step], ys[::step]):
            cv2.circle(vis, (int(x), int(y)), 2, (56, 189, 248), -1)

    info = {
        "corner_count": corner_count,
        "max_response": max_resp,
    }
    return vis, info
