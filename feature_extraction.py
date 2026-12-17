"""
Feature extraction, Bag of Visual Words (BoVW), PCA dimensionality reduction,
and visual feature inspection helpers.

Supported classical extractors (each runs completely independently):
- LBP (Local Binary Patterns)
- HOG (Histogram of Oriented Gradients)
- SIFT (Enhanced RootSIFT -> BoVW)
- ORB (Oriented FAST and Rotated BRIEF -> BoVW)
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from config import (
    DESCRIPTOR_DIM,
    FIXED_LENGTH_FEATURES,
    HOG_CELLS_PER_BLOCK,
    HOG_ORIENTATIONS,
    HOG_PIXELS_PER_CELL,
    IMG_SIZE,
    KEYPOINT_IMG_SIZE,
    MAX_DESCRIPTORS_FOR_KMEANS,
    MAX_KEYPOINTS_PER_IMAGE,
    N_POINTS,
    RADIUS,
    RANDOM_STATE,
    SIFT_CONTRAST_THRESHOLD,
    SIFT_EDGE_THRESHOLD,
    USE_ROOTSIFT,
)
from image_processing import ProcessingConfig, prepare_gray_for_features

ImageInput = Union[str, np.ndarray]


def load_image(image_or_path: ImageInput) -> Optional[np.ndarray]:
    """Loads an image from path or returns a copy/reference if already a numpy array."""
    if isinstance(image_or_path, str):
        return cv2.imread(image_or_path)
    if isinstance(image_or_path, np.ndarray):
        return image_or_path
    raise TypeError(f"Unsupported image input type: {type(image_or_path)}")


def _prepare_gray(
    image_or_path: ImageInput,
    target_size: Tuple[int, int],
    proc_config: Optional[ProcessingConfig] = None,
) -> Optional[np.ndarray]:
    image = load_image(image_or_path)
    if image is None:
        return None
    resized = cv2.resize(image, target_size)
    return prepare_gray_for_features(resized, proc_config)


# ---------------------------------------------------------------------------
# Original 4 Extractors (LBP, HOG, Enhanced SIFT, ORB)
# ---------------------------------------------------------------------------
def extract_lbp_features(
    image_or_path: ImageInput,
    proc_config: Optional[ProcessingConfig] = None,
) -> Optional[np.ndarray]:
    """Returns the normalized 256-bin LBP histogram of one image."""
    gray = _prepare_gray(image_or_path, IMG_SIZE, proc_config)
    if gray is None:
        return None

    lbp = local_binary_pattern(gray, N_POINTS, RADIUS, method="default")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 2**N_POINTS + 1))
    hist = hist.astype(np.float32)
    hist /= hist.sum() + 1e-6
    return hist


def extract_hog_features(
    image_or_path: ImageInput,
    proc_config: Optional[ProcessingConfig] = None,
) -> Optional[np.ndarray]:
    """Returns the HOG feature vector of one image."""
    gray = _prepare_gray(image_or_path, IMG_SIZE, proc_config)
    if gray is None:
        return None

    features = hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
    )
    return features.astype(np.float32)


def create_detector(feature_type: str):
    """Creates the OpenCV detector/descriptor object (enhanced SIFT or ORB)."""
    ft = feature_type.upper()
    if ft == "SIFT":
        return cv2.SIFT_create(
            nfeatures=MAX_KEYPOINTS_PER_IMAGE,
            contrastThreshold=SIFT_CONTRAST_THRESHOLD,
            edgeThreshold=SIFT_EDGE_THRESHOLD,
        )
    if ft == "ORB":
        return cv2.ORB_create(
            nfeatures=MAX_KEYPOINTS_PER_IMAGE,
            edgeThreshold=15,
            patchSize=15,
        )
    raise ValueError(f"Unknown keypoint feature type: {feature_type}")


def apply_rootsift(descriptors: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """
    Converts standard SIFT descriptors into RootSIFT descriptors:
    L1-normalize -> element-wise sqrt -> L2-normalize.
    """
    if descriptors is None or len(descriptors) == 0:
        return descriptors
    desc = descriptors.astype(np.float32)
    desc /= desc.sum(axis=1, keepdims=True) + eps
    desc = np.sqrt(desc)
    norms = np.linalg.norm(desc, axis=1, keepdims=True) + eps
    desc /= norms
    return desc.astype(np.float32)


def extract_descriptors(
    image_or_path: ImageInput,
    detector,
    feature_type: str,
    proc_config: Optional[ProcessingConfig] = None,
) -> Optional[np.ndarray]:
    """
    Returns an (n_keypoints, descriptor_dim) float32 array for one image.
    Applies RootSIFT normalization for SIFT descriptors when enabled.
    Returns an empty (0, dim) array if no keypoints were found, or None if unreadable.
    """
    ft = feature_type.upper()
    gray = _prepare_gray(image_or_path, KEYPOINT_IMG_SIZE, proc_config)
    if gray is None:
        return None

    _keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None:
        return np.zeros((0, DESCRIPTOR_DIM[ft]), dtype=np.float32)

    desc_f32 = descriptors.astype(np.float32)
    if ft == "SIFT" and USE_ROOTSIFT:
        desc_f32 = apply_rootsift(desc_f32)
    return desc_f32


def detect_and_draw_sift(
    image_or_path: ImageInput,
    proc_config: Optional[ProcessingConfig] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Runs enhanced SIFT detection and draws rich keypoints (scale & orientation)
    on the resized image for visual inspection.
    """
    image = load_image(image_or_path)
    if image is None:
        raise ValueError("Input image is None.")

    resized = cv2.resize(image, KEYPOINT_IMG_SIZE)
    gray = prepare_gray_for_features(resized, proc_config)
    detector = create_detector("SIFT")
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is not None and USE_ROOTSIFT:
        descriptors = apply_rootsift(descriptors)

    base_bgr = resized if resized.ndim == 3 else cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
    vis = cv2.drawKeypoints(
        base_bgr,
        keypoints or [],
        None,
        color=(56, 189, 248),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    n_kp = len(keypoints or [])
    avg_resp = float(np.mean([kp.response for kp in keypoints])) if n_kp > 0 else 0.0
    desc_shape = descriptors.shape if descriptors is not None else (0, DESCRIPTOR_DIM["SIFT"])

    info = {
        "keypoints": n_kp,
        "descriptor_shape": desc_shape,
        "avg_response": avg_resp,
        "rootsift": USE_ROOTSIFT,
    }
    return vis, info


def extract_single_fixed_feature(
    image_or_path: ImageInput,
    feature_type: str,
    proc_config: Optional[ProcessingConfig] = None,
) -> Optional[np.ndarray]:
    """Dispatches fixed-length feature extraction by type."""
    ft = feature_type.upper()
    if ft == "LBP":
        return extract_lbp_features(image_or_path, proc_config)
    if ft == "HOG":
        return extract_hog_features(image_or_path, proc_config)
    raise ValueError(f"Feature type {feature_type} is not a fixed-length extractor.")


def extract_raw_features(
    images_or_paths: Sequence[ImageInput],
    feature_type: str,
    detector=None,
    proc_config: Optional[ProcessingConfig] = None,
) -> List[Optional[np.ndarray]]:
    """Extracts raw features (fixed vectors or descriptor matrices) for a sequence of images."""
    ft = feature_type.upper()
    raw: List[Optional[np.ndarray]] = []

    if ft in FIXED_LENGTH_FEATURES:
        for item in images_or_paths:
            raw.append(extract_single_fixed_feature(item, ft, proc_config))
    else:
        det = detector or create_detector(ft)
        for item in images_or_paths:
            raw.append(extract_descriptors(item, det, ft, proc_config))

    return raw


# ---------------------------------------------------------------------------
# Bag of Visual Words (SIFT / ORB)
# ---------------------------------------------------------------------------
def build_vocabulary(
    train_descriptors: Sequence[np.ndarray],
    vocab_size: int = 100,
    random_state: int = RANDOM_STATE,
) -> MiniBatchKMeans:
    """Clusters TRAINING descriptors only with k-means to build the visual vocabulary."""
    non_empty = [d for d in train_descriptors if d is not None and len(d) > 0]
    if not non_empty:
        raise RuntimeError("No descriptors were found in the training images.")

    all_descriptors = np.vstack(non_empty)
    if len(all_descriptors) > MAX_DESCRIPTORS_FOR_KMEANS:
        rng = np.random.RandomState(random_state)
        chosen = rng.choice(len(all_descriptors), MAX_DESCRIPTORS_FOR_KMEANS, replace=False)
        all_descriptors = all_descriptors[chosen]

    effective_vocab = min(int(vocab_size), len(all_descriptors))
    kmeans = MiniBatchKMeans(
        n_clusters=effective_vocab,
        random_state=random_state,
        batch_size=1024,
        n_init=3,
    )
    kmeans.fit(all_descriptors)
    return kmeans


def encode_bovw(descriptors: np.ndarray, kmeans: MiniBatchKMeans) -> np.ndarray:
    """Converts an image's descriptors into a normalized visual-word histogram."""
    vocab_size = kmeans.n_clusters
    hist = np.zeros(vocab_size, dtype=np.float32)
    if descriptors is not None and len(descriptors) > 0:
        words = kmeans.predict(descriptors)
        hist = np.bincount(words, minlength=vocab_size).astype(np.float32)
        hist /= hist.sum() + 1e-6
    return hist


# ---------------------------------------------------------------------------
# PCA Dimensionality Reduction (fit strictly on training data)
# ---------------------------------------------------------------------------
def fit_apply_pca(
    X_train: np.ndarray,
    X_test: Optional[np.ndarray] = None,
    n_components: Union[int, float] = 0.95,
    random_state: int = RANDOM_STATE,
) -> Tuple[PCA, np.ndarray, Optional[np.ndarray]]:
    """
    Fits PCA strictly on `X_train` and transforms `X_train` (and `X_test` if provided).
    Supports variance ratio in (0, 1) or positive integer component count.
    """
    max_possible = min(X_train.shape[0], X_train.shape[1])
    if isinstance(n_components, float) and 0.0 < n_components < 1.0:
        param: Union[int, float] = n_components
    else:
        param = max(1, min(int(n_components), max_possible))

    pca = PCA(n_components=param, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train).astype(np.float32)
    X_test_pca = pca.transform(X_test).astype(np.float32) if X_test is not None else None
    return pca, X_train_pca, X_test_pca


def analyze_pca_variance(
    X_train: np.ndarray,
    max_components: int = 60,
    random_state: int = RANDOM_STATE,
) -> Dict[str, np.ndarray]:
    """Computes explained variance curve on training feature matrix."""
    n_comp = max(1, min(int(max_components), X_train.shape[0], X_train.shape[1]))
    pca = PCA(n_components=n_comp, random_state=random_state)
    pca.fit(X_train)
    ratios = pca.explained_variance_ratio_
    return {
        "components": np.arange(1, len(ratios) + 1),
        "explained_variance_ratio": ratios,
        "cumulative_variance": np.cumsum(ratios),
    }


# ---------------------------------------------------------------------------
# Visual Inspection Helpers
# ---------------------------------------------------------------------------
def inspect_lbp(
    image: np.ndarray,
    proc_config: Optional[ProcessingConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    gray = _prepare_gray(image, IMG_SIZE, proc_config)
    lbp = local_binary_pattern(gray, N_POINTS, RADIUS, method="default")
    lbp_vis = cv2.normalize(lbp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 2**N_POINTS + 1))
    hist = hist.astype(np.float32)
    hist /= hist.sum() + 1e-6
    return lbp_vis, hist


def inspect_hog(
    image: np.ndarray,
    proc_config: Optional[ProcessingConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    gray = _prepare_gray(image, IMG_SIZE, proc_config)
    features, hog_image = hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        visualize=True,
    )
    hog_vis = cv2.normalize(hog_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return hog_vis, features.astype(np.float32)


def inspect_keypoints(
    image: np.ndarray,
    feature_type: str = "SIFT",
    proc_config: Optional[ProcessingConfig] = None,
) -> Tuple[np.ndarray, int, Tuple[int, ...]]:
    ft = feature_type.upper()
    if ft == "SIFT":
        vis, info = detect_and_draw_sift(image, proc_config)
        return vis, info["keypoints"], info["descriptor_shape"]

    detector = create_detector(ft)
    resized = cv2.resize(image, KEYPOINT_IMG_SIZE)
    gray = prepare_gray_for_features(resized, proc_config)
    keypoints, descriptors = detector.detectAndCompute(gray, None)

    base_bgr = resized if resized.ndim == 3 else cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
    vis = cv2.drawKeypoints(
        base_bgr,
        keypoints or [],
        None,
        color=(56, 189, 248),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    desc_shape = descriptors.shape if descriptors is not None else (0, DESCRIPTOR_DIM[ft])
    return vis, len(keypoints or []), desc_shape
