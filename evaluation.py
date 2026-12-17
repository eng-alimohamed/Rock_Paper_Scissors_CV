"""
Model training, zero-leakage evaluation, cross-validation, timing, PCA comparison,
and single-image prediction engine.

All 5 models operate completely independently (No Model Fusion):
1. LBP + SVM
2. SIFT + KNN (enhanced RootSIFT + BoVW)
3. HOG + Random Forest
4. ORB + Logistic Regression
5. CNN (TensorFlow/Keras)
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from augmentation import AugmentationConfig, augment_image
from cnn_model import (
    load_cnn_model,
    predict_cnn_batch,
    prepare_cnn_image,
    save_cnn_model,
    train_cnn_model,
)
from config import (
    CATEGORIES,
    CNN_BATCH_SIZE,
    CNN_CV_EPOCHS,
    CNN_EPOCHS,
    CNN_IMG_SIZE,
    CV_FOLDS,
    DEFAULT_PCA_VARIANCE,
    FIXED_LENGTH_FEATURES,
    OUTPUT_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    VOCAB_SIZE,
)
from feature_extraction import (
    build_vocabulary,
    create_detector,
    encode_bovw,
    extract_descriptors,
    extract_single_fixed_feature,
    fit_apply_pca,
)
from image_processing import ProcessingConfig


# ---------------------------------------------------------------------------
# Classifier builders
# ---------------------------------------------------------------------------
def build_svm(random_state: int = RANDOM_STATE, probability: bool = True) -> SVC:
    return SVC(kernel="rbf", probability=probability, random_state=random_state)


def build_knn() -> KNeighborsClassifier:
    return KNeighborsClassifier(n_neighbors=5)


def build_random_forest(random_state: int = RANDOM_STATE) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
    )


def build_logistic_regression(random_state: int = RANDOM_STATE) -> LogisticRegression:
    return LogisticRegression(max_iter=2000, random_state=random_state)


PIPELINE_REGISTRY: List[Dict[str, Any]] = [
    {
        "name": "LBP + SVM",
        "features": "LBP",
        "builder": build_svm,
        "scale": True,
        "is_original": True,
        "is_cnn": False,
        "description": "Local Binary Patterns histogram + RBF SVM (Original #1)",
    },
    {
        "name": "SIFT + KNN",
        "features": "SIFT",
        "builder": build_knn,
        "scale": True,
        "is_original": True,
        "is_cnn": False,
        "description": "Enhanced RootSIFT Bag-of-Visual-Words + KNN (Original #2)",
    },
    {
        "name": "HOG + Random Forest",
        "features": "HOG",
        "builder": build_random_forest,
        "scale": False,
        "is_original": True,
        "is_cnn": False,
        "description": "Histogram of Oriented Gradients + Random Forest (Original #3)",
    },
    {
        "name": "ORB + Logistic Regression",
        "features": "ORB",
        "builder": build_logistic_regression,
        "scale": True,
        "is_original": True,
        "is_cnn": False,
        "description": "ORB Bag-of-Visual-Words + Logistic Regression (Original #4)",
    },
    {
        "name": "CNN (TensorFlow/Keras)",
        "features": "CNN",
        "builder": None,
        "scale": False,
        "is_original": False,
        "is_cnn": True,
        "description": "Independent Convolutional Neural Network (Model #5)",
    },
]


def get_pipeline_spec(name: str) -> Dict[str, Any]:
    for spec in PIPELINE_REGISTRY:
        if spec["name"] == name:
            return spec
    raise ValueError(f"Unknown pipeline: {name}")


def _safe_filename(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# ---------------------------------------------------------------------------
# Feature Caching Helper (Leak-free: original & per-index deterministic aug)
# ---------------------------------------------------------------------------
def _extract_feature_for_image(
    image: np.ndarray,
    feature_type: str,
    detector=None,
    proc_config: Optional[ProcessingConfig] = None,
) -> np.ndarray:
    ft = feature_type.upper()
    if ft == "CNN":
        tensor = prepare_cnn_image(image, CNN_IMG_SIZE, proc_config)
        if tensor is None:
            raise RuntimeError("Failed preparing CNN image tensor.")
        return tensor
    if ft in FIXED_LENGTH_FEATURES:
        vec = extract_single_fixed_feature(image, ft, proc_config)
        if vec is None:
            raise RuntimeError(f"Failed extracting {ft} features.")
        return vec
    desc = extract_descriptors(image, detector, ft, proc_config)
    if desc is None:
        raise RuntimeError(f"Failed extracting {ft} descriptors.")
    return desc


def _prepare_feature_cache(
    image_paths: Sequence[str],
    feature_types: Sequence[str],
    proc_config: ProcessingConfig,
    aug_config: AugmentationConfig,
    augment_indices: Optional[set] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, List[List[np.ndarray]]]]:
    """
    Pre-extracts raw features / tensors per image index `i` using parallel worker threads.
    Augmented variants for index `i` are kept separate in `aug_cache[ft][i]`
    and are ONLY accessed for indices inside the training split or CV training fold.
    """
    total = len(image_paths)
    orig_cache: Dict[str, List[Any]] = {ft: [None] * total for ft in feature_types}
    aug_cache: Dict[str, List[List[np.ndarray]]] = {ft: [[] for _ in range(total)] for ft in feature_types}

    thread_local = threading.local()

    def get_detectors():
        if not hasattr(thread_local, "detectors"):
            thread_local.detectors = {
                ft: create_detector(ft)
                for ft in feature_types
                if ft not in FIXED_LENGTH_FEATURES and ft != "CNN"
            }
        return thread_local.detectors

    def process_one(idx: int) -> int:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Training cancelled by user.")

        path = image_paths[idx]
        img = cv2.imread(path)
        if img is None:
            raise RuntimeError(f"Unreadable image: {path}")

        need_aug = (
            aug_config.enabled
            and aug_config.copies_per_image > 0
            and (augment_indices is None or idx in augment_indices)
        )
        aug_imgs: List[np.ndarray] = []
        if need_aug:
            rng = np.random.default_rng(int(aug_config.seed) + idx * 1009)
            for _ in range(int(aug_config.copies_per_image)):
                aug_imgs.append(augment_image(img, rng, aug_config))

        detectors = get_detectors()
        for ft in feature_types:
            det = detectors.get(ft)
            orig_cache[ft][idx] = _extract_feature_for_image(img, ft, det, proc_config)
            if aug_imgs:
                aug_cache[ft][idx] = [
                    _extract_feature_for_image(a_img, ft, det, proc_config)
                    for a_img in aug_imgs
                ]
        return idx

    workers = min(8, os.cpu_count() or 4)
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(process_one, range(total)):
            completed += 1
            if completed % 500 == 0 or completed == total:
                msg = f"Preparing features: {completed}/{total} images"
                if progress_cb:
                    progress_cb(0.25 * (completed / max(1, total)), msg)
                if log_cb:
                    log_cb(msg)

    return orig_cache, aug_cache


# ---------------------------------------------------------------------------
# Single-split and CV Fold Evaluation (Zero Data Leakage)
# ---------------------------------------------------------------------------
def _build_matrices_for_split(
    feature_type: str,
    orig_feats: List[np.ndarray],
    aug_feats: List[List[np.ndarray]],
    y: np.ndarray,
    train_idx: Sequence[int],
    test_idx: Sequence[int],
    vocab_size: int,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[Any]]:
    """Builds X_train (with train-only augmentation) and X_test (unaugmented)."""
    train_raw: List[np.ndarray] = []
    train_labels: List[int] = []

    for idx in train_idx:
        train_raw.append(orig_feats[idx])
        train_labels.append(int(y[idx]))
        for aug_item in aug_feats[idx]:
            train_raw.append(aug_item)
            train_labels.append(int(y[idx]))

    test_raw = [orig_feats[idx] for idx in test_idx]
    y_train = np.array(train_labels, dtype=np.int64)
    y_test = np.array([int(y[idx]) for idx in test_idx], dtype=np.int64)

    kmeans = None
    if feature_type == "CNN":
        X_train = np.stack(train_raw, axis=0).astype(np.float32)
        X_test = np.stack(test_raw, axis=0).astype(np.float32)
    elif feature_type in FIXED_LENGTH_FEATURES:
        X_train = np.vstack(train_raw).astype(np.float32)
        X_test = np.vstack(test_raw).astype(np.float32)
    else:
        kmeans = build_vocabulary(train_raw, vocab_size=vocab_size, random_state=random_state)
        X_train = np.vstack([encode_bovw(d, kmeans) for d in train_raw]).astype(np.float32)
        X_test = np.vstack([encode_bovw(d, kmeans) for d in test_raw]).astype(np.float32)

    return X_train, y_train, X_test, y_test, kmeans


def _compute_metrics_dict(y_test: np.ndarray, y_pred: np.ndarray, train_time_s: float, pred_time_ms: float) -> Dict[str, Any]:
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(CATEGORIES))))
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=CATEGORIES,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        target_names=CATEGORIES,
        zero_division=0,
    )
    return {
        "train_time_s": float(train_time_s),
        "pred_time_ms": float(pred_time_ms),
        "per_image_ms": float(pred_time_ms / max(1, len(y_test))),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
        "y_pred": y_pred.tolist(),
    }


def _fit_and_eval_once(
    pipe_spec: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    use_pca: bool,
    pca_n_components: Union[int, float],
    random_state: int,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Fits scaler, optional PCA, and independent model; measures times & metrics."""
    if pipe_spec.get("is_cnn"):
        flat_dim = int(np.prod(X_train.shape[1:]))
        t0 = time.perf_counter()
        model, history = train_cnn_model(
            X_train,
            y_train,
            epochs=CNN_EPOCHS,
            batch_size=CNN_BATCH_SIZE,
            random_state=random_state,
            log_cb=log_cb,
        )
        train_time_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred, _probs = predict_cnn_batch(model, X_test)
        pred_time_ms = (time.perf_counter() - t1) * 1000.0

        metrics = _compute_metrics_dict(y_test, y_pred, train_time_s, pred_time_ms)
        return {
            "model": model,
            "scaler": None,
            "pca": None,
            "cnn_history": history,
            "original_dim": flat_dim,
            "feature_dim": flat_dim,
            "pca_explained_variance": 1.0,
            **metrics,
        }

    scaler = None
    if pipe_spec["scale"] or use_pca:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_train)
        X_te = scaler.transform(X_test)
    else:
        X_tr = X_train
        X_te = X_test

    original_dim = int(X_tr.shape[1])
    pca_model = None
    explained_var = 1.0
    final_dim = original_dim

    if use_pca:
        pca_model, X_tr, X_te = fit_apply_pca(
            X_tr,
            X_te,
            n_components=pca_n_components,
            random_state=random_state,
        )
        final_dim = int(X_tr.shape[1])
        explained_var = float(np.sum(pca_model.explained_variance_ratio_))

    model = pipe_spec["builder"]()

    t0 = time.perf_counter()
    model.fit(X_tr, y_train)
    train_time_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = model.predict(X_te)
    pred_time_ms = (time.perf_counter() - t1) * 1000.0

    metrics = _compute_metrics_dict(y_test, y_pred, train_time_s, pred_time_ms)
    return {
        "model": model,
        "scaler": scaler,
        "pca": pca_model,
        "original_dim": original_dim,
        "feature_dim": final_dim,
        "pca_explained_variance": explained_var,
        **metrics,
    }


def _run_cross_validation(
    pipe_spec: Dict[str, Any],
    orig_feats: List[np.ndarray],
    aug_feats: List[List[np.ndarray]],
    y: np.ndarray,
    cv_folds: int,
    vocab_size: int,
    use_pca: bool,
    pca_n_components: Union[int, float],
    random_state: int,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """
    Runs Stratified K-Fold CV with zero data leakage:
    inside every fold, augmentation, BoVW, StandardScaler, PCA, and CNN training
    are strictly applied/fit ONLY on the training fold.
    """
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    indices = np.arange(len(y))
    fold_accs: List[float] = []
    fold_f1s: List[float] = []

    ft = pipe_spec["features"]

    for fold_idx, (fold_train_idx, fold_val_idx) in enumerate(skf.split(indices, y)):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Training cancelled by user.")

        X_tr, y_tr, X_val, y_val, _ = _build_matrices_for_split(
            ft, orig_feats, aug_feats, y, fold_train_idx, fold_val_idx, vocab_size, random_state
        )

        if pipe_spec.get("is_cnn"):
            cnn_fold_model, _ = train_cnn_model(
                X_tr,
                y_tr,
                epochs=CNN_CV_EPOCHS,
                batch_size=CNN_BATCH_SIZE,
                random_state=random_state + fold_idx,
            )
            preds, _ = predict_cnn_batch(cnn_fold_model, X_val)
        else:
            if pipe_spec["scale"] or use_pca:
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_tr)
                X_val = scaler.transform(X_val)

            if use_pca:
                _pca, X_tr, X_val = fit_apply_pca(
                    X_tr, X_val, n_components=pca_n_components, random_state=random_state
                )

            if pipe_spec["builder"] is build_svm:
                model = build_svm(random_state=random_state, probability=False)
            else:
                model = pipe_spec["builder"]()
            model.fit(X_tr, y_tr)
            preds = model.predict(X_val)

        fold_accs.append(float(accuracy_score(y_val, preds)))
        fold_f1s.append(float(f1_score(y_val, preds, average="macro", zero_division=0)))

    return {
        "cv_folds": int(cv_folds),
        "cv_acc_scores": fold_accs,
        "cv_f1_scores": fold_f1s,
        "cv_acc_mean": float(np.mean(fold_accs)),
        "cv_acc_std": float(np.std(fold_accs)),
        "cv_f1_mean": float(np.mean(fold_f1s)),
        "cv_f1_std": float(np.std(fold_f1s)),
    }


def run_experiment(
    image_paths: Sequence[str],
    y: np.ndarray,
    selected_pipelines: Sequence[str],
    proc_config: Optional[ProcessingConfig] = None,
    aug_config: Optional[AugmentationConfig] = None,
    pca_mode: str = "compare",  # "none", "pca_only", "compare"
    pca_n_components: Union[int, float] = DEFAULT_PCA_VARIANCE,
    cv_enabled: bool = True,
    cv_folds: int = CV_FOLDS,
    test_size: float = TEST_SIZE,
    vocab_size: int = VOCAB_SIZE,
    random_state: int = RANDOM_STATE,
    output_dir: str = OUTPUT_DIR,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """
    Runs end-to-end independent training & evaluation for selected pipelines
    with a shared train/test split and zero data leakage.
    """
    proc_cfg = proc_config or ProcessingConfig()
    aug_cfg = aug_config or AugmentationConfig(enabled=False)

    os.makedirs(output_dir, exist_ok=True)
    models_dir = os.path.join(output_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    def log(msg: str) -> None:
        if log_cb:
            log_cb(msg)

    specs = [get_pipeline_spec(name) for name in selected_pipelines]
    if not specs:
        raise ValueError("Please select at least one pipeline to train.")

    feature_types = sorted({s["features"] for s in specs})
    log(f"Dataset size: {len(image_paths)} images | Test split: {test_size:.0%}")
    log(
        f"Augmentation: {'ON (' + str(aug_cfg.copies_per_image) + 'x train-only)' if aug_cfg.enabled else 'OFF'}"
    )
    log(f"PCA Mode: {pca_mode} (components={pca_n_components})")
    log(f"Cross-Validation: {'Stratified ' + str(cv_folds) + '-Fold' if cv_enabled else 'OFF'}")

    # 1) Shared stratified split BEFORE any augmentation or feature fitting
    indices = np.arange(len(image_paths))
    train_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=random_state, stratify=y
    )
    log(f"Shared split -> Train: {len(train_idx)} orig images | Test: {len(test_idx)} images (untouched)")

    # 2) Pre-extract raw features/tensors per index (augmented copies isolated per index)
    aug_indices = None if cv_enabled else set(int(i) for i in train_idx)
    orig_cache, aug_cache = _prepare_feature_cache(
        image_paths,
        feature_types,
        proc_cfg,
        aug_cfg,
        augment_indices=aug_indices,
        progress_cb=progress_cb,
        log_cb=log_cb,
        cancel_event=cancel_event,
    )

    classical_modes: List[bool]
    if pca_mode == "none":
        classical_modes = [False]
    elif pca_mode == "pca_only":
        classical_modes = [True]
    else:
        classical_modes = [False, True]

    run_plan: List[Tuple[Dict[str, Any], bool]] = []
    for spec in specs:
        if spec.get("is_cnn"):
            # CNN works directly on spatial RGB tensors; PCA does not apply
            run_plan.append((spec, False))
        else:
            for use_pca in classical_modes:
                run_plan.append((spec, use_pca))

    total_runs = len(run_plan)
    records: List[Dict[str, Any]] = []
    trained_bundles: Dict[str, Dict[str, Any]] = {}
    split_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[Any]]] = {}

    for run_idx, (spec, use_pca) in enumerate(run_plan, start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Training cancelled by user.")

        ft = spec["features"]
        orig_feats = orig_cache[ft]
        aug_feats = aug_cache[ft]

        if ft not in split_cache:
            split_cache[ft] = _build_matrices_for_split(
                ft, orig_feats, aug_feats, y, train_idx, test_idx, vocab_size, random_state
            )
        X_train, y_train, X_test, y_test, kmeans = split_cache[ft]

        variant_label = f"{spec['name']} [PCA]" if use_pca else spec["name"]
        if progress_cb:
            frac = 0.25 + 0.72 * ((run_idx - 1) / max(1, total_runs))
            progress_cb(frac, f"Training {variant_label} ({run_idx}/{total_runs})...")

        dim_desc = f"{X_train.shape[1:]}" if spec.get("is_cnn") else f"{X_train.shape[1]}"
        log(f"\n--- Training {variant_label} (Train samples: {len(y_train)}, Input: {dim_desc}) ---")

        res = _fit_and_eval_once(
            spec,
            X_train,
            y_train,
            X_test,
            y_test,
            use_pca=use_pca,
            pca_n_components=pca_n_components,
            random_state=random_state,
            log_cb=log_cb,
        )

        cv_res: Dict[str, Any] = {
            "cv_folds": 0,
            "cv_acc_scores": [],
            "cv_f1_scores": [],
            "cv_acc_mean": None,
            "cv_acc_std": None,
            "cv_f1_mean": None,
            "cv_f1_std": None,
        }
        if cv_enabled:
            log(f"Running {cv_folds}-fold leak-free Cross-Validation for {variant_label}...")
            cv_res = _run_cross_validation(
                spec,
                orig_feats,
                aug_feats,
                y,
                cv_folds=cv_folds,
                vocab_size=vocab_size,
                use_pca=use_pca,
                pca_n_components=pca_n_components,
                random_state=random_state,
                cancel_event=cancel_event,
            )

        safe_name = _safe_filename(variant_label)
        bundle_path = os.path.join(models_dir, f"{safe_name}.joblib")

        if spec.get("is_cnn"):
            keras_path = os.path.join(models_dir, f"{safe_name}.keras")
            save_cnn_model(res["model"], keras_path)
            bundle = {
                "name": variant_label,
                "base_name": spec["name"],
                "use_pca": False,
                "features": "CNN",
                "is_cnn": True,
                "keras_model_path": keras_path,
                "img_size": CNN_IMG_SIZE,
                "categories": CATEGORIES,
                "proc_config": proc_cfg.to_dict(),
                "accuracy": res["accuracy"],
                "f1_score": res["f1_score"],
            }
        else:
            bundle = {
                "name": variant_label,
                "base_name": spec["name"],
                "use_pca": use_pca,
                "features": ft,
                "is_cnn": False,
                "model": res["model"],
                "scaler": res["scaler"],
                "pca": res["pca"],
                "kmeans": kmeans,
                "categories": CATEGORIES,
                "proc_config": proc_cfg.to_dict(),
                "accuracy": res["accuracy"],
                "f1_score": res["f1_score"],
            }

        joblib.dump(bundle, bundle_path)
        trained_bundles[variant_label] = bundle

        record = {
            "Pipeline": variant_label,
            "BasePipeline": spec["name"],
            "Features": ft,
            "IsOriginal": spec["is_original"],
            "IsCNN": bool(spec.get("is_cnn", False)),
            "PCA": use_pca,
            "OriginalDim": res["original_dim"],
            "FeatureDim": res["feature_dim"],
            "PCAExplainedVar": round(res["pca_explained_variance"] * 100.0, 2),
            "Accuracy": round(res["accuracy"] * 100.0, 2),
            "Precision": round(res["precision"] * 100.0, 2),
            "Recall": round(res["recall"] * 100.0, 2),
            "F1-Score": round(res["f1_score"] * 100.0, 2),
            "CV_Acc_Mean": round(cv_res["cv_acc_mean"] * 100.0, 2) if cv_res["cv_acc_mean"] is not None else None,
            "CV_Acc_Std": round(cv_res["cv_acc_std"] * 100.0, 2) if cv_res["cv_acc_std"] is not None else None,
            "CV_F1_Mean": round(cv_res["cv_f1_mean"] * 100.0, 2) if cv_res["cv_f1_mean"] is not None else None,
            "CV_F1_Std": round(cv_res["cv_f1_std"] * 100.0, 2) if cv_res["cv_f1_std"] is not None else None,
            "TrainTime_s": round(res["train_time_s"], 4),
            "PredTime_ms": round(res["pred_time_ms"], 2),
            "PerImage_ms": round(res["per_image_ms"], 3),
            "ConfusionMatrix": res["confusion_matrix"],
            "ClassificationReport": res["classification_report_text"],
            "BundlePath": bundle_path,
        }
        records.append(record)

        cv_str = (
            f" | CV Acc: {record['CV_Acc_Mean']:.2f}% ± {record['CV_Acc_Std']:.2f}%"
            if record["CV_Acc_Mean"] is not None
            else ""
        )
        log(
            f"Done {variant_label}: Acc={record['Accuracy']:.2f}%, "
            f"F1={record['F1-Score']:.2f}%, "
            f"Train={record['TrainTime_s']:.3f}s, Pred={record['PredTime_ms']:.2f}ms{cv_str}"
        )

    results_df = pd.DataFrame(records).sort_values(by="F1-Score", ascending=False).reset_index(drop=True)

    csv_cols = [
        "Pipeline",
        "BasePipeline",
        "Features",
        "PCA",
        "OriginalDim",
        "FeatureDim",
        "PCAExplainedVar",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "CV_Acc_Mean",
        "CV_Acc_Std",
        "CV_F1_Mean",
        "CV_F1_Std",
        "TrainTime_s",
        "PredTime_ms",
        "PerImage_ms",
    ]
    results_df[csv_cols].to_csv(os.path.join(output_dir, "results.csv"), index=False)

    best_name = str(results_df.loc[0, "Pipeline"])
    best_bundle = trained_bundles[best_name]
    joblib.dump(best_bundle, os.path.join(output_dir, "best_model.joblib"))

    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_size": len(image_paths),
        "train_orig_size": int(len(train_idx)),
        "train_effective_size": int(len(train_idx) * (1 + aug_cfg.copies_per_image if aug_cfg.enabled else 1)),
        "test_size": int(len(test_idx)),
        "augmentation": aug_cfg.to_dict(),
        "preprocessing": proc_cfg.to_dict(),
        "pca_mode": pca_mode,
        "pca_n_components": pca_n_components,
        "cv_enabled": cv_enabled,
        "cv_folds": cv_folds if cv_enabled else 0,
        "best_model": best_name,
        "records": records,
    }

    with open(os.path.join(output_dir, "experiment_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if progress_cb:
        progress_cb(1.0, f"Completed! Best model: {best_name}")

    return summary


def load_saved_experiment(output_dir: str = OUTPUT_DIR) -> Optional[Dict[str, Any]]:
    """Loads saved experiment results from disk if present."""
    json_path = os.path.join(output_dir, "experiment_results.json")
    if not os.path.isfile(json_path):
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def list_saved_models(output_dir: str = OUTPUT_DIR) -> Dict[str, str]:
    """Returns mapping of {display_name: joblib_path} for all saved independent models."""
    models: Dict[str, str] = {}
    exp = load_saved_experiment(output_dir)
    if exp and "records" in exp:
        for rec in exp["records"]:
            bpath = rec.get("BundlePath")
            if bpath and os.path.isfile(bpath):
                models[rec["Pipeline"]] = bpath

    best_path = os.path.join(output_dir, "best_model.joblib")
    if os.path.isfile(best_path) and not models:
        try:
            b = joblib.load(best_path)
            models[b.get("name", "Best Model")] = best_path
        except Exception:
            pass

    models_dir = os.path.join(output_dir, "models")
    if os.path.isdir(models_dir):
        for fname in sorted(os.listdir(models_dir)):
            if fname.endswith(".joblib"):
                fpath = os.path.join(models_dir, fname)
                if fpath not in models.values():
                    try:
                        b = joblib.load(fpath)
                        models[b.get("name", fname)] = fpath
                    except Exception:
                        pass
    return models


# ---------------------------------------------------------------------------
# Single Image Prediction with Confidence (Independent per model)
# ---------------------------------------------------------------------------
def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def predict_single_image(
    image_or_path: Union[str, np.ndarray],
    bundle: Dict[str, Any],
    loaded_keras_model: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Predicts Rock / Paper / Scissors for a single image using ONE independent model bundle.
    Supports both classical ML bundles and independent TensorFlow/Keras CNN bundles.
    """
    t0 = time.perf_counter()

    if isinstance(image_or_path, str):
        image = cv2.imread(image_or_path)
    else:
        image = image_or_path

    if image is None:
        raise ValueError(f"Could not read image: {image_or_path}")

    proc_cfg = ProcessingConfig.from_dict(bundle.get("proc_config"))
    ft = bundle["features"]
    categories = bundle.get("categories", CATEGORIES)

    # Independent CNN branch
    if bundle.get("is_cnn") or ft == "CNN":
        keras_model = loaded_keras_model or bundle.get("_keras_model")
        if keras_model is None:
            keras_path = bundle.get("keras_model_path")
            if not keras_path or not os.path.isfile(keras_path):
                raise FileNotFoundError(f"CNN model file not found: {keras_path}")
            keras_model = load_cnn_model(keras_path)
            bundle["_keras_model"] = keras_model

        img_size = tuple(bundle.get("img_size", CNN_IMG_SIZE))
        tensor = prepare_cnn_image(image, img_size, proc_cfg)
        if tensor is None:
            raise ValueError("Failed preparing image for CNN.")
        batch = np.expand_dims(tensor, axis=0)
        preds, probs_mat = predict_cnn_batch(keras_model, batch)
        label_idx = int(preds[0])
        probs = probs_mat[0]
        probabilities = {cat: float(probs[i]) for i, cat in enumerate(categories)}
        confidence = float(np.max(probs))
        inference_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "predicted_class": categories[label_idx],
            "confidence": confidence,
            "probabilities": probabilities,
            "inference_time_ms": float(inference_ms),
            "model_name": bundle.get("name", "CNN (TensorFlow/Keras)"),
        }

    # Classical CV + ML branch
    if ft in FIXED_LENGTH_FEATURES:
        vec = extract_single_fixed_feature(image, ft, proc_cfg)
    else:
        detector = create_detector(ft)
        descriptors = extract_descriptors(image, detector, ft, proc_cfg)
        vec = None if descriptors is None else encode_bovw(descriptors, bundle["kmeans"])

    if vec is None:
        raise ValueError("Feature extraction failed for input image.")

    X = vec.reshape(1, -1)
    if bundle.get("scaler") is not None:
        X = bundle["scaler"].transform(X)
    if bundle.get("pca") is not None:
        X = bundle["pca"].transform(X)

    model = bundle["model"]
    label_idx = int(model.predict(X)[0])
    predicted_class = categories[label_idx]

    probabilities = None
    confidence = None

    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(X)[0]
            probabilities = {cat: float(probs[i]) for i, cat in enumerate(categories)}
            confidence = float(np.max(probs))
        except Exception:
            probabilities = None
            confidence = None
    elif hasattr(model, "decision_function"):
        try:
            dec = model.decision_function(X)
            if dec.ndim == 2 and dec.shape[1] == len(categories):
                probs = _softmax(dec[0])
                probabilities = {cat: float(probs[i]) for i, cat in enumerate(categories)}
                confidence = float(np.max(probs))
        except Exception:
            pass

    inference_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities,
        "inference_time_ms": float(inference_ms),
        "model_name": bundle.get("name", "Unknown"),
    }
