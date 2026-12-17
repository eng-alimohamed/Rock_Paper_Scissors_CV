"""
Rock / Paper / Scissors image classification.

5 completely independent models (No Model Fusion):
    1. LBP   + SVM (RBF)
    2. SIFT  + KNN (Enhanced RootSIFT + BoVW)
    3. HOG   + Random Forest
    4. ORB   + Logistic Regression
    5. CNN   (TensorFlow / Keras)

Computer Vision processing & visual detection:
- Grayscale, Gaussian Blur, Thresholding, Canny Edge Detection
- Contours (hand boundary detection)
- Harris Corner Detection
- Enhanced SIFT Keypoints visualization

Usage examples:
    python rps_classifier.py --data Data_Vision --no-show
    python rps_classifier.py --data Data_Vision --include-cnn --no-show
    python rps_classifier.py --gui
"""

import argparse
import os
import re
import time

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from augmentation import AugmentationConfig
from config import (
    CATEGORIES,
    CV_FOLDS,
    DEFAULT_PCA_VARIANCE,
    DESCRIPTOR_DIM,
    FIXED_LENGTH_FEATURES,
    HOG_CELLS_PER_BLOCK,
    HOG_ORIENTATIONS,
    HOG_PIXELS_PER_CELL,
    IMAGE_EXTENSIONS,
    IMG_SIZE,
    KEYPOINT_IMG_SIZE,
    MAX_DESCRIPTORS_FOR_KMEANS,
    MAX_KEYPOINTS_PER_IMAGE,
    N_POINTS,
    OUTPUT_DIR,
    RADIUS,
    RANDOM_STATE,
    TEST_SIZE,
    VOCAB_SIZE,
)
from dataset_utils import (
    find_dataset_root,
    list_images as _list_images_quiet,
    prepare_dataset_folder,
)
from evaluation import (
    build_knn,
    build_logistic_regression,
    build_random_forest,
    build_svm,
    predict_single_image,
    run_experiment,
)
from feature_extraction import (
    build_vocabulary,
    create_detector,
    detect_and_draw_sift,
    encode_bovw,
    extract_descriptors,
    extract_hog_features,
    extract_lbp_features,
    extract_raw_features,
)
from image_processing import (
    ProcessingConfig,
    detect_hand_contours,
    detect_harris_corners,
)


# ---------------------------------------------------------------------------
# Dataset listing (keeps original printed summary)
# ---------------------------------------------------------------------------
def list_images(dataset_root):
    """Returns (image_paths, labels) for every readable image in the class folders."""
    image_paths, y = _list_images_quiet(dataset_root)

    print("Number of images:", len(image_paths))
    for i, category in enumerate(CATEGORIES):
        print(f"  {category}: {int(np.sum(y == i))}")

    return image_paths, y


# ---------------------------------------------------------------------------
# Visualization (original plots preserved)
# ---------------------------------------------------------------------------
def show_sample_images(image_paths, y, n_samples=6, show=True):
    """Displays the first few images with their class names."""
    n_samples = min(n_samples, len(image_paths))

    plt.figure(figsize=(12, 4))
    for i in range(n_samples):
        image = cv2.imread(image_paths[i])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        plt.subplot(1, n_samples, i + 1)
        plt.imshow(image)
        plt.title(CATEGORIES[y[i]])
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "sample_images.png"), dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_class_distribution(y, show=True):
    """Bar chart of how many images each class has."""
    counts = [int(np.sum(y == i)) for i in range(len(CATEGORIES))]

    plt.figure(figsize=(6, 4))
    sns.barplot(x=CATEGORIES, y=counts)
    plt.title("Class Distribution")
    plt.ylabel("Number of images")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "class_distribution.png"), dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_confusion_matrix(y_true, y_pred, model_name, show=True):
    """Draws and saves the confusion matrix of one pipeline."""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CATEGORIES,
        yticklabels=CATEGORIES,
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()

    file_name = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
    plt.savefig(os.path.join(OUTPUT_DIR, f"confusion_{file_name}.png"), dpi=150)
    if show:
        plt.show()
    plt.close()


def plot_results_comparison(results_df, show=True):
    """Grouped bar chart comparing all metrics for all pipelines."""
    metric_columns = ["Accuracy", "Precision", "Recall", "F1-Score"]
    plot_df = results_df.melt(
        id_vars="Pipeline",
        value_vars=metric_columns,
        var_name="Metric",
        value_name="Score (%)",
    )

    plt.figure(figsize=(11, 5))
    sns.barplot(data=plot_df, x="Pipeline", y="Score (%)", hue="Metric")
    plt.title("Pipeline Comparison (Feature + Classifier)")
    plt.ylim(0, 100)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "pipeline_comparison.png"), dpi=150)
    if show:
        plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# Original 4 Pipelines (preserved)
# ---------------------------------------------------------------------------
PIPELINES = [
    {"name": "LBP + SVM",                 "features": "LBP",  "builder": build_svm,                 "scale": True},
    {"name": "SIFT + KNN",                "features": "SIFT", "builder": build_knn,                 "scale": True},
    {"name": "HOG + Random Forest",       "features": "HOG",  "builder": build_random_forest,       "scale": False},
    {"name": "ORB + Logistic Regression", "features": "ORB",  "builder": build_logistic_regression, "scale": True},
]


def evaluate_model(model, X_test, y_test):
    """Returns predictions and metrics including macro scores and prediction time."""
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    pred_ms = (time.perf_counter() - t0) * 1000.0

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "Recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "PredTime_ms": pred_ms,
    }
    return y_pred, metrics


# ---------------------------------------------------------------------------
# Single image prediction (backward-compatible)
# ---------------------------------------------------------------------------
def predict_image(image_path, bundle):
    """Predicts the class of one image using a saved pipeline bundle."""
    res = predict_single_image(image_path, bundle)
    return res["predicted_class"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    default_data = "Data_Vision" if os.path.isdir("Data_Vision") else "Data_Vision.zip"
    parser = argparse.ArgumentParser(
        description="Rock-Paper-Scissors classifier: Classical CV + ML & GUI"
    )
    parser.add_argument(
        "--data",
        default=default_data,
        help="Path to the dataset ZIP file or extracted folder",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=VOCAB_SIZE,
        help="Number of visual words for SIFT / ORB (Bag of Visual Words)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not open plot windows (plots are still saved in the outputs folder)",
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Enable train-only data augmentation (zero data leakage)",
    )
    parser.add_argument(
        "--pca",
        action="store_true",
        help="Apply PCA dimensionality reduction",
    )
    parser.add_argument(
        "--compare-pca",
        action="store_true",
        help="Run and compare pipelines both before and after PCA",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=0,
        help="Number of Stratified K-Fold CV splits (e.g. 5). 0 disables CV in CLI.",
    )
    parser.add_argument(
        "--include-cnn",
        action="store_true",
        help="Include the independent 5th model: CNN (TensorFlow/Keras)",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the CustomTkinter Dark Theme GUI",
    )
    return parser.parse_args()


def save_visual_cv_samples(image_path, output_dir=OUTPUT_DIR, show=False):
    """Saves visual inspection samples for Contours, Harris Corners, and SIFT Keypoints."""
    img = cv2.imread(image_path)
    if img is None:
        return

    contours_vis, c_info = detect_hand_contours(img)
    harris_vis, h_info = detect_harris_corners(img)
    sift_vis, s_info = detect_and_draw_sift(img)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    panels = [
        ("Original", cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
        (f"Contours ({c_info['contour_count']})", cv2.cvtColor(contours_vis, cv2.COLOR_BGR2RGB)),
        (f"Harris ({h_info['corner_count']} pts)", cv2.cvtColor(harris_vis, cv2.COLOR_BGR2RGB)),
        (f"SIFT ({s_info['keypoints']} kp)", cv2.cvtColor(sift_vis, cv2.COLOR_BGR2RGB)),
    ]
    for ax, (title, rgb) in zip(axes, panels):
        ax.imshow(rgb)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cv_visual_techniques.png"), dpi=150)
    if show:
        plt.show()
    plt.close()


def main():
    args = parse_args()

    if args.gui:
        from gui.app import launch_gui
        launch_gui()
        return

    show = not args.no_show
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Classes:", CATEGORIES)
    print("LBP neighbors:", N_POINTS)

    data_folder = prepare_dataset_folder(args.data)
    dataset_root = find_dataset_root(data_folder)
    image_paths, y = list_images(dataset_root)

    show_sample_images(image_paths, y, show=show)
    plot_class_distribution(y, show=show)
    save_visual_cv_samples(image_paths[0], output_dir=OUTPUT_DIR, show=show)

    selected = [p["name"] for p in PIPELINES]
    if args.include_cnn:
        selected.append("CNN (TensorFlow/Keras)")

    pca_mode = "compare" if args.compare_pca else ("pca_only" if args.pca else "none")
    aug_cfg = AugmentationConfig(enabled=bool(args.augment), copies_per_image=1)
    cv_enabled = args.cv > 1
    cv_folds = args.cv if cv_enabled else CV_FOLDS

    summary = run_experiment(
        image_paths=image_paths,
        y=y,
        selected_pipelines=selected,
        proc_config=ProcessingConfig(),
        aug_config=aug_cfg,
        pca_mode=pca_mode,
        pca_n_components=DEFAULT_PCA_VARIANCE,
        cv_enabled=cv_enabled,
        cv_folds=cv_folds,
        test_size=TEST_SIZE,
        vocab_size=args.vocab_size,
        random_state=RANDOM_STATE,
        output_dir=OUTPUT_DIR,
        log_cb=lambda m: print(m, flush=True),
    )

    records = summary["records"]
    for rec in records:
        cm = np.array(rec["ConfusionMatrix"])
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CATEGORIES,
            yticklabels=CATEGORIES,
        )
        plt.title(f"Confusion Matrix - {rec['Pipeline']}")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        file_name = re.sub(r"[^a-z0-9]+", "_", rec["Pipeline"].lower()).strip("_")
        plt.savefig(os.path.join(OUTPUT_DIR, f"confusion_{file_name}.png"), dpi=150)
        if show:
            plt.show()
        plt.close()

    results_df = pd.DataFrame(records).sort_values(by="F1-Score", ascending=False).reset_index(drop=True)
    display_cols = ["Pipeline", "Accuracy", "Precision", "Recall", "F1-Score", "TrainTime_s", "PredTime_ms"]
    if cv_enabled:
        display_cols.extend(["CV_Acc_Mean", "CV_Acc_Std"])
    print("\nPipeline Comparison Table")
    print(results_df[display_cols].to_string(index=False))

    plot_results_comparison(results_df, show=show)

    best_name = summary["best_model"]
    best_bundle = joblib.load(os.path.join(OUTPUT_DIR, "best_model.joblib"))
    print(f"\nBest pipeline: {best_name} (saved to {OUTPUT_DIR}/best_model.joblib)")

    example_path = image_paths[0]
    pred_info = predict_single_image(example_path, best_bundle)
    conf_str = f" ({pred_info['confidence'] * 100:.1f}%)" if pred_info["confidence"] is not None else ""
    print(f"Example prediction for {example_path}: {pred_info['predicted_class']}{conf_str}")


if __name__ == "__main__":
    main()
