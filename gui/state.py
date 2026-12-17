"""
Shared application state across all GUI pages.
"""

from dataclasses import dataclass, field
import os
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from augmentation import AugmentationConfig
from config import DEFAULT_DATA_PATH, OUTPUT_DIR
from dataset_utils import find_dataset_root, get_dataset_summary, list_images, prepare_dataset_folder
from evaluation import list_saved_models, load_saved_experiment
from image_processing import ProcessingConfig


@dataclass
class AppState:
    data_path: str = DEFAULT_DATA_PATH
    dataset_root: Optional[str] = None
    image_paths: List[str] = field(default_factory=list)
    labels: Optional[np.ndarray] = None
    dataset_summary: Optional[Dict[str, Any]] = None

    proc_config: ProcessingConfig = field(default_factory=ProcessingConfig)
    aug_config: AugmentationConfig = field(default_factory=AugmentationConfig)

    selected_sample_path: Optional[str] = None
    experiment_results: Optional[Dict[str, Any]] = None
    saved_models: Dict[str, str] = field(default_factory=dict)

    navigate_cb: Optional[Callable[[str], None]] = None
    on_data_changed_cbs: List[Callable[[], None]] = field(default_factory=list)
    on_results_changed_cbs: List[Callable[[], None]] = field(default_factory=list)

    def load_dataset(self, path: Optional[str] = None) -> Dict[str, Any]:
        target = path or self.data_path
        prepared = prepare_dataset_folder(target)
        root = find_dataset_root(prepared)
        paths, y = list_images(root)

        self.data_path = target
        self.dataset_root = root
        self.image_paths = paths
        self.labels = y
        self.dataset_summary = get_dataset_summary(paths, y)
        if paths and not self.selected_sample_path:
            self.selected_sample_path = paths[0]

        for cb in self.on_data_changed_cbs:
            cb()
        return self.dataset_summary

    def refresh_saved_results(self) -> None:
        self.experiment_results = load_saved_experiment(OUTPUT_DIR)
        self.saved_models = list_saved_models(OUTPUT_DIR)
        for cb in self.on_results_changed_cbs:
            cb()

    def try_auto_init(self) -> None:
        if os.path.exists(self.data_path):
            try:
                self.load_dataset(self.data_path)
            except Exception:
                pass
        self.refresh_saved_results()
