"""
Classify Image Page: Select a local or dataset image, preview preprocessing,
run classification with any trained model, and display clear prediction results.
"""

import os
import random
from tkinter import filedialog, messagebox
from typing import Dict, Optional

import cv2
import customtkinter as ctk
import joblib
import numpy as np

from config import CATEGORIES, DISPLAY_NAMES
from evaluation import predict_single_image
from gui.state import AppState
from gui.theme import COLORS, FONT_BODY, FONT_MONO, FONT_SMALL
from gui.widgets import ImagePreviewBox, PageHeader, SectionCard
from image_processing import ProcessingConfig, process_image_pipeline

CLASS_COLORS = {
    "rock": COLORS["accent"],
    "paper": COLORS["success"],
    "scissors": COLORS["warning"],
}


class ImagePredictionPage(ctk.CTkScrollableFrame):
    def __init__(self, master, state: AppState, **kwargs):
        super().__init__(master, fg_color=COLORS["bg_main"], **kwargs)
        self.state = state
        self.selected_image_path: Optional[str] = None
        self.selected_image: Optional[np.ndarray] = None
        self._loaded_bundle_cache: Dict[str, dict] = {}

        PageHeader(
            self,
            title="Classify Image",
            subtitle="Choose an image and a trained model to classify Rock, Paper, or Scissors.",
        ).pack(fill="x", padx=24, pady=(18, 12))

        # Controls bar
        ctrl_card = SectionCard(self)
        ctrl_card.pack(fill="x", padx=24, pady=(0, 14))

        row = ctk.CTkFrame(ctrl_card, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=12)

        ctk.CTkButton(
            row,
            text="Choose Image...",
            height=36,
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            text_color="#0B1120",
            font=("Segoe UI", 12, "bold"),
            command=self._browse_image,
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            row,
            text="Random Sample",
            height=36,
            fg_color=COLORS["bg_card_alt"],
            hover_color=COLORS["border"],
            command=self._pick_random,
        ).pack(side="left", padx=(0, 6))

        self.sample_filter = ctk.CTkOptionMenu(
            row,
            values=["Any Class", "Paper", "Rock", "Scissors"],
            width=110,
            height=36,
            fg_color=COLORS["bg_card_alt"],
            button_color=COLORS["border"],
            button_hover_color=COLORS["accent_hover"],
        )
        self.sample_filter.set("Any Class")
        self.sample_filter.pack(side="left", padx=(0, 16))

        ctk.CTkLabel(row, text="Model:", font=FONT_BODY, text_color=COLORS["text_secondary"]).pack(side="left")
        self.model_menu = ctk.CTkOptionMenu(
            row,
            values=["No trained models found"],
            width=250,
            height=36,
            fg_color=COLORS["bg_card_alt"],
            button_color=COLORS["accent"],
            button_hover_color=COLORS["accent_hover"],
            command=lambda _v: self._run_prediction_if_ready(),
        )
        self.model_menu.pack(side="left", padx=8)

        ctk.CTkButton(
            row,
            text="Classify",
            height=36,
            width=105,
            fg_color=COLORS["success"],
            hover_color=COLORS["success_hover"],
            text_color="#0B1120",
            font=("Segoe UI", 12, "bold"),
            command=self._run_prediction_if_ready,
        ).pack(side="right")

        # Main 2-column content
        split = ctk.CTkFrame(self, fg_color="transparent")
        split.pack(fill="x", padx=24, pady=(0, 24))
        split.grid_columnconfigure(0, weight=1)
        split.grid_columnconfigure(1, weight=1)

        # Left: Image previews
        img_card = SectionCard(split, title="Image Preview")
        img_card.grid(row=0, column=0, padx=(0, 8), sticky="nsew")

        img_wrap = ctk.CTkFrame(img_card, fg_color="transparent")
        img_wrap.pack(fill="both", expand=True, padx=14, pady=(4, 16))
        img_wrap.grid_columnconfigure(0, weight=1)
        img_wrap.grid_columnconfigure(1, weight=1)

        self.orig_preview = ImagePreviewBox(img_wrap, title="Original Image", preview_size=(240, 240))
        self.orig_preview.grid(row=0, column=0, padx=(0, 6), sticky="nsew")

        self.proc_preview = ImagePreviewBox(img_wrap, title="Preprocessed Input", preview_size=(240, 240))
        self.proc_preview.grid(row=0, column=1, padx=(6, 0), sticky="nsew")

        # Right: Prediction output
        res_card = SectionCard(split, title="Prediction Result")
        res_card.grid(row=0, column=1, padx=(8, 0), sticky="nsew")

        res_wrap = ctk.CTkFrame(res_card, fg_color="transparent")
        res_wrap.pack(fill="both", expand=True, padx=16, pady=(4, 16))

        self.badge_frame = ctk.CTkFrame(
            res_wrap,
            fg_color=COLORS["bg_card_alt"],
            corner_radius=12,
            border_width=2,
            border_color=COLORS["border"],
        )
        self.badge_frame.pack(fill="x", pady=(0, 14))

        self.pred_lbl = ctk.CTkLabel(
            self.badge_frame,
            text="Select an Image",
            font=("Segoe UI", 28, "bold"),
            text_color=COLORS["text_muted"],
        )
        self.pred_lbl.pack(pady=(18, 4))

        self.conf_lbl = ctk.CTkLabel(
            self.badge_frame,
            text="Choose an image from your PC or pick a random dataset sample.",
            font=FONT_BODY,
            text_color=COLORS["text_secondary"],
        )
        self.conf_lbl.pack(pady=(0, 18))

        # Clean native probability bars
        probs_box = ctk.CTkFrame(
            res_wrap,
            fg_color=COLORS["bg_card_alt"],
            corner_radius=10,
            border_width=1,
            border_color=COLORS["border"],
        )
        probs_box.pack(fill="x", pady=(0, 12))

        ctk.CTkLabel(
            probs_box,
            text="Class Confidence",
            font=("Segoe UI", 12, "bold"),
            text_color=COLORS["text_primary"],
            anchor="w",
        ).pack(fill="x", padx=14, pady=(12, 8))

        self._prob_rows: Dict[str, tuple] = {}
        for cat in CATEGORIES:
            row_f = ctk.CTkFrame(probs_box, fg_color="transparent")
            row_f.pack(fill="x", padx=14, pady=5)
            row_f.grid_columnconfigure(1, weight=1)

            name_lbl = ctk.CTkLabel(
                row_f,
                text=DISPLAY_NAMES[cat],
                width=70,
                anchor="w",
                font=FONT_BODY,
                text_color=COLORS["text_primary"],
            )
            name_lbl.grid(row=0, column=0, padx=(0, 10))

            bar = ctk.CTkProgressBar(
                row_f,
                height=12,
                corner_radius=6,
                fg_color=COLORS["bg_main"],
                progress_color=CLASS_COLORS.get(cat, COLORS["accent"]),
            )
            bar.set(0.0)
            bar.grid(row=0, column=1, sticky="ew", padx=(0, 10))

            pct_lbl = ctk.CTkLabel(
                row_f,
                text="--",
                width=55,
                anchor="e",
                font=FONT_MONO,
                text_color=COLORS["text_secondary"],
            )
            pct_lbl.grid(row=0, column=2)
            self._prob_rows[cat] = (bar, pct_lbl, name_lbl)

        self.prob_note_lbl = ctk.CTkLabel(
            probs_box,
            text="",
            font=FONT_SMALL,
            text_color=COLORS["text_muted"],
            anchor="w",
        )
        self.prob_note_lbl.pack(fill="x", padx=14, pady=(4, 10))

        self.meta_lbl = ctk.CTkLabel(
            res_wrap,
            text="",
            font=FONT_SMALL,
            text_color=COLORS["text_muted"],
            anchor="w",
        )
        self.meta_lbl.pack(fill="x", pady=(2, 0))

        self.state.on_results_changed_cbs.append(self.refresh_models)
        self.refresh_models()

    def refresh_models(self) -> None:
        self._loaded_bundle_cache.clear()
        models = self.state.saved_models
        if not models:
            self.model_menu.configure(values=["No trained models found"])
            self.model_menu.set("No trained models found")
            return

        names = list(models.keys())
        best = self.state.experiment_results.get("best_model") if self.state.experiment_results else None
        self.model_menu.configure(values=names)
        if best and best in names:
            self.model_menu.set(best)
        else:
            self.model_menu.set(names[0])

        if self.selected_image is not None:
            self._run_prediction_if_ready()

    def _browse_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Image to Classify",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.webp")],
        )
        if path:
            self._load_image_path(path)

    def _pick_random(self) -> None:
        if not self.state.image_paths or self.state.labels is None:
            messagebox.showinfo("Dataset Not Loaded", "Load a dataset on 'Home & Dataset' or choose an image from your PC.")
            return

        choice = self.sample_filter.get().lower()
        if choice == "any class":
            candidates = self.state.image_paths
        else:
            target_idx = CATEGORIES.index(choice)
            candidates = [
                p for p, lbl in zip(self.state.image_paths, self.state.labels) if int(lbl) == target_idx
            ]
        if not candidates:
            candidates = self.state.image_paths
        self._load_image_path(random.choice(candidates))

    def _load_image_path(self, path: str) -> None:
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Image Error", f"Could not read image:\n{path}")
            return
        self.selected_image_path = path
        self.selected_image = img
        self.state.selected_sample_path = path
        h, w = img.shape[:2]
        self.orig_preview.set_image(img, caption=f"{os.path.basename(path)} ({w}x{h})")
        self._run_prediction_if_ready()

    def _get_bundle(self, model_name: str):
        path = self.state.saved_models.get(model_name)
        if not path or not os.path.isfile(path):
            return None
        if model_name not in self._loaded_bundle_cache:
            self._loaded_bundle_cache[model_name] = joblib.load(path)
        return self._loaded_bundle_cache[model_name]

    def _run_prediction_if_ready(self) -> None:
        if self.selected_image is None:
            return

        model_name = self.model_menu.get()
        bundle = self._get_bundle(model_name)
        if bundle is None:
            self.badge_frame.configure(border_color=COLORS["warning"])
            self.pred_lbl.configure(text="No Trained Model", text_color=COLORS["warning"])
            self.conf_lbl.configure(text="Please train a model in 'Models & Results' first.")
            return

        try:
            proc_cfg = ProcessingConfig.from_dict(bundle.get("proc_config"))
            proc_img, _ = process_image_pipeline(self.selected_image, proc_cfg)
            proc_note = "Custom Filters" if proc_cfg.has_active_filters() else "Grayscale"
            self.proc_preview.set_image(proc_img, caption=proc_note)

            result = predict_single_image(self.selected_image, bundle)
        except Exception as exc:
            messagebox.showerror("Prediction Error", str(exc))
            return

        raw_cls = result["predicted_class"].lower()
        disp_cls = DISPLAY_NAMES.get(raw_cls, raw_cls.capitalize())
        conf = result["confidence"]
        ms = result["inference_time_ms"]

        badge_color = CLASS_COLORS.get(raw_cls, COLORS["accent"])
        self.badge_frame.configure(border_color=badge_color)
        self.pred_lbl.configure(text=disp_cls.upper(), text_color=badge_color)

        conf_str = f"{conf * 100:.1f}%" if conf is not None else "N/A"
        self.conf_lbl.configure(text=f"Confidence: {conf_str}")

        probs = result["probabilities"]
        if probs:
            self.prob_note_lbl.configure(text="")
            for cat in CATEGORIES:
                val = float(probs.get(cat, 0.0))
                bar, pct_lbl, name_lbl = self._prob_rows[cat]
                bar.set(max(0.0, min(1.0, val)))
                is_winner = cat == raw_cls
                bar.configure(progress_color=CLASS_COLORS[cat] if is_winner else COLORS["text_muted"])
                pct_lbl.configure(
                    text=f"{val * 100:.1f}%",
                    text_color=COLORS["text_primary"] if is_winner else COLORS["text_secondary"],
                )
                name_lbl.configure(
                    font=("Segoe UI", 12, "bold") if is_winner else FONT_BODY,
                    text_color=CLASS_COLORS[cat] if is_winner else COLORS["text_secondary"],
                )
        else:
            for cat in CATEGORIES:
                bar, pct_lbl, name_lbl = self._prob_rows[cat]
                bar.set(0.0)
                pct_lbl.configure(text="--")
                name_lbl.configure(font=FONT_BODY, text_color=COLORS["text_secondary"])
            self.prob_note_lbl.configure(text="Class probabilities are not exposed by this classifier.")

        pca_txt = "N/A (CNN)" if bundle.get("is_cnn") else ("Yes" if bundle.get("pca") else "No")
        self.meta_lbl.configure(
            text=f"Model: {result['model_name']}  |  Features: {bundle['features']}  |  PCA: {pca_txt}  |  Time: {ms:.1f} ms"
        )
