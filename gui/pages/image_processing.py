"""
Image Processing & Visual Detection Page:
- Preprocessing filters: Grayscale, Gaussian Blur, Thresholding, Canny Edge Detection
- Visual Computer Vision detectors: Contours, Harris Corner Detection, Enhanced SIFT Keypoints
"""

import os
import random
from tkinter import filedialog
from typing import Optional

import cv2
import customtkinter as ctk
import numpy as np

from feature_extraction import detect_and_draw_sift
from gui.state import AppState
from gui.theme import COLORS, FONT_SMALL, FONT_SUBTITLE
from gui.widgets import ImagePreviewBox, PageHeader, SectionCard
from image_processing import (
    ProcessingConfig,
    detect_hand_contours,
    detect_harris_corners,
    process_image_pipeline,
)


class ImageProcessingPage(ctk.CTkScrollableFrame):
    MODES = ["Filters", "Contours", "Harris Corners", "SIFT Keypoints"]

    def __init__(self, master, state: AppState, **kwargs):
        super().__init__(master, fg_color=COLORS["bg_main"], **kwargs)
        self.state = state
        self.current_image: Optional[np.ndarray] = None
        self.current_name: str = ""

        PageHeader(
            self,
            title="Image Processing & Visual Detection",
            subtitle="Preview Grayscale, Gaussian Blur, Thresholding, Canny, Contours, Harris Corners & SIFT.",
        ).pack(fill="x", padx=24, pady=(18, 12))

        # Top toolbar
        top_bar = SectionCard(self)
        top_bar.pack(fill="x", padx=24, pady=(0, 14))
        btn_row = ctk.CTkFrame(top_bar, fg_color="transparent")
        btn_row.pack(fill="x", padx=14, pady=10)

        ctk.CTkButton(
            btn_row, text="Random Sample", fg_color=COLORS["bg_card_alt"],
            hover_color=COLORS["border"], command=self._load_random
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            btn_row, text="Choose Image...", fg_color=COLORS["bg_card_alt"],
            hover_color=COLORS["border"], command=self._browse_image
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            btn_row, text="Reset", width=80, fg_color=COLORS["bg_card_alt"],
            hover_color=COLORS["border"], command=self._reset_filters
        ).pack(side="left")

        self.save_status_lbl = ctk.CTkLabel(btn_row, text="", font=FONT_SMALL, text_color=COLORS["success"])
        self.save_status_lbl.pack(side="right", padx=10)

        ctk.CTkButton(
            btn_row, text="Save for Training", fg_color=COLORS["success"],
            hover_color=COLORS["success_hover"], text_color="#0B1120",
            font=("Segoe UI", 12, "bold"), command=self._save_to_state
        ).pack(side="right")

        # Main 2-column workspace: Controls | Side-by-Side Preview
        split = ctk.CTkFrame(self, fg_color="transparent")
        split.pack(fill="x", padx=24, pady=(0, 24))
        split.grid_columnconfigure(0, weight=1)
        split.grid_columnconfigure(1, weight=2)

        controls_card = SectionCard(split, title="Preprocessing Filters")
        controls_card.grid(row=0, column=0, padx=(0, 8), sticky="nsew")
        ctrl = ctk.CTkFrame(controls_card, fg_color="transparent")
        ctrl.pack(fill="both", expand=True, padx=14, pady=(0, 14))

        # 1. Grayscale
        self.var_gray = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            ctrl, text="1. Grayscale", variable=self.var_gray,
            font=FONT_SUBTITLE, command=self._on_filter_change
        ).pack(anchor="w", pady=(6, 12))

        # 2. Gaussian Blur
        self.var_gauss = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(
            ctrl, text="2. Gaussian Blur", variable=self.var_gauss,
            font=FONT_SUBTITLE, command=self._on_filter_change
        ).pack(anchor="w", pady=(6, 2))
        self.gauss_k_lbl = ctk.CTkLabel(ctrl, text="Kernel: 5x5", font=FONT_SMALL, text_color=COLORS["text_secondary"])
        self.gauss_k_lbl.pack(anchor="w")
        self.slider_gauss_k = ctk.CTkSlider(ctrl, from_=3, to=15, number_of_steps=6, command=self._on_slider)
        self.slider_gauss_k.set(5)
        self.slider_gauss_k.pack(fill="x", pady=(0, 10))

        # 3. Thresholding
        self.var_thresh = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(
            ctrl, text="3. Thresholding", variable=self.var_thresh,
            font=FONT_SUBTITLE, command=self._on_filter_change
        ).pack(anchor="w", pady=(6, 4))
        self.thresh_method = ctk.CTkOptionMenu(
            ctrl,
            values=["otsu_inv", "otsu", "binary", "binary_inv", "adaptive_mean", "adaptive_gaussian"],
            fg_color=COLORS["bg_card_alt"],
            button_color=COLORS["accent"],
            command=lambda _v: self._on_filter_change(),
        )
        self.thresh_method.set("otsu_inv")
        self.thresh_method.pack(fill="x", pady=(0, 4))
        self.thresh_val_lbl = ctk.CTkLabel(ctrl, text="Threshold: 127", font=FONT_SMALL, text_color=COLORS["text_secondary"])
        self.thresh_val_lbl.pack(anchor="w")
        self.slider_thresh_val = ctk.CTkSlider(ctrl, from_=0, to=255, number_of_steps=51, command=self._on_slider)
        self.slider_thresh_val.set(127)
        self.slider_thresh_val.pack(fill="x", pady=(0, 10))

        # 4. Canny Edge Detection
        self.var_canny = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(
            ctrl, text="4. Canny Edges", variable=self.var_canny,
            font=FONT_SUBTITLE, command=self._on_filter_change
        ).pack(anchor="w", pady=(6, 2))
        self.canny_lbl = ctk.CTkLabel(ctrl, text="T1=50, T2=150", font=FONT_SMALL, text_color=COLORS["text_secondary"])
        self.canny_lbl.pack(anchor="w")
        self.slider_canny1 = ctk.CTkSlider(ctrl, from_=0, to=250, number_of_steps=50, command=self._on_slider)
        self.slider_canny1.set(50)
        self.slider_canny1.pack(fill="x", pady=(0, 4))
        self.slider_canny2 = ctk.CTkSlider(ctrl, from_=10, to=350, number_of_steps=68, command=self._on_slider)
        self.slider_canny2.set(150)
        self.slider_canny2.pack(fill="x", pady=(0, 4))

        # Right side: Mode Switcher + Clean Side-by-Side Previews
        preview_card = SectionCard(split, title="Preview & Visual CV")
        preview_card.grid(row=0, column=1, padx=(8, 0), sticky="nsew")

        mode_row = ctk.CTkFrame(preview_card, fg_color="transparent")
        mode_row.pack(fill="x", padx=14, pady=(0, 8))
        self.mode_var = ctk.StringVar(value="Filters")
        self.mode_seg = ctk.CTkSegmentedButton(
            mode_row,
            values=self.MODES,
            variable=self.mode_var,
            command=lambda _v: self._update_preview(),
        )
        self.mode_seg.pack(fill="x")

        compare_row = ctk.CTkFrame(preview_card, fg_color="transparent")
        compare_row.pack(fill="both", expand=True, padx=14, pady=(4, 16))
        compare_row.grid_columnconfigure(0, weight=1)
        compare_row.grid_columnconfigure(1, weight=1)

        self.orig_box = ImagePreviewBox(compare_row, title="Original Image", preview_size=(300, 300))
        self.orig_box.grid(row=0, column=0, padx=(0, 6), sticky="nsew")

        self.proc_box = ImagePreviewBox(compare_row, title="Processed Output", preview_size=(300, 300))
        self.proc_box.grid(row=0, column=1, padx=(6, 0), sticky="nsew")

        self.state.on_data_changed_cbs.append(self._on_dataset_loaded)
        self._on_dataset_loaded()

    def _on_dataset_loaded(self) -> None:
        if self.current_image is None:
            path = self.state.selected_sample_path or (self.state.image_paths[0] if self.state.image_paths else None)
            if path and os.path.isfile(path):
                self._load_path(path)

    def _load_random(self) -> None:
        if not self.state.image_paths:
            return
        self._load_path(random.choice(self.state.image_paths))

    def _browse_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.webp")],
        )
        if path:
            self._load_path(path)

    def _load_path(self, path: str) -> None:
        img = cv2.imread(path)
        if img is None:
            return
        self.current_image = img
        self.current_name = os.path.basename(path)
        self.state.selected_sample_path = path
        self._update_preview()

    def _reset_filters(self) -> None:
        self.var_gray.set(True)
        self.var_gauss.set(False)
        self.var_thresh.set(False)
        self.var_canny.set(False)
        self.slider_gauss_k.set(5)
        self.thresh_method.set("otsu_inv")
        self.slider_thresh_val.set(127)
        self.slider_canny1.set(50)
        self.slider_canny2.set(150)
        self.mode_var.set("Filters")
        self.save_status_lbl.configure(text="")
        self._update_preview()

    def _build_config(self) -> ProcessingConfig:
        k = int(round(self.slider_gauss_k.get()))
        if k % 2 == 0:
            k += 1
        return ProcessingConfig(
            use_grayscale=bool(self.var_gray.get()),
            use_gaussian=bool(self.var_gauss.get()),
            gaussian_kernel=k,
            use_threshold=bool(self.var_thresh.get()),
            threshold_method=self.thresh_method.get(),
            threshold_value=int(round(self.slider_thresh_val.get())),
            use_canny=bool(self.var_canny.get()),
            canny_threshold1=int(round(self.slider_canny1.get())),
            canny_threshold2=int(round(self.slider_canny2.get())),
        )

    def _on_slider(self, _val) -> None:
        self._on_filter_change()

    def _on_filter_change(self) -> None:
        if self.mode_var.get() != "Filters":
            self.mode_var.set("Filters")
        self._update_preview()

    def _save_to_state(self) -> None:
        self.state.proc_config = self._build_config()
        self.save_status_lbl.configure(text="Saved for training!")

    def _update_preview(self) -> None:
        cfg = self._build_config()
        self.gauss_k_lbl.configure(text=f"Kernel: {cfg.gaussian_kernel}x{cfg.gaussian_kernel}")
        self.thresh_val_lbl.configure(text=f"Threshold: {cfg.threshold_value}")
        self.canny_lbl.configure(text=f"T1={cfg.canny_threshold1}, T2={cfg.canny_threshold2}")

        if self.current_image is None:
            return

        h, w = self.current_image.shape[:2]
        self.orig_box.set_image(self.current_image, caption=f"{self.current_name} ({w}x{h})")

        mode = self.mode_var.get()
        if mode == "Contours":
            vis, info = detect_hand_contours(self.current_image)
            caption = f"Contours: {info['contour_count']} | Area: {info['largest_area']:.0f} px"
            self.proc_box.set_image(vis, caption=caption, title="Hand Contours")
        elif mode == "Harris Corners":
            vis, info = detect_harris_corners(self.current_image)
            caption = f"Corners detected: {info['corner_count']}"
            self.proc_box.set_image(vis, caption=caption, title="Harris Corner Detection")
        elif mode == "SIFT Keypoints":
            vis, info = detect_and_draw_sift(self.current_image, cfg if cfg.has_active_filters() else None)
            tag = "RootSIFT" if info["rootsift"] else "SIFT"
            caption = f"{tag}: {info['keypoints']} keypoints (dim {info['descriptor_shape'][1]})"
            self.proc_box.set_image(vis, caption=caption, title="Enhanced SIFT Keypoints")
        else:
            processed, steps = process_image_pipeline(self.current_image, cfg)
            active_names = " -> ".join(s[0] for s in steps[1:]) or "None"
            self.proc_box.set_image(processed, caption=active_names, title="Processed Output")
