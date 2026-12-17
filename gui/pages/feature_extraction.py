"""
Feature Extraction Lab: Inspect LBP, HOG, SIFT, ORB, Hu Moments, GLCM,
and PCA explained variance analysis on real images.
"""

import os
import random
from tkinter import filedialog, messagebox
from typing import Optional

import cv2
import customtkinter as ctk
import numpy as np

from feature_extraction import (
    analyze_pca_variance,
    extract_single_fixed_feature,
    inspect_glcm,
    inspect_hog,
    inspect_hu_moments,
    inspect_keypoints,
    inspect_lbp,
)
from gui.state import AppState
from gui.theme import CHART_PALETTE, COLORS, FONT_BODY, FONT_MONO, FONT_SMALL, create_dark_figure, style_dark_axes
from gui.widgets import DarkChartFrame, ImagePreviewBox, PageHeader, SectionCard
from image_processing import ProcessingConfig


class FeatureExtractionPage(ctk.CTkScrollableFrame):
    METHODS = ["LBP", "HOG", "SIFT", "ORB", "Hu Moments", "GLCM", "PCA Analysis"]

    def __init__(self, master, state: AppState, **kwargs):
        super().__init__(master, fg_color=COLORS["bg_main"], **kwargs)
        self.state = state
        self.current_image: Optional[np.ndarray] = None
        self.current_name: str = ""

        PageHeader(
            self,
            title="Feature Extraction Lab",
            subtitle="Inspect LBP, HOG, SIFT, ORB, Hu Moments, GLCM descriptors & PCA variance curves",
        ).pack(fill="x", padx=20, pady=(16, 12))

        # Controls card
        top_card = SectionCard(self)
        top_card.pack(fill="x", padx=20, pady=(0, 12))
        row = ctk.CTkFrame(top_card, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=10)

        ctk.CTkButton(
            row, text="Random Dataset Image", fg_color=COLORS["bg_card_alt"],
            hover_color=COLORS["border"], command=self._load_random
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            row, text="Browse Image...", fg_color=COLORS["bg_card_alt"],
            hover_color=COLORS["border"], command=self._browse_image
        ).pack(side="left", padx=(0, 12))

        self.use_proc_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(
            row,
            text="Apply Saved Image Processing Filters",
            variable=self.use_proc_var,
            command=self._run_inspection,
        ).pack(side="left", padx=8)

        # Method selector
        method_bar = ctk.CTkFrame(self, fg_color="transparent")
        method_bar.pack(fill="x", padx=20, pady=(0, 12))
        self.method_var = ctk.StringVar(value="LBP")
        self.method_seg = ctk.CTkSegmentedButton(
            method_bar,
            values=self.METHODS,
            variable=self.method_var,
            command=lambda _v: self._run_inspection(),
        )
        self.method_seg.pack(fill="x")

        # Visuals row
        vis_row = ctk.CTkFrame(self, fg_color="transparent")
        vis_row.pack(fill="x", padx=20, pady=(0, 12))
        vis_row.grid_columnconfigure(0, weight=1)
        vis_row.grid_columnconfigure(1, weight=1)
        vis_row.grid_columnconfigure(2, weight=2)

        self.orig_box = ImagePreviewBox(vis_row, title="Input Image", preview_size=(220, 220))
        self.orig_box.grid(row=0, column=0, padx=(0, 8), sticky="nsew")

        self.feat_box = ImagePreviewBox(vis_row, title="Feature Map / Keypoints", preview_size=(220, 220))
        self.feat_box.grid(row=0, column=1, padx=8, sticky="nsew")

        self.chart_frame = DarkChartFrame(vis_row, height=300)
        self.chart_frame.grid(row=0, column=2, padx=(8, 0), sticky="nsew")

        # Details card + PCA controls
        details_card = SectionCard(self, title="Extracted Feature Details & Values")
        details_card.pack(fill="x", padx=20, pady=(0, 20))

        self.pca_ctrl_row = ctk.CTkFrame(details_card, fg_color="transparent")
        ctk.CTkLabel(
            self.pca_ctrl_row, text="PCA Feature Source:", font=FONT_BODY, text_color=COLORS["text_secondary"]
        ).pack(side="left", padx=(0, 8))
        self.pca_feat_menu = ctk.CTkOptionMenu(
            self.pca_ctrl_row,
            values=["HOG", "LBP", "GLCM", "COMBINED"],
            fg_color=COLORS["bg_card_alt"],
            button_color=COLORS["accent"],
        )
        self.pca_feat_menu.set("HOG")
        self.pca_feat_menu.pack(side="left", padx=(0, 10))
        ctk.CTkButton(
            self.pca_ctrl_row,
            text="Compute PCA Variance Curve (Dataset Sample)",
            fg_color=COLORS["accent"],
            text_color="#0B1120",
            font=("Segoe UI", 12, "bold"),
            command=self._run_pca_analysis,
        ).pack(side="left")

        self.details_box = ctk.CTkTextbox(
            details_card,
            height=150,
            fg_color=COLORS["bg_card_alt"],
            border_color=COLORS["border"],
            border_width=1,
            font=FONT_MONO,
            text_color=COLORS["text_primary"],
        )
        self.details_box.pack(fill="x", padx=14, pady=(4, 14))
        self.details_box.configure(state="disabled")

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
        self._run_inspection()

    def _set_details(self, text: str) -> None:
        self.details_box.configure(state="normal")
        self.details_box.delete("1.0", "end")
        self.details_box.insert("1.0", text)
        self.details_box.configure(state="disabled")

    def _run_inspection(self) -> None:
        method = self.method_var.get()

        if method == "PCA Analysis":
            self.pca_ctrl_row.pack(fill="x", padx=14, pady=(0, 8), before=self.details_box)
            self._run_pca_analysis()
            return
        else:
            self.pca_ctrl_row.pack_forget()

        if self.current_image is None:
            return

        proc_cfg = self.state.proc_config if self.use_proc_var.get() else ProcessingConfig()
        self.orig_box.set_image(self.current_image, caption=self.current_name)

        if method == "LBP":
            vis, hist = inspect_lbp(self.current_image, proc_cfg)
            self.feat_box.set_image(vis, caption="LBP Pattern Map", title="LBP Map")
            fig = create_dark_figure(figsize=(5.0, 2.7))
            ax = fig.add_subplot(111)
            style_dark_axes(ax)
            ax.plot(np.arange(len(hist)), hist, color=COLORS["accent"], linewidth=1.2)
            ax.fill_between(np.arange(len(hist)), hist, color=COLORS["accent"], alpha=0.25)
            ax.set_title("LBP Normalized Histogram (256 bins)")
            ax.set_xlabel("Pattern Bin")
            ax.set_ylabel("Frequency")
            fig.tight_layout()
            self.chart_frame.render_figure(fig)
            self._set_details(
                f"Extractor : Local Binary Patterns (P=8, R=1)\n"
                f"Vector Dim: {len(hist)}\n"
                f"Min / Max : {hist.min():.5f} / {hist.max():.5f}\n"
                f"Non-zero  : {int(np.count_nonzero(hist))} / {len(hist)} bins"
            )

        elif method == "HOG":
            vis, vec = inspect_hog(self.current_image, proc_cfg)
            self.feat_box.set_image(vis, caption="HOG Gradients", title="HOG Visualization")
            fig = create_dark_figure(figsize=(5.0, 2.7))
            ax = fig.add_subplot(111)
            style_dark_axes(ax)
            sample = vec[: min(200, len(vec))]
            ax.bar(np.arange(len(sample)), sample, color=COLORS["secondary"], width=1.0)
            ax.set_title(f"HOG Feature Slice (first {len(sample)} of {len(vec)} dims)")
            ax.set_xlabel("Feature Index")
            ax.set_ylabel("Magnitude")
            fig.tight_layout()
            self.chart_frame.render_figure(fig)
            self._set_details(
                f"Extractor : Histogram of Oriented Gradients (9 orient, 16x16 cell, 2x2 block)\n"
                f"Vector Dim: {len(vec)}\n"
                f"Mean / Std: {vec.mean():.4f} / {vec.std():.4f}\n"
                f"L2 Norm   : {float(np.linalg.norm(vec)):.4f}"
            )

        elif method in ("SIFT", "ORB"):
            vis, n_kp, desc_shape = inspect_keypoints(self.current_image, method, proc_cfg)
            self.feat_box.set_image(vis, caption=f"{n_kp} Keypoints Detected", title=f"{method} Keypoints")
            fig = create_dark_figure(figsize=(5.0, 2.7))
            ax = fig.add_subplot(111)
            style_dark_axes(ax)
            ax.bar(["Keypoints", "Descriptor Dim"], [n_kp, desc_shape[1]], color=[COLORS["accent"], COLORS["warning"]], width=0.45)
            ax.set_title(f"{method} Keypoint & Descriptor Summary")
            for i, v in enumerate([n_kp, desc_shape[1]]):
                ax.text(i, v + 5, str(v), ha="center", color=COLORS["text_primary"], fontsize=10)
            fig.tight_layout()
            self.chart_frame.render_figure(fig)
            self._set_details(
                f"Extractor        : {method} + Bag of Visual Words (K-Means)\n"
                f"Keypoints Found  : {n_kp}\n"
                f"Descriptor Matrix: {desc_shape[0]} x {desc_shape[1]}\n"
                f"Note             : Vocabulary is learned strictly on training descriptors during training."
            )

        elif method == "Hu Moments":
            silhouette, hu_dict = inspect_hu_moments(self.current_image, proc_cfg)
            self.feat_box.set_image(silhouette, caption="Segmented Hand Silhouette", title="Shape Mask")
            fig = create_dark_figure(figsize=(5.0, 2.7))
            ax = fig.add_subplot(111)
            style_dark_axes(ax)
            names = list(hu_dict.keys())
            vals = list(hu_dict.values())
            ax.bar(names, vals, color=CHART_PALETTE[:7], width=0.55)
            ax.set_title("Log-Transformed Hu Invariant Moments")
            ax.set_ylabel("-sign(h) * log10(|h|)")
            fig.tight_layout()
            self.chart_frame.render_figure(fig)
            lines = ["Extractor : 7 Hu Invariant Shape Moments (log-transformed)"]
            lines.extend(f"  {k}: {v:.6f}" for k, v in hu_dict.items())
            self._set_details("\n".join(lines))

        elif method == "GLCM":
            quant_vis, summary, raw_vec = inspect_glcm(self.current_image, proc_cfg)
            self.feat_box.set_image(quant_vis, caption="64-Level Quantized Gray", title="GLCM Input")
            fig = create_dark_figure(figsize=(5.0, 2.7))
            ax = fig.add_subplot(111)
            style_dark_axes(ax)
            props = list(summary.keys())
            vals = list(summary.values())
            ax.barh(props, vals, color=COLORS["success"], height=0.55)
            ax.set_title("GLCM Mean Texture Properties (64 levels, d=[1,3,5])")
            ax.set_xlabel("Mean Value")
            fig.tight_layout()
            self.chart_frame.render_figure(fig)
            lines = [
                f"Extractor : Gray-Level Co-occurrence Matrix (Vector Dim = {len(raw_vec)})",
                "Mean values across distances [1, 3, 5] and angles [0, 45, 90, 135]:",
            ]
            lines.extend(f"  {k:<14}: {v:.6f}" for k, v in summary.items())
            self._set_details("\n".join(lines))

    def _run_pca_analysis(self) -> None:
        if not self.state.image_paths:
            self.chart_frame.clear("Load a dataset first to compute PCA variance analysis.")
            self._set_details("No dataset loaded. Open Dataset Explorer to load images.")
            return

        ft = self.pca_feat_menu.get()
        proc_cfg = self.state.proc_config if self.use_proc_var.get() else ProcessingConfig()
        paths = self.state.image_paths
        # Sample evenly across classes up to 150 images for responsive live exploration
        step = max(1, len(paths) // 150)
        sample_paths = paths[::step][:150]

        vecs = []
        for p in sample_paths:
            v = extract_single_fixed_feature(p, ft, proc_cfg)
            if v is not None:
                vecs.append(v)

        if len(vecs) < 5:
            messagebox.showwarning("PCA Analysis", "Not enough valid samples for PCA analysis.")
            return

        X = np.vstack(vecs).astype(np.float32)
        from sklearn.preprocessing import StandardScaler
        X_scaled = StandardScaler().fit_transform(X)
        analysis = analyze_pca_variance(X_scaled, max_components=min(60, X.shape[1]))

        comps = analysis["components"]
        cum = analysis["cumulative_variance"] * 100.0

        fig = create_dark_figure(figsize=(5.0, 2.7))
        ax = fig.add_subplot(111)
        style_dark_axes(ax)
        ax.plot(comps, cum, marker="o", markersize=3, color=COLORS["accent"], linewidth=2, label="Cumulative Variance (%)")
        ax.axhline(95, color=COLORS["success"], linestyle="--", linewidth=1.2, label="95% Target")
        ax.axhline(90, color=COLORS["warning"], linestyle=":", linewidth=1.2, label="90% Target")
        ax.set_title(f"PCA Cumulative Explained Variance ({ft}, orig dim={X.shape[1]})")
        ax.set_xlabel("Number of Principal Components")
        ax.set_ylabel("Cumulative Variance (%)")
        ax.set_ylim(0, 105)
        ax.legend(facecolor=COLORS["bg_card"], edgecolor=COLORS["border"], labelcolor=COLORS["text_primary"], fontsize=8)
        fig.tight_layout()
        self.chart_frame.render_figure(fig)

        n90 = int(np.searchsorted(cum, 90.0) + 1) if cum[-1] >= 90.0 else len(comps)
        n95 = int(np.searchsorted(cum, 95.0) + 1) if cum[-1] >= 95.0 else len(comps)
        self._set_details(
            f"PCA Variance Analysis on {len(vecs)} sampled images ({ft})\n"
            f"Original Feature Dimension : {X.shape[1]}\n"
            f"Components for >=90% var   : {n90}\n"
            f"Components for >=95% var   : {n95}\n"
            f"Variance at {len(comps)} comps    : {cum[-1]:.2f}%"
        )
