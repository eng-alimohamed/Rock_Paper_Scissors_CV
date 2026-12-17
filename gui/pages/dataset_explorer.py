"""
Dataset Explorer Page: Load folder/ZIP dataset, inspect class counts, browse images,
view image metadata, and preview leak-free train-only data augmentations.
"""

import os
from tkinter import filedialog, messagebox
from typing import List

import cv2
import customtkinter as ctk

from augmentation import AugmentationConfig, preview_augmentations
from config import CATEGORIES, DISPLAY_NAMES
from gui.state import AppState
from gui.theme import CHART_PALETTE, COLORS, FONT_BODY, FONT_MONO, FONT_SMALL, create_dark_figure, style_dark_axes
from gui.widgets import DarkChartFrame, ImagePreviewBox, PageHeader, SectionCard, cv2_to_ctk_image


class DatasetExplorerPage(ctk.CTkScrollableFrame):
    PAGE_SIZE = 12

    def __init__(self, master, state: AppState, **kwargs):
        super().__init__(master, fg_color=COLORS["bg_main"], **kwargs)
        self.state = state
        self.filtered_indices: List[int] = []
        self.current_page = 0
        self._thumb_refs: List[ctk.CTkImage] = []

        PageHeader(
            self,
            title="Dataset Explorer",
            subtitle="Load Rock / Paper / Scissors dataset, inspect class balance, browse samples & preview augmentations",
        ).pack(fill="x", padx=20, pady=(16, 12))

        # Dataset Source Bar
        src_card = SectionCard(self, title="Dataset Source")
        src_card.pack(fill="x", padx=20, pady=(0, 12))

        src_row = ctk.CTkFrame(src_card, fg_color="transparent")
        src_row.pack(fill="x", padx=14, pady=(0, 12))

        self.path_entry = ctk.CTkEntry(
            src_row,
            fg_color=COLORS["bg_input"],
            border_color=COLORS["border"],
            text_color=COLORS["text_primary"],
            font=FONT_BODY,
        )
        self.path_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.path_entry.insert(0, self.state.data_path)

        ctk.CTkButton(
            src_row, text="Folder...", width=90, fg_color=COLORS["bg_card_alt"],
            hover_color=COLORS["border"], command=self._browse_folder
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            src_row, text="ZIP...", width=75, fg_color=COLORS["bg_card_alt"],
            hover_color=COLORS["border"], command=self._browse_zip
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            src_row, text="Load Dataset", width=120, fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"], text_color="#0B1120",
            font=("Segoe UI", 12, "bold"), command=self._load_clicked
        ).pack(side="left", padx=(6, 0))

        # Top split: Distribution Chart + Selected Image & Metadata
        top_split = ctk.CTkFrame(self, fg_color="transparent")
        top_split.pack(fill="x", padx=20, pady=(0, 12))
        top_split.grid_columnconfigure(0, weight=1)
        top_split.grid_columnconfigure(1, weight=1)

        self.chart_frame = DarkChartFrame(top_split, height=270)
        self.chart_frame.grid(row=0, column=0, padx=(0, 8), sticky="nsew")

        meta_card = SectionCard(top_split, title="Selected Sample Inspector")
        meta_card.grid(row=0, column=1, padx=(8, 0), sticky="nsew")

        inspector_body = ctk.CTkFrame(meta_card, fg_color="transparent")
        inspector_body.pack(fill="both", expand=True, padx=14, pady=(0, 12))

        self.selected_preview = ImagePreviewBox(inspector_body, title="Selected Image", preview_size=(180, 180))
        self.selected_preview.pack(side="left", padx=(0, 12), pady=4)

        right_meta = ctk.CTkFrame(inspector_body, fg_color="transparent")
        right_meta.pack(side="left", fill="both", expand=True)

        self.meta_box = ctk.CTkTextbox(
            right_meta,
            height=150,
            fg_color=COLORS["bg_card_alt"],
            border_color=COLORS["border"],
            border_width=1,
            font=FONT_MONO,
            text_color=COLORS["text_primary"],
        )
        self.meta_box.pack(fill="both", expand=True, pady=(4, 8))
        self.meta_box.configure(state="disabled")

        ctk.CTkButton(
            right_meta,
            text="Preview Train-Only Augmentations",
            fg_color=COLORS["secondary"],
            hover_color="#6366F1",
            command=self._preview_aug,
        ).pack(fill="x")

        # Augmentation Preview Strip
        self.aug_card = SectionCard(self, title="Data Augmentation Preview (Applied Strictly to Training Split Only)")
        self.aug_card.pack(fill="x", padx=20, pady=(0, 12))
        self.aug_strip = ctk.CTkFrame(self.aug_card, fg_color="transparent")
        self.aug_strip.pack(fill="x", padx=14, pady=(0, 12))
        self.aug_boxes: List[ImagePreviewBox] = []
        for i in range(4):
            self.aug_strip.grid_columnconfigure(i, weight=1)
            box = ImagePreviewBox(self.aug_strip, title=f"Augmented #{i + 1}", preview_size=(145, 145))
            box.grid(row=0, column=i, padx=5, pady=4, sticky="nsew")
            self.aug_boxes.append(box)

        # Gallery Card
        gallery_card = SectionCard(self, title="Image Browser (Click an image to inspect)")
        gallery_card.pack(fill="x", padx=20, pady=(0, 20))

        ctrl_row = ctk.CTkFrame(gallery_card, fg_color="transparent")
        ctrl_row.pack(fill="x", padx=14, pady=(0, 8))

        ctk.CTkLabel(ctrl_row, text="Filter Class:", font=FONT_BODY, text_color=COLORS["text_secondary"]).pack(side="left")
        self.filter_var = ctk.StringVar(value="All")
        self.filter_seg = ctk.CTkSegmentedButton(
            ctrl_row,
            values=["All", "Paper", "Rock", "Scissors"],
            variable=self.filter_var,
            command=lambda _v: self._apply_filter(),
        )
        self.filter_seg.pack(side="left", padx=10)

        self.page_lbl = ctk.CTkLabel(ctrl_row, text="Page 0/0", font=FONT_SMALL, text_color=COLORS["text_secondary"])
        self.page_lbl.pack(side="right", padx=8)

        ctk.CTkButton(ctrl_row, text="Next >", width=75, fg_color=COLORS["bg_card_alt"], command=self._next_page).pack(side="right", padx=3)
        ctk.CTkButton(ctrl_row, text="< Prev", width=75, fg_color=COLORS["bg_card_alt"], command=self._prev_page).pack(side="right", padx=3)

        self.grid_frame = ctk.CTkFrame(gallery_card, fg_color="transparent")
        self.grid_frame.pack(fill="x", padx=14, pady=(0, 14))
        for col in range(6):
            self.grid_frame.grid_columnconfigure(col, weight=1, uniform="gal")

        self.state.on_data_changed_cbs.append(self.refresh)
        self.refresh()

    def _browse_folder(self) -> None:
        folder = filedialog.askdirectory(title="Select Dataset Folder")
        if folder:
            self.path_entry.delete(0, "end")
            self.path_entry.insert(0, folder)

    def _browse_zip(self) -> None:
        zfile = filedialog.askopenfilename(title="Select Dataset ZIP", filetypes=[("ZIP files", "*.zip")])
        if zfile:
            self.path_entry.delete(0, "end")
            self.path_entry.insert(0, zfile)

    def _load_clicked(self) -> None:
        path = self.path_entry.get().strip()
        try:
            self.state.load_dataset(path)
        except Exception as exc:
            messagebox.showerror("Dataset Load Error", str(exc))

    def refresh(self) -> None:
        self.path_entry.delete(0, "end")
        self.path_entry.insert(0, self.state.data_path)

        summary = self.state.dataset_summary
        if not summary:
            self.chart_frame.clear("Load a dataset to view class distribution.")
            self.filtered_indices = []
            self._render_gallery()
            return

        counts = summary["class_counts"]
        fig = create_dark_figure(figsize=(4.5, 2.5))
        ax = fig.add_subplot(111)
        style_dark_axes(ax)
        names = [DISPLAY_NAMES[c] for c in CATEGORIES]
        vals = [counts[c] for c in CATEGORIES]
        bars = ax.bar(names, vals, color=CHART_PALETTE[:3], width=0.5)
        ax.set_title(f"Class Counts (Total: {summary['total_images']})")
        ax.set_ylabel("Count")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, str(v),
                    ha="center", va="bottom", color=COLORS["text_primary"], fontsize=9)
        fig.tight_layout()
        self.chart_frame.render_figure(fig)

        self._apply_filter()
        if self.state.selected_sample_path and os.path.isfile(self.state.selected_sample_path):
            self._inspect_path(self.state.selected_sample_path)
        elif self.state.image_paths:
            self._inspect_path(self.state.image_paths[0])

    def _apply_filter(self) -> None:
        if self.state.labels is None:
            self.filtered_indices = []
        else:
            choice = self.filter_var.get().lower()
            if choice == "all":
                self.filtered_indices = list(range(len(self.state.image_paths)))
            else:
                target_idx = CATEGORIES.index(choice)
                self.filtered_indices = [
                    i for i, lbl in enumerate(self.state.labels) if int(lbl) == target_idx
                ]
        self.current_page = 0
        self._render_gallery()

    def _prev_page(self) -> None:
        if self.current_page > 0:
            self.current_page -= 1
            self._render_gallery()

    def _next_page(self) -> None:
        total_pages = max(1, (len(self.filtered_indices) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        if self.current_page + 1 < total_pages:
            self.current_page += 1
            self._render_gallery()

    def _render_gallery(self) -> None:
        for child in self.grid_frame.winfo_children():
            child.destroy()
        self._thumb_refs.clear()

        if not self.filtered_indices:
            self.page_lbl.configure(text="Page 0/0")
            ctk.CTkLabel(self.grid_frame, text="No images to display.", text_color=COLORS["text_muted"]).grid(row=0, column=0, pady=20)
            return

        total_pages = max(1, (len(self.filtered_indices) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        self.page_lbl.configure(text=f"Page {self.current_page + 1}/{total_pages} ({len(self.filtered_indices)} imgs)")

        start = self.current_page * self.PAGE_SIZE
        end = min(start + self.PAGE_SIZE, len(self.filtered_indices))

        for slot, data_idx in enumerate(self.filtered_indices[start:end]):
            path = self.state.image_paths[data_idx]
            cls_name = DISPLAY_NAMES[CATEGORIES[int(self.state.labels[data_idx])]]
            img = cv2.imread(path)
            if img is None:
                continue
            ctk_img = cv2_to_ctk_image(img, (110, 110))
            self._thumb_refs.append(ctk_img)

            r, c = divmod(slot, 6)
            tile = ctk.CTkButton(
                self.grid_frame,
                image=ctk_img,
                text=f"{cls_name}\n{os.path.basename(path)[:14]}",
                compound="top",
                fg_color=COLORS["bg_card_alt"],
                hover_color=COLORS["border"],
                text_color=COLORS["text_primary"],
                font=FONT_SMALL,
                corner_radius=8,
                command=lambda p=path, cl=cls_name: self._inspect_path(p, cl),
            )
            tile.grid(row=r, column=c, padx=4, pady=4, sticky="nsew")

    def _inspect_path(self, path: str, class_label: str = "") -> None:
        self.state.selected_sample_path = path
        img = cv2.imread(path)
        if img is None:
            return

        if not class_label and path in self.state.image_paths and self.state.labels is not None:
            idx = self.state.image_paths.index(path)
            class_label = DISPLAY_NAMES[CATEGORIES[int(self.state.labels[idx])]]

        h, w = img.shape[:2]
        ch = img.shape[2] if img.ndim == 3 else 1
        size_kb = os.path.getsize(path) / 1024.0
        self.selected_preview.set_image(img, caption=f"{w}x{h} | {class_label}")

        info = (
            f"File  : {os.path.basename(path)}\n"
            f"Class : {class_label or 'External'}\n"
            f"Shape : {w} x {h} x {ch}\n"
            f"Size  : {size_kb:.1f} KB\n"
            f"Path  : {path}"
        )
        self.meta_box.configure(state="normal")
        self.meta_box.delete("1.0", "end")
        self.meta_box.insert("1.0", info)
        self.meta_box.configure(state="disabled")

        self._preview_aug()

    def _preview_aug(self) -> None:
        path = self.state.selected_sample_path
        if not path or not os.path.isfile(path):
            return
        img = cv2.imread(path)
        if img is None:
            return
        cfg = self.state.aug_config
        aug_cfg = AugmentationConfig(
            enabled=True,
            horizontal_flip=cfg.horizontal_flip,
            max_rotation_deg=cfg.max_rotation_deg,
            brightness_delta=cfg.brightness_delta,
            contrast_delta=cfg.contrast_delta,
            zoom_range=cfg.zoom_range,
            gaussian_noise_std=cfg.gaussian_noise_std,
            seed=cfg.seed,
        )
        samples = preview_augmentations(img, aug_cfg, count=4)
        for box, (title, aug_img) in zip(self.aug_boxes, samples):
            box.set_image(aug_img, caption="Train-only sample", title=title)
