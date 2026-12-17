"""
Home & Dataset Page: Simple project overview, key metrics, dataset loader,
and clean class-filtered image browser.
"""

import os
from tkinter import filedialog, messagebox
from typing import List

import cv2
import customtkinter as ctk

from config import CATEGORIES, DISPLAY_NAMES
from gui.state import AppState
from gui.theme import COLORS, FONT_BODY, FONT_CARD_TITLE, FONT_SMALL
from gui.widgets import PageHeader, SectionCard, cv2_to_ctk_image


class DashboardPage(ctk.CTkScrollableFrame):
    PAGE_SIZE = 8

    def __init__(self, master, state: AppState, **kwargs):
        super().__init__(master, fg_color=COLORS["bg_main"], **kwargs)
        self.state = state
        self.filtered_indices: List[int] = []
        self.current_page = 0
        self._thumb_refs: List[ctk.CTkImage] = []

        PageHeader(
            self,
            title="Rock Paper Scissors Classifier",
            subtitle="Classical Computer Vision & Machine Learning — Project Overview & Dataset",
        ).pack(fill="x", padx=24, pady=(18, 12))

        # 3 Clean Summary Cards
        kpi_row = ctk.CTkFrame(self, fg_color="transparent")
        kpi_row.pack(fill="x", padx=24, pady=(0, 14))
        for col in range(3):
            kpi_row.grid_columnconfigure(col, weight=1, uniform="kpi")

        self.card_dataset = self._make_summary_card(kpi_row, "Dataset", "--", "No dataset loaded", COLORS["accent"], 0)
        self.card_models = self._make_summary_card(kpi_row, "Trained Models", "0", "Ready to train", COLORS["secondary"], 1)
        self.card_best = self._make_summary_card(kpi_row, "Best Accuracy / F1", "--", "No evaluation yet", COLORS["success"], 2)

        # Dataset Source + Image Browser
        browser_card = SectionCard(self, title="Dataset & Sample Images")
        browser_card.pack(fill="x", padx=24, pady=(0, 14))

        src_row = ctk.CTkFrame(browser_card, fg_color="transparent")
        src_row.pack(fill="x", padx=16, pady=(0, 10))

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
            src_row, text="Folder...", width=85, fg_color=COLORS["bg_card_alt"],
            hover_color=COLORS["border"], command=self._browse_folder
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            src_row, text="ZIP...", width=65, fg_color=COLORS["bg_card_alt"],
            hover_color=COLORS["border"], command=self._browse_zip
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            src_row, text="Load", width=85, fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"], text_color="#0B1120",
            font=("Segoe UI", 12, "bold"), command=self._load_clicked
        ).pack(side="left", padx=(6, 0))

        # Filter & Pagination row
        ctrl_row = ctk.CTkFrame(browser_card, fg_color="transparent")
        ctrl_row.pack(fill="x", padx=16, pady=(0, 10))

        self.filter_var = ctk.StringVar(value="All")
        self.filter_seg = ctk.CTkSegmentedButton(
            ctrl_row,
            values=["All", "Paper", "Rock", "Scissors"],
            variable=self.filter_var,
            command=lambda _v: self._apply_filter(),
        )
        self.filter_seg.pack(side="left")

        self.selected_lbl = ctk.CTkLabel(
            ctrl_row, text="", font=FONT_SMALL, text_color=COLORS["accent"]
        )
        self.selected_lbl.pack(side="left", padx=14)

        self.page_lbl = ctk.CTkLabel(ctrl_row, text="0/0", font=FONT_SMALL, text_color=COLORS["text_secondary"])
        self.page_lbl.pack(side="right", padx=8)
        ctk.CTkButton(
            ctrl_row, text="Next >", width=70, fg_color=COLORS["bg_card_alt"],
            hover_color=COLORS["border"], command=self._next_page
        ).pack(side="right", padx=3)
        ctk.CTkButton(
            ctrl_row, text="< Prev", width=70, fg_color=COLORS["bg_card_alt"],
            hover_color=COLORS["border"], command=self._prev_page
        ).pack(side="right", padx=3)

        # Clean 4x2 Thumbnail Grid
        self.grid_frame = ctk.CTkFrame(browser_card, fg_color="transparent")
        self.grid_frame.pack(fill="x", padx=16, pady=(0, 16))
        for col in range(4):
            self.grid_frame.grid_columnconfigure(col, weight=1, uniform="gal")

        # Quick Navigation Strip
        nav_card = SectionCard(self, title="Quick Workflow")
        nav_card.pack(fill="x", padx=24, pady=(0, 24))
        nav_row = ctk.CTkFrame(nav_card, fg_color="transparent")
        nav_row.pack(fill="x", padx=16, pady=(2, 14))
        for col in range(3):
            nav_row.grid_columnconfigure(col, weight=1)

        actions = [
            ("1. Image Processing", "Image Processing", COLORS["bg_card_alt"], COLORS["text_primary"]),
            ("2. Models & Results", "Models & Results", COLORS["accent"], "#0B1120"),
            ("3. Classify Image", "Classify Image", COLORS["success"], "#0B1120"),
        ]
        for idx, (label, target, fg, tc) in enumerate(actions):
            ctk.CTkButton(
                nav_row,
                text=label,
                height=38,
                fg_color=fg,
                hover_color=COLORS["accent_hover"] if fg == COLORS["accent"] else (COLORS["success_hover"] if fg == COLORS["success"] else COLORS["border"]),
                text_color=tc,
                font=("Segoe UI", 12, "bold"),
                command=lambda t=target: self._go(t),
            ).grid(row=0, column=idx, padx=6, sticky="ew")

        self.state.on_data_changed_cbs.append(self.refresh)
        self.state.on_results_changed_cbs.append(self.refresh)
        self.refresh()

    def _make_summary_card(self, parent, title: str, value: str, detail: str, accent: str, col: int):
        card = ctk.CTkFrame(
            parent, fg_color=COLORS["bg_card"], corner_radius=12,
            border_width=1, border_color=COLORS["border"],
        )
        padx = (0, 8) if col == 0 else ((8, 0) if col == 2 else 8)
        card.grid(row=0, column=col, padx=padx, sticky="nsew")

        ctk.CTkFrame(card, fg_color=accent, height=3, corner_radius=2).pack(fill="x", padx=14, pady=(10, 6))
        ctk.CTkLabel(card, text=title, font=FONT_SMALL, text_color=COLORS["text_secondary"], anchor="w").pack(fill="x", padx=14)
        val_lbl = ctk.CTkLabel(card, text=value, font=("Segoe UI", 22, "bold"), text_color=COLORS["text_primary"], anchor="w")
        val_lbl.pack(fill="x", padx=14, pady=(2, 2))
        det_lbl = ctk.CTkLabel(card, text=detail, font=FONT_SMALL, text_color=COLORS["text_muted"], anchor="w")
        det_lbl.pack(fill="x", padx=14, pady=(0, 12))
        return (val_lbl, det_lbl)

    def _go(self, page_name: str) -> None:
        if self.state.navigate_cb:
            self.state.navigate_cb(page_name)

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
        try:
            self.state.load_dataset(self.path_entry.get().strip())
        except Exception as exc:
            messagebox.showerror("Dataset Load Error", str(exc))

    def refresh(self) -> None:
        self.path_entry.delete(0, "end")
        self.path_entry.insert(0, self.state.data_path)

        summary = self.state.dataset_summary
        if summary:
            counts = summary["class_counts"]
            detail = " · ".join(f"{DISPLAY_NAMES[k]}: {v}" for k, v in counts.items())
            self.card_dataset[0].configure(text=f"{summary['total_images']} Images")
            self.card_dataset[1].configure(text=detail)
        else:
            self.card_dataset[0].configure(text="0 Images")
            self.card_dataset[1].configure(text="Load a folder or ZIP dataset")

        exp = self.state.experiment_results
        if exp and exp.get("records"):
            recs = exp["records"]
            best = max(recs, key=lambda r: r.get("F1-Score", 0))
            self.card_models[0].configure(text=f"{len(recs)} Trained")
            self.card_models[1].configure(text="Independent CV & CNN Models")
            self.card_best[0].configure(text=f"{best['Accuracy']:.2f}%")
            self.card_best[1].configure(text=f"{best['Pipeline']} (F1: {best['F1-Score']:.2f}%)")
        else:
            self.card_models[0].configure(text="0 Trained")
            self.card_models[1].configure(text="Open 'Models & Results' to train")
            self.card_best[0].configure(text="--")
            self.card_best[1].configure(text="No saved results yet")

        self._apply_filter()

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
            self.page_lbl.configure(text="0/0")
            ctk.CTkLabel(self.grid_frame, text="No images loaded.", text_color=COLORS["text_muted"]).grid(row=0, column=0, pady=20)
            return

        total_pages = max(1, (len(self.filtered_indices) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        self.page_lbl.configure(text=f"Page {self.current_page + 1}/{total_pages}")

        start = self.current_page * self.PAGE_SIZE
        end = min(start + self.PAGE_SIZE, len(self.filtered_indices))

        for slot, data_idx in enumerate(self.filtered_indices[start:end]):
            path = self.state.image_paths[data_idx]
            cls_name = DISPLAY_NAMES[CATEGORIES[int(self.state.labels[data_idx])]]
            img = cv2.imread(path)
            if img is None:
                continue
            ctk_img = cv2_to_ctk_image(img, (130, 130))
            self._thumb_refs.append(ctk_img)

            r, c = divmod(slot, 4)
            ctk.CTkButton(
                self.grid_frame,
                image=ctk_img,
                text=f"{cls_name}  ({os.path.basename(path)})",
                compound="top",
                fg_color=COLORS["bg_card_alt"],
                hover_color=COLORS["border"],
                text_color=COLORS["text_primary"],
                font=FONT_SMALL,
                corner_radius=8,
                command=lambda p=path, cl=cls_name: self._select_sample(p, cl),
            ).grid(row=r, column=c, padx=5, pady=5, sticky="nsew")

    def _select_sample(self, path: str, class_label: str) -> None:
        self.state.selected_sample_path = path
        self.selected_lbl.configure(text=f"Selected: {class_label} — {os.path.basename(path)}")
