"""
Model Comparison Page: Real graphical comparisons across pipelines, PCA Before vs After,
Cross-Validation mean +/- std, Training/Prediction times, Confusion Matrix & full table.
"""

import os
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List

import customtkinter as ctk
import numpy as np
import pandas as pd

from config import CATEGORIES, DISPLAY_NAMES
from gui.state import AppState
from gui.theme import CHART_PALETTE, COLORS, FONT_BODY, FONT_MONO, FONT_SMALL, create_dark_figure, style_dark_axes
from gui.widgets import DarkChartFrame, PageHeader, SectionCard


class ModelComparisonPage(ctk.CTkScrollableFrame):
    CHART_MODES = [
        "Metrics Overview",
        "PCA Before vs After",
        "Train & Prediction Time",
        "Cross-Validation (Mean ± Std)",
    ]

    def __init__(self, master, state: AppState, **kwargs):
        super().__init__(master, fg_color=COLORS["bg_main"], **kwargs)
        self.state = state
        self._current_fig = None

        PageHeader(
            self,
            title="Model Comparison & Analytics",
            subtitle="Real experimental metrics, PCA Before/After impact, Cross-Validation, Latency & Confusion Matrices",
        ).pack(fill="x", padx=20, pady=(16, 12))

        # Top control bar
        bar = SectionCard(self)
        bar.pack(fill="x", padx=20, pady=(0, 12))
        bar_row = ctk.CTkFrame(bar, fg_color="transparent")
        bar_row.pack(fill="x", padx=14, pady=10)

        self.chart_mode_var = ctk.StringVar(value="Metrics Overview")
        self.chart_seg = ctk.CTkSegmentedButton(
            bar_row,
            values=self.CHART_MODES,
            variable=self.chart_mode_var,
            command=lambda _v: self._render_main_chart(),
        )
        self.chart_seg.pack(side="left", fill="x", expand=True, padx=(0, 10))

        ctk.CTkButton(
            bar_row,
            text="Export Chart PNG...",
            width=145,
            fg_color=COLORS["bg_card_alt"],
            hover_color=COLORS["border"],
            command=self._export_chart,
        ).pack(side="right")

        # Main Comparison Chart
        self.main_chart = DarkChartFrame(self, height=340)
        self.main_chart.pack(fill="x", padx=20, pady=(0, 12))

        # Middle split: Confusion Matrix + Classification Report
        mid_row = ctk.CTkFrame(self, fg_color="transparent")
        mid_row.pack(fill="x", padx=20, pady=(0, 12))
        mid_row.grid_columnconfigure(0, weight=1)
        mid_row.grid_columnconfigure(1, weight=1)

        cm_card = SectionCard(mid_row, title="Confusion Matrix Inspector")
        cm_card.grid(row=0, column=0, padx=(0, 8), sticky="nsew")

        sel_row = ctk.CTkFrame(cm_card, fg_color="transparent")
        sel_row.pack(fill="x", padx=14, pady=(0, 6))
        ctk.CTkLabel(sel_row, text="Model:", font=FONT_BODY, text_color=COLORS["text_secondary"]).pack(side="left")
        self.model_menu = ctk.CTkOptionMenu(
            sel_row,
            values=["No models trained"],
            fg_color=COLORS["bg_card_alt"],
            button_color=COLORS["accent"],
            command=lambda _v: self._render_model_detail(),
        )
        self.model_menu.pack(side="left", fill="x", expand=True, padx=(8, 0))

        self.cm_chart = DarkChartFrame(cm_card, height=270)
        self.cm_chart.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        rep_card = SectionCard(mid_row, title="Per-Class Classification Report")
        rep_card.grid(row=0, column=1, padx=(8, 0), sticky="nsew")
        self.report_box = ctk.CTkTextbox(
            rep_card,
            height=300,
            fg_color=COLORS["bg_card_alt"],
            border_color=COLORS["border"],
            border_width=1,
            font=FONT_MONO,
            text_color=COLORS["text_primary"],
        )
        self.report_box.pack(fill="both", expand=True, padx=14, pady=(4, 14))
        self.report_box.configure(state="disabled")

        # Results Table
        tbl_card = SectionCard(self, title="Complete Comparison Table (Real Measured Results)")
        tbl_card.pack(fill="x", padx=20, pady=(0, 20))

        tbl_wrap = ctk.CTkFrame(tbl_card, fg_color=COLORS["bg_card_alt"], corner_radius=8)
        tbl_wrap.pack(fill="x", padx=14, pady=(4, 14))

        self._setup_treeview_style()
        cols = (
            "Pipeline",
            "Features",
            "PCA",
            "Dim",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "CV_Acc",
            "Train_s",
            "Pred_ms",
        )
        self.tree = ttk.Treeview(tbl_wrap, columns=cols, show="headings", height=9, style="Dark.Treeview")
        widths = {
            "Pipeline": 220, "Features": 80, "PCA": 55, "Dim": 85,
            "Accuracy": 75, "Precision": 75, "Recall": 70, "F1": 70,
            "CV_Acc": 115, "Train_s": 75, "Pred_ms": 80,
        }
        for col in cols:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=widths[col], anchor="center" if col != "Pipeline" else "w")

        xscroll = ttk.Scrollbar(tbl_wrap, orient="horizontal", command=self.tree.xview)
        self.tree.configure(xscrollcommand=xscroll.set)
        self.tree.pack(fill="x", expand=True, padx=6, pady=(6, 0))
        xscroll.pack(fill="x", padx=6, pady=(0, 6))

        self.state.on_results_changed_cbs.append(self.refresh)
        self.refresh()

    def _setup_treeview_style(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Dark.Treeview",
            background=COLORS["bg_card_alt"],
            foreground=COLORS["text_primary"],
            fieldbackground=COLORS["bg_card_alt"],
            bordercolor=COLORS["border"],
            rowheight=26,
            font=("Segoe UI", 10),
        )
        style.configure(
            "Dark.Treeview.Heading",
            background=COLORS["bg_sidebar"],
            foreground=COLORS["accent"],
            bordercolor=COLORS["border"],
            font=("Segoe UI", 10, "bold"),
        )
        style.map("Dark.Treeview", background=[("selected", COLORS["border"])])

    def _get_records(self) -> List[Dict[str, Any]]:
        exp = self.state.experiment_results
        if not exp or not exp.get("records"):
            return []
        return sorted(exp["records"], key=lambda r: r.get("F1-Score", 0), reverse=True)

    def refresh(self) -> None:
        records = self._get_records()
        for row_id in self.tree.get_children():
            self.tree.delete(row_id)

        if not records:
            self.model_menu.configure(values=["No models trained"])
            self.model_menu.set("No models trained")
            self.main_chart.clear("No trained models yet. Run 'Model Training' to generate real comparison charts.")
            self.cm_chart.clear("No confusion matrix available yet.")
            self._set_report("Run Model Training first to see real evaluation metrics and classification reports.")
            return

        names = [r["Pipeline"] for r in records]
        self.model_menu.configure(values=names)
        self.model_menu.set(names[0])

        for r in records:
            dim_str = f"{r['OriginalDim']}->{r['FeatureDim']}" if r["PCA"] else str(r["FeatureDim"])
            cv_str = (
                f"{r['CV_Acc_Mean']:.1f}±{r['CV_Acc_Std']:.1f}%"
                if r.get("CV_Acc_Mean") is not None
                else "N/A"
            )
            self.tree.insert(
                "",
                "end",
                values=(
                    r["Pipeline"],
                    r["Features"],
                    "Yes" if r["PCA"] else "No",
                    dim_str,
                    f"{r['Accuracy']:.2f}%",
                    f"{r['Precision']:.2f}%",
                    f"{r['Recall']:.2f}%",
                    f"{r['F1-Score']:.2f}%",
                    cv_str,
                    f"{r['TrainTime_s']:.3f}",
                    f"{r['PredTime_ms']:.2f}",
                ),
            )

        self._render_main_chart()
        self._render_model_detail()

    def _render_main_chart(self) -> None:
        records = self._get_records()
        if not records:
            self.main_chart.clear("No trained models yet.")
            return

        mode = self.chart_mode_var.get()
        fig = create_dark_figure(figsize=(9.2, 3.2))

        if mode == "Metrics Overview":
            ax = fig.add_subplot(111)
            style_dark_axes(ax)
            labels = [r["Pipeline"] for r in records]
            x = np.arange(len(labels))
            w = 0.2
            metrics = [
                ("Accuracy", COLORS["accent"]),
                ("Precision", COLORS["secondary"]),
                ("Recall", COLORS["warning"]),
                ("F1-Score", COLORS["success"]),
            ]
            for i, (m_key, color) in enumerate(metrics):
                vals = [r[m_key] for r in records]
                ax.bar(x + (i - 1.5) * w, vals, width=w, label=m_key, color=color)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=8)
            ax.set_ylim(0, 108)
            ax.set_ylabel("Score (%)")
            ax.set_title("Pipeline Comparison: Accuracy, Precision, Recall & F1-Score")
            ax.legend(ncol=4, facecolor=COLORS["bg_card"], edgecolor=COLORS["border"], labelcolor=COLORS["text_primary"], fontsize=8)

        elif mode == "PCA Before vs After":
            by_base: Dict[str, Dict[str, Dict[str, Any]]] = {}
            for r in records:
                base = r.get("BasePipeline", r["Pipeline"].replace(" [PCA]", ""))
                variant = "pca" if r["PCA"] else "raw"
                by_base.setdefault(base, {})[variant] = r

            paired = [(b, d["raw"], d["pca"]) for b, d in by_base.items() if "raw" in d and "pca" in d]
            if not paired:
                self.main_chart.clear(
                    "PCA Before vs After pairs not found.\n"
                    "In Model Training, select 'Compare Before & After' under PCA Mode and retrain."
                )
                return

            ax1 = fig.add_subplot(121)
            ax2 = fig.add_subplot(122)
            style_dark_axes(ax1)
            style_dark_axes(ax2)

            bases = [p[0] for p in paired]
            x = np.arange(len(bases))
            w = 0.35

            f1_before = [p[1]["F1-Score"] for p in paired]
            f1_after = [p[2]["F1-Score"] for p in paired]
            ax1.bar(x - w / 2, f1_before, width=w, label="Before PCA", color=COLORS["accent"])
            ax1.bar(x + w / 2, f1_after, width=w, label="After PCA", color=COLORS["success"])
            ax1.set_xticks(x)
            ax1.set_xticklabels(bases, rotation=18, ha="right", fontsize=8)
            ax1.set_ylim(0, 108)
            ax1.set_ylabel("F1-Score (%)")
            ax1.set_title("F1-Score: Before vs After PCA")
            ax1.legend(facecolor=COLORS["bg_card"], edgecolor=COLORS["border"], labelcolor=COLORS["text_primary"], fontsize=8)

            dim_before = [p[1]["OriginalDim"] for p in paired]
            dim_after = [p[2]["FeatureDim"] for p in paired]
            ax2.bar(x - w / 2, dim_before, width=w, label="Original Dim", color=COLORS["secondary"])
            ax2.bar(x + w / 2, dim_after, width=w, label="PCA Dim", color=COLORS["warning"])
            ax2.set_xticks(x)
            ax2.set_xticklabels(bases, rotation=18, ha="right", fontsize=8)
            ax2.set_ylabel("Feature Count")
            ax2.set_title("Feature Dimensionality Reduction")
            ax2.legend(facecolor=COLORS["bg_card"], edgecolor=COLORS["border"], labelcolor=COLORS["text_primary"], fontsize=8)

        elif mode == "Train & Prediction Time":
            ax1 = fig.add_subplot(121)
            ax2 = fig.add_subplot(122)
            style_dark_axes(ax1)
            style_dark_axes(ax2)

            labels = [r["Pipeline"] for r in records]
            y_pos = np.arange(len(labels))
            train_t = [r["TrainTime_s"] for r in records]
            pred_t = [r["PerImage_ms"] for r in records]

            ax1.barh(y_pos, train_t, color=COLORS["accent"], height=0.55)
            ax1.set_yticks(y_pos)
            ax1.set_yticklabels(labels, fontsize=8)
            ax1.invert_yaxis()
            ax1.set_xlabel("Seconds (s)")
            ax1.set_title("Training Time (s)")

            ax2.barh(y_pos, pred_t, color=COLORS["warning"], height=0.55)
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels(["" for _ in labels])
            ax2.invert_yaxis()
            ax2.set_xlabel("Milliseconds / image (ms)")
            ax2.set_title("Prediction Latency (ms/image)")

        elif mode == "Cross-Validation (Mean ± Std)":
            cv_recs = [r for r in records if r.get("CV_Acc_Mean") is not None]
            if not cv_recs:
                self.main_chart.clear(
                    "Cross-Validation was disabled in the latest run.\n"
                    "Enable Stratified K-Fold CV in Model Training to view Mean ± Std."
                )
                return

            ax = fig.add_subplot(111)
            style_dark_axes(ax)
            labels = [r["Pipeline"] for r in cv_recs]
            x = np.arange(len(labels))
            w = 0.35
            acc_m = [r["CV_Acc_Mean"] for r in cv_recs]
            acc_s = [r["CV_Acc_Std"] for r in cv_recs]
            f1_m = [r["CV_F1_Mean"] for r in cv_recs]
            f1_s = [r["CV_F1_Std"] for r in cv_recs]

            ax.bar(x - w / 2, acc_m, yerr=acc_s, capsize=4, width=w, label="CV Accuracy", color=COLORS["accent"], error_kw={"ecolor": COLORS["text_primary"]})
            ax.bar(x + w / 2, f1_m, yerr=f1_s, capsize=4, width=w, label="CV F1-Score", color=COLORS["success"], error_kw={"ecolor": COLORS["text_primary"]})
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=8)
            ax.set_ylim(0, 108)
            ax.set_ylabel("Score (%)")
            ax.set_title("Leak-Free Stratified K-Fold Cross-Validation (Mean ± Std)")
            ax.legend(facecolor=COLORS["bg_card"], edgecolor=COLORS["border"], labelcolor=COLORS["text_primary"], fontsize=8)

        fig.tight_layout()
        self._current_fig = fig
        self.main_chart.render_figure(fig)

    def _render_model_detail(self) -> None:
        records = self._get_records()
        selected_name = self.model_menu.get()
        rec = next((r for r in records if r["Pipeline"] == selected_name), None)
        if not rec:
            return

        cm = np.array(rec["ConfusionMatrix"])
        fig = create_dark_figure(figsize=(4.2, 3.0))
        ax = fig.add_subplot(111)
        ax.set_facecolor(COLORS["bg_card_alt"])
        im = ax.imshow(cm, cmap="Blues")
        disp = [DISPLAY_NAMES[c] for c in CATEGORIES]
        ax.set_xticks(np.arange(len(disp)))
        ax.set_yticks(np.arange(len(disp)))
        ax.set_xticklabels(disp, color=COLORS["text_primary"], fontsize=9)
        ax.set_yticklabels(disp, color=COLORS["text_primary"], fontsize=9)
        ax.set_xlabel("Predicted", color=COLORS["text_primary"])
        ax.set_ylabel("True", color=COLORS["text_primary"])
        ax.set_title(f"Confusion Matrix\n{selected_name}", color=COLORS["text_primary"], fontsize=10, fontweight="bold")

        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                txt_color = "#0B1120" if cm[i, j] > thresh else "#F1F5F9"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=txt_color, fontsize=11, fontweight="bold")

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        self.cm_chart.render_figure(fig)

        cv_line = (
            f"CV Accuracy : {rec['CV_Acc_Mean']:.2f}% ± {rec['CV_Acc_Std']:.2f}% | "
            f"CV F1: {rec['CV_F1_Mean']:.2f}% ± {rec['CV_F1_Std']:.2f}%"
            if rec.get("CV_Acc_Mean") is not None
            else "CV          : Disabled"
        )
        header = (
            f"Pipeline    : {rec['Pipeline']}\n"
            f"Features    : {rec['Features']} (Dim: {rec['OriginalDim']} -> {rec['FeatureDim']})\n"
            f"PCA         : {'Yes (explained var=' + str(rec['PCAExplainedVar']) + '%)' if rec['PCA'] else 'No'}\n"
            f"Timing      : Train={rec['TrainTime_s']:.4f}s | Test Total={rec['PredTime_ms']:.2f}ms ({rec['PerImage_ms']:.3f}ms/img)\n"
            f"{cv_line}\n"
            f"{'-' * 54}\n"
        )
        self._set_report(header + rec.get("ClassificationReport", ""))

    def _set_report(self, text: str) -> None:
        self.report_box.configure(state="normal")
        self.report_box.delete("1.0", "end")
        self.report_box.insert("1.0", text)
        self.report_box.configure(state="disabled")

    def _export_chart(self) -> None:
        if self._current_fig is None:
            messagebox.showinfo("Export Chart", "No chart available to export yet.")
            return
        path = filedialog.asksaveasfilename(
            title="Save Chart As PNG",
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png")],
        )
        if path:
            self._current_fig.savefig(path, dpi=180, facecolor=COLORS["bg_card"])
            messagebox.showinfo("Exported", f"Chart saved to:\n{path}")
