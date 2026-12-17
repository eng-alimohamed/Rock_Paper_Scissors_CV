"""
Models & Results Page: Clean unified page with two focused views:
1. Results & Comparison (bar chart, Confusion Matrix, core evaluation table)
2. Train Models (non-blocking background training with Augmentation, PCA & CV)
"""

import queue
import threading
from tkinter import messagebox, ttk
from typing import Any, Dict, List

import customtkinter as ctk
import numpy as np

from augmentation import AugmentationConfig
from config import CATEGORIES, CV_FOLDS, DEFAULT_PCA_VARIANCE, DISPLAY_NAMES, OUTPUT_DIR, RANDOM_STATE, TEST_SIZE, VOCAB_SIZE
from evaluation import PIPELINE_REGISTRY, run_experiment
from gui.state import AppState
from gui.theme import COLORS, FONT_BODY, FONT_MONO, FONT_SMALL, create_dark_figure, style_dark_axes
from gui.widgets import DarkChartFrame, PageHeader, SectionCard
from image_processing import ProcessingConfig


class ModelsPage(ctk.CTkScrollableFrame):
    def __init__(self, master, state: AppState, **kwargs):
        super().__init__(master, fg_color=COLORS["bg_main"], **kwargs)
        self.state = state
        self._msg_queue: queue.Queue = queue.Queue()
        self._cancel_event: threading.Event = threading.Event()
        self._is_training = False

        PageHeader(
            self,
            title="Models & Results",
            subtitle="Compare model performance, inspect Confusion Matrices, or train new pipelines.",
        ).pack(fill="x", padx=24, pady=(18, 10))

        # Top mode switcher
        switch_row = ctk.CTkFrame(self, fg_color="transparent")
        switch_row.pack(fill="x", padx=24, pady=(0, 12))

        default_tab = "Results & Comparison" if (state.experiment_results and state.experiment_results.get("records")) else "Train Models"
        self.view_var = ctk.StringVar(value=default_tab)
        self.view_seg = ctk.CTkSegmentedButton(
            switch_row,
            values=["Results & Comparison", "Train Models"],
            variable=self.view_var,
            height=34,
            command=lambda _v: self._switch_view(),
        )
        self.view_seg.pack(side="left")

        # View container
        self.view_host = ctk.CTkFrame(self, fg_color="transparent")
        self.view_host.pack(fill="both", expand=True, padx=24, pady=(0, 24))
        self.view_host.grid_columnconfigure(0, weight=1)

        self.results_view = ctk.CTkFrame(self.view_host, fg_color="transparent")
        self.train_view = ctk.CTkFrame(self.view_host, fg_color="transparent")

        self._build_results_view()
        self._build_train_view()

        self.state.on_results_changed_cbs.append(self.refresh_results)
        self.refresh_results()
        self._switch_view()

    # -----------------------------------------------------------------------
    # View Switching
    # -----------------------------------------------------------------------
    def _switch_view(self) -> None:
        if self.view_var.get() == "Results & Comparison":
            self.train_view.grid_remove()
            self.results_view.grid(row=0, column=0, sticky="nsew")
        else:
            self.results_view.grid_remove()
            self.train_view.grid(row=0, column=0, sticky="nsew")

    # -----------------------------------------------------------------------
    # View 1: Results & Comparison
    # -----------------------------------------------------------------------
    def _build_results_view(self) -> None:
        # Chart Card
        chart_card = SectionCard(self.results_view, title="Model Performance Comparison")
        chart_card.pack(fill="x", pady=(0, 12))

        opt_row = ctk.CTkFrame(chart_card, fg_color="transparent")
        opt_row.pack(fill="x", padx=16, pady=(0, 4))
        self.pca_chart_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(
            opt_row,
            text="Show PCA Before vs After Comparison",
            variable=self.pca_chart_var,
            font=FONT_SMALL,
            command=self._render_main_chart,
        ).pack(side="left")

        self.main_chart = DarkChartFrame(chart_card, height=280)
        self.main_chart.pack(fill="x", padx=10, pady=(0, 10))

        # Middle split: Confusion Matrix + Selected Model Metrics
        mid_row = ctk.CTkFrame(self.results_view, fg_color="transparent")
        mid_row.pack(fill="x", pady=(0, 12))
        mid_row.grid_columnconfigure(0, weight=1)
        mid_row.grid_columnconfigure(1, weight=1)

        cm_card = SectionCard(mid_row, title="Confusion Matrix")
        cm_card.grid(row=0, column=0, padx=(0, 8), sticky="nsew")

        sel_row = ctk.CTkFrame(cm_card, fg_color="transparent")
        sel_row.pack(fill="x", padx=16, pady=(0, 6))
        ctk.CTkLabel(sel_row, text="Model:", font=FONT_BODY, text_color=COLORS["text_secondary"]).pack(side="left")
        self.model_menu = ctk.CTkOptionMenu(
            sel_row,
            values=["No models trained"],
            fg_color=COLORS["bg_card_alt"],
            button_color=COLORS["accent"],
            command=lambda _v: self._render_model_detail(),
        )
        self.model_menu.pack(side="left", fill="x", expand=True, padx=(8, 0))

        self.cm_chart = DarkChartFrame(cm_card, height=250)
        self.cm_chart.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        detail_card = SectionCard(mid_row, title="Selected Model Metrics")
        detail_card.grid(row=0, column=1, padx=(8, 0), sticky="nsew")
        self.metrics_box = ctk.CTkTextbox(
            detail_card,
            height=260,
            fg_color=COLORS["bg_card_alt"],
            border_color=COLORS["border"],
            border_width=1,
            font=FONT_MONO,
            text_color=COLORS["text_primary"],
        )
        self.metrics_box.pack(fill="both", expand=True, padx=14, pady=(4, 14))
        self.metrics_box.configure(state="disabled")

        # Table Card
        tbl_card = SectionCard(self.results_view, title="Evaluation Summary Table")
        tbl_card.pack(fill="x")

        tbl_wrap = ctk.CTkFrame(tbl_card, fg_color=COLORS["bg_card_alt"], corner_radius=8)
        tbl_wrap.pack(fill="x", padx=14, pady=(4, 14))

        self._setup_treeview_style()
        cols = ("Model", "PCA", "Accuracy", "Precision", "Recall", "F1-Score", "CV Score", "Train (s)", "Pred (ms)")
        self.tree = ttk.Treeview(tbl_wrap, columns=cols, show="headings", height=8, style="Dark.Treeview")
        widths = {
            "Model": 230, "PCA": 60, "Accuracy": 80, "Precision": 80,
            "Recall": 75, "F1-Score": 80, "CV Score": 120, "Train (s)": 80, "Pred (ms)": 85,
        }
        for col in cols:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=widths[col], anchor="center" if col != "Model" else "w")

        xscroll = ttk.Scrollbar(tbl_wrap, orient="horizontal", command=self.tree.xview)
        self.tree.configure(xscrollcommand=xscroll.set)
        self.tree.pack(fill="x", expand=True, padx=6, pady=(6, 0))
        xscroll.pack(fill="x", padx=6, pady=(0, 6))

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

    def refresh_results(self) -> None:
        records = self._get_records()
        for row_id in self.tree.get_children():
            self.tree.delete(row_id)

        if not records:
            self.model_menu.configure(values=["No models trained"])
            self.model_menu.set("No models trained")
            self.main_chart.clear("No trained models yet. Switch to 'Train Models' to run training.")
            self.cm_chart.clear("No confusion matrix available.")
            self._set_metrics_text("No trained model selected.")
            return

        names = [r["Pipeline"] for r in records]
        self.model_menu.configure(values=names)
        self.model_menu.set(names[0])

        for r in records:
            cv_str = (
                f"{r['CV_Acc_Mean']:.1f} ± {r['CV_Acc_Std']:.1f}%"
                if r.get("CV_Acc_Mean") is not None
                else "N/A"
            )
            self.tree.insert(
                "",
                "end",
                values=(
                    r["Pipeline"],
                    "Yes" if r["PCA"] else "No",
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

        fig = create_dark_figure(figsize=(8.8, 2.7))

        if self.pca_chart_var.get():
            by_base: Dict[str, Dict[str, Dict[str, Any]]] = {}
            for r in records:
                base = r.get("BasePipeline", r["Pipeline"].replace(" [PCA]", ""))
                by_base.setdefault(base, {})["pca" if r["PCA"] else "raw"] = r
            paired = [(b, d["raw"], d["pca"]) for b, d in by_base.items() if "raw" in d and "pca" in d]
            if not paired:
                self.main_chart.clear("No Before/After PCA pairs found. Train with 'Compare Before & After PCA' enabled.")
                return

            ax = fig.add_subplot(111)
            style_dark_axes(ax)
            bases = [p[0] for p in paired]
            x = np.arange(len(bases))
            w = 0.35
            ax.bar(x - w / 2, [p[1]["F1-Score"] for p in paired], width=w, label="Before PCA", color=COLORS["accent"])
            ax.bar(x + w / 2, [p[2]["F1-Score"] for p in paired], width=w, label="After PCA", color=COLORS["success"])
            ax.set_xticks(x)
            ax.set_xticklabels(bases, rotation=14, ha="right", fontsize=8)
            ax.set_ylim(0, 108)
            ax.set_ylabel("F1-Score (%)")
            ax.set_title("F1-Score: Before vs After PCA")
            ax.legend(facecolor=COLORS["bg_card"], edgecolor=COLORS["border"], labelcolor=COLORS["text_primary"], fontsize=8)
        else:
            ax = fig.add_subplot(111)
            style_dark_axes(ax)
            labels = [r["Pipeline"] for r in records]
            x = np.arange(len(labels))
            w = 0.36
            ax.bar(x - w / 2, [r["Accuracy"] for r in records], width=w, label="Accuracy (%)", color=COLORS["accent"])
            ax.bar(x + w / 2, [r["F1-Score"] for r in records], width=w, label="F1-Score (%)", color=COLORS["success"])
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=8)
            ax.set_ylim(0, 108)
            ax.set_ylabel("Score (%)")
            ax.set_title("Trained Pipelines — Accuracy & F1-Score")
            ax.legend(facecolor=COLORS["bg_card"], edgecolor=COLORS["border"], labelcolor=COLORS["text_primary"], fontsize=8)

        fig.tight_layout()
        self.main_chart.render_figure(fig)

    def _render_model_detail(self) -> None:
        records = self._get_records()
        name = self.model_menu.get()
        rec = next((r for r in records if r["Pipeline"] == name), None)
        if not rec:
            return

        cm = np.array(rec["ConfusionMatrix"])
        fig = create_dark_figure(figsize=(3.8, 2.7))
        ax = fig.add_subplot(111)
        ax.set_facecolor(COLORS["bg_card_alt"])
        ax.imshow(cm, cmap="Blues")
        disp = [DISPLAY_NAMES[c] for c in CATEGORIES]
        ax.set_xticks(np.arange(len(disp)))
        ax.set_yticks(np.arange(len(disp)))
        ax.set_xticklabels(disp, color=COLORS["text_primary"], fontsize=9)
        ax.set_yticklabels(disp, color=COLORS["text_primary"], fontsize=9)
        ax.set_xlabel("Predicted", color=COLORS["text_primary"])
        ax.set_ylabel("True", color=COLORS["text_primary"])

        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                txt_col = "#0B1120" if cm[i, j] > thresh else "#F1F5F9"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=txt_col, fontsize=11, fontweight="bold")

        fig.tight_layout()
        self.cm_chart.render_figure(fig)

        cv_line = (
            f"{rec['CV_Acc_Mean']:.2f}% ± {rec['CV_Acc_Std']:.2f}%"
            if rec.get("CV_Acc_Mean") is not None
            else "Disabled"
        )
        dim_line = (
            "64x64x3 RGB"
            if rec.get("IsCNN") or rec.get("Features") == "CNN"
            else (f"{rec['OriginalDim']} -> {rec['FeatureDim']}" if rec["PCA"] else str(rec["FeatureDim"]))
        )
        pca_line = "N/A (CNN)" if rec.get("IsCNN") or rec.get("Features") == "CNN" else ("Yes" if rec["PCA"] else "No")
        summary_text = (
            f"Model           : {rec['Pipeline']}\n"
            f"Feature Type    : {rec['Features']}\n"
            f"Input Dim       : {dim_line}\n"
            f"PCA Applied     : {pca_line}\n"
            f"--------------------------------------\n"
            f"Accuracy        : {rec['Accuracy']:.2f}%\n"
            f"Precision       : {rec['Precision']:.2f}%\n"
            f"Recall          : {rec['Recall']:.2f}%\n"
            f"F1-Score        : {rec['F1-Score']:.2f}%\n"
            f"Cross-Validation: {cv_line}\n"
            f"--------------------------------------\n"
            f"Training Time   : {rec['TrainTime_s']:.3f} s\n"
            f"Prediction Time : {rec['PredTime_ms']:.2f} ms ({rec['PerImage_ms']:.3f} ms/img)\n"
        )
        self._set_metrics_text(summary_text)

    def _set_metrics_text(self, text: str) -> None:
        self.metrics_box.configure(state="normal")
        self.metrics_box.delete("1.0", "end")
        self.metrics_box.insert("1.0", text)
        self.metrics_box.configure(state="disabled")

    # -----------------------------------------------------------------------
    # View 2: Train Models (Non-blocking Background Thread)
    # -----------------------------------------------------------------------
    def _build_train_view(self) -> None:
        layout = ctk.CTkFrame(self.train_view, fg_color="transparent")
        layout.pack(fill="x")
        layout.grid_columnconfigure(0, weight=1)
        layout.grid_columnconfigure(1, weight=1)

        # Left: Pipeline Checklist + Options
        left_col = ctk.CTkFrame(layout, fg_color="transparent")
        left_col.grid(row=0, column=0, padx=(0, 8), sticky="nsew")

        pipe_card = SectionCard(left_col, title="1. Classification Pipelines")
        pipe_card.pack(fill="x", pady=(0, 10))
        pipe_body = ctk.CTkFrame(pipe_card, fg_color="transparent")
        pipe_body.pack(fill="x", padx=14, pady=(0, 12))

        qrow = ctk.CTkFrame(pipe_body, fg_color="transparent")
        qrow.pack(fill="x", pady=(0, 6))
        ctk.CTkButton(
            qrow, text="Original 4", width=100, height=28,
            fg_color=COLORS["bg_card_alt"], hover_color=COLORS["border"],
            command=self._select_original_4,
        ).pack(side="left", padx=(0, 6))
        ctk.CTkButton(
            qrow, text="Select All (5)", width=105, height=28,
            fg_color=COLORS["bg_card_alt"], hover_color=COLORS["border"],
            command=self._select_all,
        ).pack(side="left")

        self.pipe_vars: Dict[str, ctk.BooleanVar] = {}
        for spec in PIPELINE_REGISTRY:
            var = ctk.BooleanVar(value=True)
            self.pipe_vars[spec["name"]] = var
            tag = "[Original]" if spec["is_original"] else "[CNN #5]"
            ctk.CTkCheckBox(
                pipe_body,
                text=f"{spec['name']}  {tag}",
                variable=var,
                font=FONT_BODY,
                text_color=COLORS["text_primary"],
                fg_color=COLORS["accent"],
            ).pack(anchor="w", pady=3)

        opts_card = SectionCard(left_col, title="2. Training Options")
        opts_card.pack(fill="x")
        opts = ctk.CTkFrame(opts_card, fg_color="transparent")
        opts.pack(fill="x", padx=14, pady=(0, 12))

        self.use_saved_proc_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(opts, text="Apply Saved Image Processing Filters", variable=self.use_saved_proc_var, font=FONT_BODY).pack(anchor="w", pady=4)

        self.aug_enabled_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(opts, text="Data Augmentation (Train Split Only — No Leakage)", variable=self.aug_enabled_var, font=FONT_BODY).pack(anchor="w", pady=4)

        self.pca_compare_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(opts, text="Compare Before & After PCA (0.95 variance)", variable=self.pca_compare_var, font=FONT_BODY).pack(anchor="w", pady=4)

        cv_row = ctk.CTkFrame(opts, fg_color="transparent")
        cv_row.pack(fill="x", pady=4)
        self.cv_enabled_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(cv_row, text="Cross-Validation", variable=self.cv_enabled_var, font=FONT_BODY).pack(side="left")
        self.cv_folds_menu = ctk.CTkOptionMenu(
            cv_row, values=["3", "5"], width=65, fg_color=COLORS["bg_card_alt"], button_color=COLORS["accent"]
        )
        self.cv_folds_menu.set("3")
        self.cv_folds_menu.pack(side="left", padx=10)

        # Right: Run & Live Log
        run_card = SectionCard(layout, title="3. Run Training")
        run_card.grid(row=0, column=1, padx=(8, 0), sticky="nsew")
        run_body = ctk.CTkFrame(run_card, fg_color="transparent")
        run_body.pack(fill="both", expand=True, padx=14, pady=(0, 14))

        btn_row = ctk.CTkFrame(run_body, fg_color="transparent")
        btn_row.pack(fill="x", pady=(0, 10))

        self.start_btn = ctk.CTkButton(
            btn_row, text="Start Training", height=38, fg_color=COLORS["success"],
            hover_color=COLORS["success_hover"], text_color="#0B1120",
            font=("Segoe UI", 13, "bold"), command=self._start_training,
        )
        self.start_btn.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self.cancel_btn = ctk.CTkButton(
            btn_row, text="Cancel", height=38, width=90, fg_color=COLORS["danger"],
            hover_color=COLORS["danger_hover"], state="disabled", command=self._cancel_training,
        )
        self.cancel_btn.pack(side="left")

        self.status_lbl = ctk.CTkLabel(run_body, text="Ready.", font=FONT_BODY, text_color=COLORS["text_secondary"], anchor="w")
        self.status_lbl.pack(fill="x", pady=(0, 4))

        self.progress_bar = ctk.CTkProgressBar(run_body, progress_color=COLORS["accent"], height=12)
        self.progress_bar.pack(fill="x", pady=(0, 10))
        self.progress_bar.set(0.0)

        self.log_box = ctk.CTkTextbox(
            run_body,
            height=330,
            fg_color=COLORS["bg_card_alt"],
            border_color=COLORS["border"],
            border_width=1,
            font=FONT_MONO,
            text_color=COLORS["text_primary"],
        )
        self.log_box.pack(fill="both", expand=True)

    def _select_original_4(self) -> None:
        for spec in PIPELINE_REGISTRY:
            self.pipe_vars[spec["name"]].set(bool(spec["is_original"]))

    def _select_all(self) -> None:
        for var in self.pipe_vars.values():
            var.set(True)

    def _append_log(self, text: str) -> None:
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")

    def _start_training(self) -> None:
        if self._is_training:
            return
        if not self.state.image_paths or self.state.labels is None:
            messagebox.showwarning("No Dataset", "Please load a dataset on the Home & Dataset page first.")
            return

        selected = [name for name, var in self.pipe_vars.items() if var.get()]
        if not selected:
            messagebox.showwarning("No Pipelines", "Select at least one pipeline.")
            return

        proc_cfg = self.state.proc_config if self.use_saved_proc_var.get() else ProcessingConfig()
        aug_cfg = AugmentationConfig(enabled=bool(self.aug_enabled_var.get()), copies_per_image=1, seed=RANDOM_STATE)
        pca_mode = "compare" if self.pca_compare_var.get() else "none"
        cv_enabled = bool(self.cv_enabled_var.get())
        cv_folds = int(self.cv_folds_menu.get())

        self._is_training = True
        self._cancel_event.clear()
        self.start_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.progress_bar.set(0.0)
        self.log_box.delete("1.0", "end")
        self._append_log("Training started in background thread...")

        paths_copy = list(self.state.image_paths)
        labels_copy = self.state.labels.copy()

        def worker() -> None:
            try:
                summary = run_experiment(
                    image_paths=paths_copy,
                    y=labels_copy,
                    selected_pipelines=selected,
                    proc_config=proc_cfg,
                    aug_config=aug_cfg,
                    pca_mode=pca_mode,
                    pca_n_components=DEFAULT_PCA_VARIANCE,
                    cv_enabled=cv_enabled,
                    cv_folds=cv_folds,
                    test_size=TEST_SIZE,
                    vocab_size=VOCAB_SIZE,
                    random_state=RANDOM_STATE,
                    output_dir=OUTPUT_DIR,
                    progress_cb=lambda frac, msg: self._msg_queue.put(("progress", (frac, msg))),
                    log_cb=lambda msg: self._msg_queue.put(("log", msg)),
                    cancel_event=self._cancel_event,
                )
                self._msg_queue.put(("done", summary))
            except InterruptedError:
                self._msg_queue.put(("cancelled", None))
            except Exception as exc:
                self._msg_queue.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()
        self.after(100, self._poll_queue)

    def _cancel_training(self) -> None:
        if self._is_training:
            self._cancel_event.set()
            self.status_lbl.configure(text="Cancelling...")

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self._msg_queue.get_nowait()
                if kind == "progress":
                    frac, msg = payload
                    self.progress_bar.set(max(0.0, min(1.0, frac)))
                    self.status_lbl.configure(text=msg)
                elif kind == "log":
                    self._append_log(payload)
                elif kind == "done":
                    self._is_training = False
                    self.start_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    self.progress_bar.set(1.0)
                    self.status_lbl.configure(text=f"Done! Best: {payload['best_model']}")
                    self._append_log(f"\nCompleted! Best model: {payload['best_model']}")
                    self.state.refresh_saved_results()
                    self.view_var.set("Results & Comparison")
                    self._switch_view()
                    return
                elif kind == "cancelled":
                    self._is_training = False
                    self.start_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    self.status_lbl.configure(text="Cancelled.")
                    return
                elif kind == "error":
                    self._is_training = False
                    self.start_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    self.status_lbl.configure(text="Training failed.")
                    messagebox.showerror("Training Error", payload)
                    return
        except queue.Empty:
            pass

        if self._is_training:
            self.after(100, self._poll_queue)
