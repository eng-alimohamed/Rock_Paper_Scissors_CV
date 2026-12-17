"""
Model Training Studio: Configure pipelines, preprocessing, train-only augmentation,
PCA comparison, and K-fold Cross Validation in a non-blocking background thread.
"""

import queue
import threading
from tkinter import messagebox
from typing import Dict

import customtkinter as ctk

from augmentation import AugmentationConfig
from config import CV_FOLDS, DEFAULT_PCA_VARIANCE, OUTPUT_DIR, RANDOM_STATE, TEST_SIZE, VOCAB_SIZE
from evaluation import PIPELINE_REGISTRY, run_experiment
from gui.state import AppState
from gui.theme import COLORS, FONT_BODY, FONT_MONO, FONT_SMALL, FONT_SUBTITLE, COLORS as THEME_COLORS
from gui.widgets import PageHeader, SectionCard
from image_processing import ProcessingConfig


class ModelTrainingPage(ctk.CTkScrollableFrame):
    def __init__(self, master, state: AppState, **kwargs):
        super().__init__(master, fg_color=COLORS["bg_main"], **kwargs)
        self.state = state
        self._msg_queue: queue.Queue = queue.Queue()
        self._cancel_event: threading.Event = threading.Event()
        self._is_training = False

        PageHeader(
            self,
            title="Model Training & Experimentation",
            subtitle="Train classical CV pipelines with Zero-Leakage Augmentation, PCA Comparison & Cross-Validation",
        ).pack(fill="x", padx=20, pady=(16, 12))

        layout = ctk.CTkFrame(self, fg_color="transparent")
        layout.pack(fill="x", padx=20, pady=(0, 20))
        layout.grid_columnconfigure(0, weight=1)
        layout.grid_columnconfigure(1, weight=1)

        # LEFT COLUMN: Configuration
        left_col = ctk.CTkFrame(layout, fg_color="transparent")
        left_col.grid(row=0, column=0, padx=(0, 8), sticky="nsew")

        # 1) Pipelines card
        pipe_card = SectionCard(left_col, title="1. Select Pipelines")
        pipe_card.pack(fill="x", pady=(0, 10))
        pipe_body = ctk.CTkFrame(pipe_card, fg_color="transparent")
        pipe_body.pack(fill="x", padx=14, pady=(0, 12))

        quick_row = ctk.CTkFrame(pipe_body, fg_color="transparent")
        quick_row.pack(fill="x", pady=(0, 6))
        ctk.CTkButton(
            quick_row, text="Original 4 Only", width=120, height=28,
            fg_color=COLORS["bg_card_alt"], hover_color=COLORS["border"],
            command=self._select_original_4,
        ).pack(side="left", padx=(0, 6))
        ctk.CTkButton(
            quick_row, text="Select All (7)", width=110, height=28,
            fg_color=COLORS["bg_card_alt"], hover_color=COLORS["border"],
            command=self._select_all,
        ).pack(side="left")

        self.pipe_vars: Dict[str, ctk.BooleanVar] = {}
        for spec in PIPELINE_REGISTRY:
            var = ctk.BooleanVar(value=True)
            self.pipe_vars[spec["name"]] = var
            tag = "[Original]" if spec["is_original"] else "[New]"
            cb = ctk.CTkCheckBox(
                pipe_body,
                text=f"{spec['name']}  {tag}",
                variable=var,
                font=FONT_BODY,
                text_color=COLORS["text_primary"],
                fg_color=COLORS["accent"],
            )
            cb.pack(anchor="w", pady=3)

        # 2) Processing & Augmentation card
        aug_card = SectionCard(left_col, title="2. Preprocessing & Zero-Leakage Augmentation")
        aug_card.pack(fill="x", pady=(0, 10))
        aug_body = ctk.CTkFrame(aug_card, fg_color="transparent")
        aug_body.pack(fill="x", padx=14, pady=(0, 12))

        self.use_saved_proc_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(
            aug_body,
            text="Apply saved Image Processing Studio filters",
            variable=self.use_saved_proc_var,
            font=FONT_BODY,
        ).pack(anchor="w", pady=(0, 6))

        self.aug_enabled_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            aug_body,
            text="Enable Data Augmentation (Train Split Only)",
            variable=self.aug_enabled_var,
            font=FONT_SUBTITLE,
        ).pack(anchor="w", pady=(4, 4))

        copies_row = ctk.CTkFrame(aug_body, fg_color="transparent")
        copies_row.pack(fill="x", pady=(2, 4))
        ctk.CTkLabel(copies_row, text="Augmented Copies / Train Image:", font=FONT_SMALL, text_color=COLORS["text_secondary"]).pack(side="left")
        self.aug_copies_menu = ctk.CTkOptionMenu(
            copies_row, values=["1", "2"], width=70, fg_color=COLORS["bg_card_alt"], button_color=COLORS["accent"]
        )
        self.aug_copies_menu.set("1")
        self.aug_copies_menu.pack(side="left", padx=8)

        ctk.CTkLabel(
            aug_body,
            text="Data Leakage Guard: Train/Test & CV splits occur BEFORE augmentation.\nTest and validation folds are NEVER augmented.",
            font=FONT_SMALL,
            text_color=COLORS["success"],
            justify="left",
        ).pack(anchor="w", pady=(4, 0))

        # 3) PCA & Cross Validation card
        eval_card = SectionCard(left_col, title="3. PCA & Evaluation Settings")
        eval_card.pack(fill="x", pady=(0, 10))
        eval_body = ctk.CTkFrame(eval_card, fg_color="transparent")
        eval_body.pack(fill="x", padx=14, pady=(0, 12))

        ctk.CTkLabel(eval_body, text="PCA Dimensionality Reduction Mode:", font=FONT_SMALL, text_color=COLORS["text_secondary"]).pack(anchor="w")
        self.pca_mode_var = ctk.StringVar(value="Compare Before & After")
        self.pca_seg = ctk.CTkSegmentedButton(
            eval_body,
            values=["No PCA", "PCA Only", "Compare Before & After"],
            variable=self.pca_mode_var,
        )
        self.pca_seg.pack(fill="x", pady=(4, 8))

        param_row = ctk.CTkFrame(eval_body, fg_color="transparent")
        param_row.pack(fill="x", pady=(0, 6))
        ctk.CTkLabel(param_row, text="PCA Target:", font=FONT_SMALL, text_color=COLORS["text_secondary"]).pack(side="left")
        self.pca_target_menu = ctk.CTkOptionMenu(
            param_row, values=["0.90", "0.95", "0.99", "32", "64"], width=80,
            fg_color=COLORS["bg_card_alt"], button_color=COLORS["accent"],
        )
        self.pca_target_menu.set(str(DEFAULT_PCA_VARIANCE))
        self.pca_target_menu.pack(side="left", padx=(6, 14))

        ctk.CTkLabel(param_row, text="BoVW Vocab:", font=FONT_SMALL, text_color=COLORS["text_secondary"]).pack(side="left")
        self.vocab_menu = ctk.CTkOptionMenu(
            param_row, values=["60", "100", "150"], width=75,
            fg_color=COLORS["bg_card_alt"], button_color=COLORS["accent"],
        )
        self.vocab_menu.set(str(VOCAB_SIZE))
        self.vocab_menu.pack(side="left", padx=6)

        cv_row = ctk.CTkFrame(eval_body, fg_color="transparent")
        cv_row.pack(fill="x", pady=(4, 0))
        self.cv_enabled_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(cv_row, text="Stratified K-Fold Cross Validation", variable=self.cv_enabled_var, font=FONT_BODY).pack(side="left")
        self.cv_folds_menu = ctk.CTkOptionMenu(
            cv_row, values=["3", "5"], width=65, fg_color=COLORS["bg_card_alt"], button_color=COLORS["accent"]
        )
        self.cv_folds_menu.set(str(CV_FOLDS))
        self.cv_folds_menu.pack(side="left", padx=10)

        # RIGHT COLUMN: Execution, Progress, Logs
        right_col = ctk.CTkFrame(layout, fg_color="transparent")
        right_col.grid(row=0, column=1, padx=(8, 0), sticky="nsew")

        run_card = SectionCard(right_col, title="Execution & Live Training Log")
        run_card.pack(fill="both", expand=True)
        run_body = ctk.CTkFrame(run_card, fg_color="transparent")
        run_body.pack(fill="both", expand=True, padx=14, pady=(0, 14))

        btn_row = ctk.CTkFrame(run_body, fg_color="transparent")
        btn_row.pack(fill="x", pady=(0, 10))

        self.start_btn = ctk.CTkButton(
            btn_row,
            text="Start Training",
            height=40,
            fg_color=COLORS["success"],
            hover_color=COLORS["success_hover"],
            text_color="#0B1120",
            font=("Segoe UI", 13, "bold"),
            command=self._start_training,
        )
        self.start_btn.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self.cancel_btn = ctk.CTkButton(
            btn_row,
            text="Cancel",
            height=40,
            width=100,
            fg_color=COLORS["danger"],
            hover_color=COLORS["danger_hover"],
            state="disabled",
            command=self._cancel_training,
        )
        self.cancel_btn.pack(side="left")

        self.status_lbl = ctk.CTkLabel(
            run_body, text="Ready to train.", font=FONT_BODY, text_color=COLORS["text_secondary"], anchor="w"
        )
        self.status_lbl.pack(fill="x", pady=(0, 4))

        self.progress_bar = ctk.CTkProgressBar(run_body, progress_color=COLORS["accent"], height=12)
        self.progress_bar.pack(fill="x", pady=(0, 10))
        self.progress_bar.set(0.0)

        self.log_box = ctk.CTkTextbox(
            run_body,
            height=380,
            fg_color=COLORS["bg_card_alt"],
            border_color=COLORS["border"],
            border_width=1,
            font=FONT_MONO,
            text_color=COLORS["text_primary"],
        )
        self.log_box.pack(fill="both", expand=True, pady=(0, 10))

        self.goto_cmp_btn = ctk.CTkButton(
            run_body,
            text="Open Model Comparison Results ->",
            height=36,
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            text_color="#0B1120",
            font=("Segoe UI", 12, "bold"),
            command=lambda: self.state.navigate_cb("Model Comparison") if self.state.navigate_cb else None,
        )
        self.goto_cmp_btn.pack(fill="x")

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
            messagebox.showwarning("No Dataset", "Please load a dataset in Dataset Explorer first.")
            return

        selected = [name for name, var in self.pipe_vars.items() if var.get()]
        if not selected:
            messagebox.showwarning("No Pipelines", "Select at least one pipeline to train.")
            return

        pca_map = {
            "No PCA": "none",
            "PCA Only": "pca_only",
            "Compare Before & After": "compare",
        }
        pca_mode = pca_map[self.pca_mode_var.get()]
        raw_pca_val = self.pca_target_menu.get()
        pca_n = float(raw_pca_val) if "." in raw_pca_val else int(raw_pca_val)

        proc_cfg = self.state.proc_config if self.use_saved_proc_var.get() else ProcessingConfig()
        aug_cfg = AugmentationConfig(
            enabled=bool(self.aug_enabled_var.get()),
            copies_per_image=int(self.aug_copies_menu.get()),
            seed=RANDOM_STATE,
        )
        cv_enabled = bool(self.cv_enabled_var.get())
        cv_folds = int(self.cv_folds_menu.get())
        vocab_size = int(self.vocab_menu.get())

        self._is_training = True
        self._cancel_event.clear()
        self.start_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.progress_bar.set(0.0)
        self.log_box.delete("1.0", "end")
        self._append_log("Starting training job in background worker thread...")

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
                    pca_n_components=pca_n,
                    cv_enabled=cv_enabled,
                    cv_folds=cv_folds,
                    test_size=TEST_SIZE,
                    vocab_size=vocab_size,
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
            self.status_lbl.configure(text="Cancelling after current step...")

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
                    self.status_lbl.configure(text=f"Completed! Best model: {payload['best_model']}")
                    self._append_log(f"\n=== ALL DONE! Best model: {payload['best_model']} ===")
                    self.state.refresh_saved_results()
                    return
                elif kind == "cancelled":
                    self._is_training = False
                    self.start_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    self.status_lbl.configure(text="Training cancelled.")
                    self._append_log("\n[Training cancelled by user]")
                    return
                elif kind == "error":
                    self._is_training = False
                    self.start_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    self.status_lbl.configure(text="Training failed.")
                    self._append_log(f"\n[ERROR] {payload}")
                    messagebox.showerror("Training Error", payload)
                    return
        except queue.Empty:
            pass

        if self._is_training:
            self.after(100, self._poll_queue)
