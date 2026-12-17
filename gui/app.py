"""
Main CustomTkinter application window with clean 4-section navigation
suitable for a university Computer Vision project presentation.
"""

from typing import Dict

import customtkinter as ctk

from gui.pages.dashboard import DashboardPage
from gui.pages.image_prediction import ImagePredictionPage
from gui.pages.image_processing import ImageProcessingPage
from gui.pages.models_page import ModelsPage
from gui.state import AppState
from gui.theme import COLORS, FONT_SMALL


class RPSVisionApp(ctk.CTk):
    NAV_ITEMS = [
        "Home & Dataset",
        "Image Processing",
        "Models & Results",
        "Classify Image",
    ]

    def __init__(self):
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("Rock Paper Scissors Classifier")
        self.geometry("1240x780")
        self.minsize(1000, 640)
        self.configure(fg_color=COLORS["bg_main"])

        self.app_state = AppState()
        self.app_state.navigate_cb = self.show_page
        self.app_state.try_auto_init()

        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Clean Sidebar
        self.sidebar = ctk.CTkFrame(
            self,
            width=220,
            fg_color=COLORS["bg_sidebar"],
            corner_radius=0,
            border_width=1,
            border_color=COLORS["border"],
        )
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        brand = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        brand.pack(fill="x", padx=18, pady=(22, 20))
        ctk.CTkLabel(
            brand,
            text="RPS Classifier",
            font=("Segoe UI", 19, "bold"),
            text_color=COLORS["accent"],
            anchor="w",
        ).pack(anchor="w")
        ctk.CTkLabel(
            brand,
            text="Computer Vision Project",
            font=FONT_SMALL,
            text_color=COLORS["text_muted"],
            anchor="w",
        ).pack(anchor="w", pady=(2, 0))

        self.nav_buttons: Dict[str, ctk.CTkButton] = {}
        for name in self.NAV_ITEMS:
            btn = ctk.CTkButton(
                self.sidebar,
                text=f"  {name}",
                anchor="w",
                height=42,
                corner_radius=8,
                font=("Segoe UI", 13, "bold"),
                fg_color="transparent",
                text_color=COLORS["text_secondary"],
                hover_color=COLORS["bg_card_alt"],
                command=lambda n=name: self.show_page(n),
            )
            btn.pack(fill="x", padx=12, pady=4)
            self.nav_buttons[name] = btn

        footer = ctk.CTkFrame(self.sidebar, fg_color=COLORS["bg_card"], corner_radius=8)
        footer.pack(side="bottom", fill="x", padx=12, pady=14)
        ctk.CTkLabel(
            footer,
            text="Classical CV + ML\nRock · Paper · Scissors",
            font=FONT_SMALL,
            text_color=COLORS["text_secondary"],
            justify="left",
        ).pack(padx=12, pady=10, anchor="w")

        # Main Content Container
        self.container = ctk.CTkFrame(self, fg_color=COLORS["bg_main"], corner_radius=0)
        self.container.grid(row=0, column=1, sticky="nsew")
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)

        self.pages: Dict[str, ctk.CTkBaseClass] = {
            "Home & Dataset": DashboardPage(self.container, self.app_state),
            "Image Processing": ImageProcessingPage(self.container, self.app_state),
            "Models & Results": ModelsPage(self.container, self.app_state),
            "Classify Image": ImagePredictionPage(self.container, self.app_state),
        }

        self.active_page_name: str = ""
        self.show_page("Home & Dataset")

    def show_page(self, name: str) -> None:
        if name not in self.pages:
            return
        if self.active_page_name and self.active_page_name in self.pages and self.active_page_name != name:
            self.pages[self.active_page_name].grid_remove()

        self.active_page_name = name
        page = self.pages[name]
        page.grid(row=0, column=0, sticky="nsew")
        if hasattr(page, "_parent_frame"):
            page._parent_frame.tkraise()

        for btn_name, btn in self.nav_buttons.items():
            if btn_name == name:
                btn.configure(
                    fg_color=COLORS["bg_card_alt"],
                    text_color=COLORS["accent"],
                )
            else:
                btn.configure(
                    fg_color="transparent",
                    text_color=COLORS["text_secondary"],
                )


def launch_gui() -> None:
    app = RPSVisionApp()
    app.mainloop()


if __name__ == "__main__":
    launch_gui()
