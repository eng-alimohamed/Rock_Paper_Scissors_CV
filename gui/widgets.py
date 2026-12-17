"""
Reusable CustomTkinter widgets for clean cards, image viewers, and charts.
"""

from typing import Optional, Tuple

import cv2
import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image

from gui.theme import COLORS, FONT_BODY, FONT_CARD_TITLE, FONT_SMALL, FONT_SUBTITLE, FONT_TITLE


def cv2_to_ctk_image(image: np.ndarray, max_size: Tuple[int, int] = (320, 320)) -> ctk.CTkImage:
    """Converts a BGR or grayscale OpenCV numpy array into an aspect-preserving CTkImage."""
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    pil_img = Image.fromarray(rgb)
    w, h = pil_img.size
    max_w, max_h = max_size
    scale = min(max_w / max(1, w), max_h / max(1, h))
    disp_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=disp_size)


class PageHeader(ctk.CTkFrame):
    """Consistent top header bar for each page."""

    def __init__(self, master, title: str, subtitle: str = "", **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)
        self.title_label = ctk.CTkLabel(
            self, text=title, font=FONT_TITLE, text_color=COLORS["text_primary"], anchor="w"
        )
        self.title_label.pack(anchor="w")
        if subtitle:
            self.sub_label = ctk.CTkLabel(
                self, text=subtitle, font=FONT_BODY, text_color=COLORS["text_secondary"], anchor="w"
            )
            self.sub_label.pack(anchor="w", pady=(2, 0))


class SectionCard(ctk.CTkFrame):
    """Clean themed container card with optional title."""

    def __init__(self, master, title: Optional[str] = None, **kwargs):
        super().__init__(
            master,
            fg_color=COLORS["bg_card"],
            corner_radius=12,
            border_width=1,
            border_color=COLORS["border"],
            **kwargs,
        )
        if title:
            lbl = ctk.CTkLabel(
                self, text=title, font=FONT_CARD_TITLE, text_color=COLORS["text_primary"], anchor="w"
            )
            lbl.pack(fill="x", padx=16, pady=(12, 6))


class ImagePreviewBox(ctk.CTkFrame):
    """Displays an OpenCV image inside a styled card with title & caption."""

    def __init__(self, master, title: str, preview_size: Tuple[int, int] = (260, 260), **kwargs):
        super().__init__(
            master,
            fg_color=COLORS["bg_card_alt"],
            corner_radius=10,
            border_width=1,
            border_color=COLORS["border"],
            **kwargs,
        )
        self.preview_size = preview_size
        self._ctk_img: Optional[ctk.CTkImage] = None

        self.title_lbl = ctk.CTkLabel(
            self, text=title, font=FONT_SUBTITLE, text_color=COLORS["text_primary"]
        )
        self.title_lbl.pack(pady=(10, 4))

        self.img_lbl = ctk.CTkLabel(
            self,
            text="No image selected",
            text_color=COLORS["text_muted"],
            width=preview_size[0],
            height=preview_size[1],
        )
        self.img_lbl.pack(padx=10, pady=4, expand=True)

        self.caption_lbl = ctk.CTkLabel(
            self, text="", font=FONT_SMALL, text_color=COLORS["text_secondary"]
        )
        self.caption_lbl.pack(pady=(2, 10))

    def set_image(self, image: Optional[np.ndarray], caption: str = "", title: Optional[str] = None) -> None:
        if title is not None:
            self.title_lbl.configure(text=title)
        if image is None:
            self._ctk_img = None
            self.img_lbl.configure(image=None, text="No image selected")
            self.caption_lbl.configure(text=caption)
            return

        self._ctk_img = cv2_to_ctk_image(image, self.preview_size)
        self.img_lbl.configure(image=self._ctk_img, text="")
        self.caption_lbl.configure(text=caption)


class DarkChartFrame(ctk.CTkFrame):
    """Embeds a Matplotlib Figure cleanly inside CustomTkinter."""

    def __init__(self, master, **kwargs):
        super().__init__(
            master,
            fg_color=COLORS["bg_card"],
            corner_radius=12,
            border_width=1,
            border_color=COLORS["border"],
            **kwargs,
        )
        self._mpl_canvas: Optional[FigureCanvasTkAgg] = None
        self._placeholder: Optional[ctk.CTkLabel] = None

    def clear(self, message: str = "") -> None:
        if self._mpl_canvas is not None:
            self._mpl_canvas.get_tk_widget().destroy()
            self._mpl_canvas = None
        if self._placeholder is not None:
            self._placeholder.destroy()
            self._placeholder = None
        if message:
            self._placeholder = ctk.CTkLabel(
                self, text=message, font=FONT_BODY, text_color=COLORS["text_muted"]
            )
            self._placeholder.pack(expand=True, fill="both", padx=16, pady=24)

    def render_figure(self, fig: Figure) -> None:
        self.clear()
        self._mpl_canvas = FigureCanvasTkAgg(fig, master=self)
        self._mpl_canvas.draw()
        widget = self._mpl_canvas.get_tk_widget()
        widget.configure(bg=COLORS["bg_card"], highlightthickness=0)
        widget.pack(fill="both", expand=True, padx=10, pady=10)
