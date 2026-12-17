"""
Clean dark slate theme color palette, typography, and matplotlib styling helpers.
"""

from matplotlib.figure import Figure

COLORS = {
    "bg_main": "#0F172A",
    "bg_sidebar": "#111C33",
    "bg_card": "#18243C",
    "bg_card_alt": "#1F2E4A",
    "bg_input": "#0F172A",
    "border": "#2D3F5E",
    "accent": "#38BDF8",
    "accent_hover": "#0284C7",
    "secondary": "#818CF8",
    "success": "#10B981",
    "success_hover": "#059669",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "danger_hover": "#DC2626",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
}

CHART_PALETTE = [
    "#38BDF8",  # sky
    "#10B981",  # emerald
    "#818CF8",  # indigo
    "#F59E0B",  # amber
    "#2DD4BF",  # teal
]

FONT_TITLE = ("Segoe UI", 22, "bold")
FONT_SUBTITLE = ("Segoe UI", 14, "bold")
FONT_CARD_TITLE = ("Segoe UI", 13, "bold")
FONT_BODY = ("Segoe UI", 12)
FONT_SMALL = ("Segoe UI", 11)
FONT_MONO = ("Consolas", 11)


def create_dark_figure(figsize=(6.0, 3.8), dpi=100) -> Figure:
    """Creates a Matplotlib Figure pre-styled for the slate theme."""
    return Figure(figsize=figsize, dpi=dpi, facecolor=COLORS["bg_card"])


def style_dark_axes(ax) -> None:
    """Applies consistent slate theme styling to a Matplotlib Axes object."""
    ax.set_facecolor(COLORS["bg_card_alt"])
    ax.tick_params(colors=COLORS["text_secondary"], labelsize=9)
    ax.xaxis.label.set_color(COLORS["text_primary"])
    ax.yaxis.label.set_color(COLORS["text_primary"])
    ax.title.set_color(COLORS["text_primary"])
    ax.title.set_fontsize(11)
    ax.title.set_fontweight("bold")
    for spine in ax.spines.values():
        spine.set_color(COLORS["border"])
    ax.grid(True, linestyle="--", alpha=0.18, color=COLORS["text_muted"])
