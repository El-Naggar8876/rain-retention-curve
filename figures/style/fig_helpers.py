"""Helpers for journal-ready figures and maps (Ahmed El-Naggar).

from fig_helpers import new_figure, panel_labels, north_arrow, scale_bar, save_for_journal, OKABE_ITO
"""
import os
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
plt.style.use(os.path.join(HERE, "ahmed_pub.mplstyle"))

MM = 1 / 25.4
# Column widths in mm (check the journal's guide; these are the common ones)
WIDTHS = {
    "elsevier": {"single": 90, "1.5": 140, "double": 190},     # AGWAT, Geoderma Regional, SoftwareX, Field Crops Res.
    "springer": {"single": 84, "1.5": 129, "double": 174},     # Precision Agriculture, Irrigation Science
    "wiley":    {"single": 80, "1.5": 125, "double": 170},     # Agronomy Journal, Soil Use and Management
    "mdpi":     {"single": 85, "1.5": 130, "double": 170},
    "csiro":    {"single": 84, "1.5": 129, "double": 174},     # Soil Research
}
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]

def new_figure(publisher="elsevier", width="single", height_mm=None, nrows=1, ncols=1, **kw):
    """Figure at the journal's real column width (fonts then print at their true size)."""
    w = WIDTHS[publisher][width]
    h = height_mm or w * 0.72 * nrows / ncols if ncols > 1 else (height_mm or w * 0.72)
    return plt.subplots(nrows, ncols, figsize=(w * MM, h * MM), constrained_layout=True, **kw)

def panel_labels(axes, start="a", fmt="({})", x=-0.02, y=1.02):
    """(a), (b), ... in the top-left corner of each panel."""
    axs = axes.flat if hasattr(axes, "flat") else axes
    for i, ax in enumerate(axs):
        ax.text(x, y, fmt.format(chr(ord(start) + i)), transform=ax.transAxes,
                ha="right", va="bottom", fontweight="bold")

def north_arrow(ax, x=0.93, y=0.80, size=0.10):
    """North arrow with a white box so it reads on any map background."""
    import matplotlib.patheffects as pe
    ax.annotate("", xy=(x, y + size), xytext=(x, y), xycoords="axes fraction",
                arrowprops=dict(facecolor="black", edgecolor="white", width=3, headwidth=9, headlength=8, lw=0.6))
    ax.text(x, y + size + 0.015, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8, fontweight="bold", path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])

def scale_bar(ax, length_m, label=None, x=0.05, y=0.05, crs_units_per_m=1.0, lw=2.5):
    """Scale bar (black/white, on a white box) for maps in a metric CRS such as UTM. Reproject lat/lon data first."""
    from matplotlib.patches import Rectangle
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    sx = x0 + x * (x1 - x0); sy = y0 + y * (y1 - y0)
    L = length_m * crs_units_per_m; H = 0.012 * (y1 - y0)
    ax.add_patch(Rectangle((sx - 0.02 * (x1 - x0), sy - 0.03 * (y1 - y0)), L + 0.04 * (x1 - x0), 0.10 * (y1 - y0),
                           facecolor="white", edgecolor="none", alpha=0.85, zorder=5))
    ax.add_patch(Rectangle((sx, sy), L / 2, H, facecolor="black", edgecolor="black", lw=0.5, zorder=6))
    ax.add_patch(Rectangle((sx + L / 2, sy), L / 2, H, facecolor="white", edgecolor="black", lw=0.5, zorder=6))
    ax.text(sx + L / 2, sy + 2.2 * H, label or (f"{length_m/1000:g} km" if length_m >= 1000 else f"{length_m:g} m"),
            ha="center", va="bottom", fontsize=7, zorder=7)

def save_for_journal(fig, path_no_ext, formats=("tiff", "pdf", "png"), dpi=600):
    """TIFF (LZW) at 600 dpi + vector PDF + PNG preview. Returns the file list."""
    out = []
    for f in formats:
        p = f"{path_no_ext}.{f}"
        kw = {"dpi": dpi}
        if f == "tiff":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        if f == "png":
            kw["dpi"] = 200
        fig.savefig(p, **kw); out.append(p)
    return out
