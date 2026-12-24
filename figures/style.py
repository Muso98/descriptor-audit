"""Plain matplotlib style shared by the figure scripts."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def apply_style(title=9, label=8, tick=7.5):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": title, "axes.titlesize": title, "axes.labelsize": title, "legend.fontsize": label,
        "xtick.labelsize": tick, "ytick.labelsize": tick, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight"})


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="left", va="bottom")
