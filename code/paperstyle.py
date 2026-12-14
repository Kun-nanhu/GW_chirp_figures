"""Figure style matched to the manuscript body: Computer Modern at 10.95 pt (\\normalsize of the
11pt article class used by jcappub), set by LaTeX, with each figure saved at its printed width so
that \\includegraphics does not rescale it."""
import matplotlib.pyplot as plt

TEXTWIDTH_PT = 440.0                 # \textwidth of jcappub, in TeX points
TEXTWIDTH_IN = TEXTWIDTH_PT / 72.27
FS = 10.95                           # body font size in points

PAPER_RC = {
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "text.latex.preamble": r"\usepackage{amsmath}",
    "font.size": FS,
    "axes.labelsize": FS,
    "axes.titlesize": FS,
    "xtick.labelsize": FS,
    "ytick.labelsize": FS,
    "legend.fontsize": FS,
    "legend.title_fontsize": FS,
}

PAD_IN = 0.02


def save_at_width(fig, path, frac, **kwargs):
    """Resize fig until its tight bounding box is frac*\\textwidth wide, then save it."""
    target = frac * TEXTWIDTH_IN
    for _ in range(6):
        renderer = fig.canvas.get_renderer()
        width = fig.get_tightbbox(renderer).width + 2 * PAD_IN
        ratio = target / width
        if abs(ratio - 1) < 1e-3:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w * ratio, h * ratio)
        fig.canvas.draw()
    fig.savefig(path, bbox_inches="tight", pad_inches=PAD_IN, **kwargs)
