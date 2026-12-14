"""Schematic Figure 1, generated with NumPy, SciPy, Matplotlib, TeX and Poppler.

The two marked times are the first maximum and minimum of the growth rate.
Use the rotating-wave solution for a locally linear fast sweep with negligible
damping, constant drive amplitude and positive real coupling to strain.
For z=sqrt(alpha)*(t-t_*), let B be the integral of exp(i v^2/2) from -inf
to z. The envelope in the top row is |B|. Its derivative is evaluated
point by point as Re[exp(i z^2/2) conj(B)]/|B|, with no further smoothing.
This is the cosine of the phase difference between strain and the leading
co-rotating velocity. The sum phase is absent. Before resonance B follows
the forcing with nearly a quarter-period lag. The final free oscillation
has constant phase in the rotating frame, producing successive sign changes.

The triangle shows the phase accumulated relative to a fixed-frequency
reference from resonance, integral of omega_d - omega_0 from t_* to t.
It illustrates the quadratic phase drift. The exact drive-velocity
phase difference used in the growth curve also depends on arg(B).

The displayed carrier is slowed. For consistency with the plotted signal
the plotted velocity includes the derivative of the slowly varying B.
That derivative has zero projection against the strain at fixed slow phase.
The width of the resonator band is exaggerated for visibility. The duration
guide follows the tangent of the Fresnel envelope at its first maximum slope.
Run python fig1_schematic.py for PDF, SVG and PNG, or use --pdf-only without Poppler.
"""

import argparse
from pathlib import Path
import subprocess
import matplotlib as mpl
import numpy as np
from matplotlib import patches
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.special import fresnel
from scipy.optimize import brentq


LABEL_PAD = 15
WIDTH, HEIGHT = 0.96 * 440 + LABEL_PAD, 302
LEFT, RIGHT = 37, 405
STAR = (LEFT + RIGHT) / 2
FREQ, MID, RATE, BASE = 58, 177, 128, 231
INK, BLUE = "#1A2D3F", "#095F9C"
TEAL, RED, OCHRE = "#007665", "#C34632", "#905006"
VIOLET = "#823764"
DASH = (0, (2, 2))
EFFECTIVE = np.sqrt(2 * np.pi)
R = 0.244  # Exaggerated gamma/sqrt(alpha) for band visibility only.


def x(z):
    return STAR + UNIT * z


def envelope(z):
    s, c = fresnel(np.asarray(z) / np.sqrt(np.pi))
    return np.sqrt(np.pi) * ((0.5 + c) + 1j * (0.5 + s))


def event(i):
    """Landmarks of the leading Fresnel solution for the schematic time guides."""
    return brentq(lambda z: z * z / 2 - np.angle(envelope(z)) - i * np.pi / 2, 0, 12)


Z_END = event(15)
UNIT = (RIGHT - STAR) / Z_END
STYLE = {
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsmath}",
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 10.75,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "path.simplify": False,
}


def label(ax, x, y, text, color=INK, align="center", angle=0):
    ax.text(x, y, text, ha=align, va="center", color=color, rotation=angle, zorder=12)


def line(ax, p, q, color, width, layer=4, style="-"):
    ax.plot(*zip(p, q), color=color, lw=width, ls=style, zorder=layer)


def dot(ax, p, radius, fill, edge="none", width=0.7):
    ax.add_patch(patches.Circle(p, radius, fc=fill, ec=edge, lw=width, zorder=8))


def polygon(ax, vertices, color, layer):
    ax.add_patch(
        patches.Polygon(vertices, closed=True, fc=color, ec="none", zorder=layer)
    )


def rect(ax, x, y, width, height, color, layer):
    ax.add_patch(
        patches.Rectangle((x, y), width, height, fc=color, ec="none", zorder=layer)
    )


def arrow(ax, p, q, color, width=0.85, head=4, breadth=3.3, both=False):
    """Place the arrowhead exactly at the requested coordinate."""
    p, q = np.asarray(p), np.asarray(q)
    v = (q - p) / np.linalg.norm(q - p)
    side = np.array([-v[1], v[0]]) * (breadth / 2)
    start = p + 0.84 * head * v if both else p
    line(ax, start, q - 0.80 * head * v, color, width, 6)
    ends = [(q, v), (p, -v)] if both else [(q, v)]
    for tip, axis in ends:
        base = tip - head * axis
        polygon(
            ax, [tip, base + side, tip - 0.82 * head * axis, base - side], color, 6.1
        )


SLOPE = 0.143
BAND = R * UNIT * SLOPE
GAIN, AMPLITUDE = 17.3, 9.05
GOLD = "#BC7518"
POSITIVE = "#9EDACB"
NEGATIVE = "#F5B7A6"


def drive_y(c):
    return FREQ + SLOPE * (c - STAR)


def frequency(ax):
    # In the schematic the half-width and the entry/exit coordinates are
    # locked to the slope, even though the narrow bandwidth is exaggerated.
    l, r = x(-R), x(R)

    yt = BAND_MARK
    bottom = TIME
    rect(ax, l, bottom, r - l, yt - bottom, "#FFF0D4", 0.82)
    for c in (l, r):
        line(ax, (c, bottom), (c, yt), GOLD, 0.57, 1, (0, (2.4, 2.8)))

    # The frequency sweep meets the fixed mode frequency at t_*.
    polygon(ax, [(STAR, FREQ), (RIGHT, FREQ), (RIGHT, drive_y(RIGHT))], "#CBEAE4", 1.3)
    rect(ax, LEFT, FREQ - BAND, RIGHT - LEFT, 2 * BAND, "#F8D187", 1.5)
    for side in [-1, 1]:
        yy = FREQ + side * BAND
        line(ax, (LEFT, yy), (RIGHT, yy), GOLD, 0.68, 2)
    line(ax, (LEFT, FREQ), (RIGHT, FREQ), OCHRE, 0.56, 2, (0, (3.1, 2.5)))
    line(ax, (LEFT, drive_y(LEFT)), (RIGHT, drive_y(RIGHT)), BLUE, 1.35, 4)
    for c in (l, r):
        dot(ax, (c, drive_y(c)), 1.97, OCHRE, "white", 0.7)

    label(ax, LEFT + 8, FREQ + 10, r"Resonance $\omega_0$", OCHRE, "left")
    angle = np.rad2deg(np.arctan(SLOPE))
    label(ax, 351, drive_y(351) + 9.5, r"GW frequency $\omega_d(t)$", BLUE, angle=angle)
    label(ax, RIGHT - 4, FREQ - 11.5, r"Bandwidth $2\gamma$", OCHRE, "right")
    label(ax, 153, drive_y(153) - 10, r"$\alpha=\dot\omega_d$", BLUE, angle=angle)
    c = RIGHT + 3
    for s in [-1, 1]:
        arrow(ax, (c, FREQ + s * 11.5), (c, FREQ + s * BAND), OCHRE, 0.76, 3.55, 3.28)


# Place strain crests at the two growth extrema without changing the envelope.
Z0, Z1 = event(0), event(2)
K = (6 * np.pi - 0.5 * (Z1**2 - Z0**2)) / (Z1 - Z0)
PHASE0 = -K * Z0 - 0.5 * Z0**2


def traces(z):
    carrier = K * z + PHASE0
    phi = carrier + z * z / 2
    # Use the displacement phase convention u = -i B exp(i carrier).
    # The velocity is in units of the carrier frequency.
    u = -1j * (np.exp(1j * carrier) * envelope(z))
    return u.real, -u.imag + np.sin(phi) / K, np.cos(phi)


grid = np.linspace(-Z_END, Z_END, 8401)
roots = [event(i) for i in range(16)]
for index in (1, 2):
    values = traces(grid)[index]
    for i in np.flatnonzero(values[:-1] * values[1:] < 0):
        roots.append(
            brentq(lambda z: traces(z)[index], grid[i], grid[i + 1], xtol=1e-14)
        )
Z = np.unique(np.r_[grid, roots, 0.0])
X = x(Z)
U, V, H = traces(Z)
B = envelope(Z)
AMP = np.abs(B)
DRIVE = np.exp(0.5j * Z**2)
G = np.real(DRIVE * B.conjugate()) / AMP


def waveforms(ax):
    a, sep = 7.6, SEP
    velocity, drive = V, H
    for y, col, trace in [
        (MID - sep, BLUE, drive),
        (MID + sep, VIOLET, velocity / EFFECTIVE),
    ]:
        line(ax, (LEFT, y), (RIGHT, y), "#BCCBD3", 0.47, 1.6)
        ax.plot(X, y + a * trace, color=col, lw=1.08, zorder=4)
    # The signal crosses zero at each marked drive crest. At these two
    # times the correction to the leading velocity vanishes.
    for i, col, face, sgn in [(0, TEAL, "#D8F2E9", 1), (2, RED, "#FCE2D9", -1)]:
        z = event(i)
        c = x(z)
        f = MID - sep + a
        v = MID + sep + a * traces(z)[1] / EFFECTIVE
        g = RATE + sgn * GAIN
        line(ax, (c, f), (c, v), col, 0.83, 2.4)
        rect(ax, c - 4.7, MID - a - sep - 2.7, 9.4, 2 * (a + sep + 2.7), face, 1)
        for y in [f, v, g]:
            dot(ax, (c, y), 2.01, col, "white", 0.7)
        line(ax, (c, f), (c, g), col, 0.7, 2.3, (0, (2.1, 2.4)))
        end = BASE + AMPLITUDE * abs(envelope(z))
        line(ax, (c, v), (c, end), col, 0.63, 2.3, (0, (2.1, 2.6)))
        dot(ax, (c, end), 1.95, col, "white", 0.7)
        dot(ax, (c, BASE), 1.58, "white", col, 0.8)


def growth(ax):
    for sign, ink, face in [(1, TEAL, POSITIVE), (-1, RED, NEGATIVE)]:
        mask = sign * G >= -1e-10
        ax.fill_between(X, RATE, RATE + GAIN * G, where=mask, fc=face, zorder=1.42)
        ax.plot(
            X, np.where(mask, RATE + GAIN * G, np.nan), color=ink, lw=1.04, zorder=4
        )
    line(ax, (LEFT, RATE), (RIGHT, RATE), "#728695", 0.68, 3)


def signal(ax):
    y = BASE + AMPLITUDE * AMP
    level = BASE + AMPLITUDE * EFFECTIVE

    response = U
    line(ax, (LEFT, BASE), (RIGHT, BASE), "#B4A6B1", 0.55, 1.2)
    ax.plot(
        X, BASE + AMPLITUDE * response, color=VIOLET, lw=0.8, alpha=0.485, zorder=1.7
    )
    ax.plot(X, BASE - AMPLITUDE * AMP, color=VIOLET, lw=0.6, alpha=0.20, zorder=1.6)

    ax.plot(X, y, color=VIOLET, lw=1.28, zorder=4)
    line(ax, (x(1.4), level), (RIGHT, level), "#6D6473", 0.68, 2, (0, (4.4, 3.3)))
    # The tangent spans the final amplitude in sqrt(2 pi) units of z.
    z = Z0
    t0 = z - abs(envelope(z))
    l, r = x(t0), x(t0 + EFFECTIVE)
    line(ax, (l, BASE), (r, level), "white", 2.2, 4.8)
    line(ax, (l, BASE), (r, level), TEAL, 1.05, 5.2, (0, (3.1, 1.9)))
    line(ax, (r, level), (x(1.4), level), "#6D6473", 0.7, 2)

    y = WIDE_MARK
    for edge, ya in [(l, BASE), (r, level)]:
        line(ax, (edge, ya), (edge, BAND_MARK + 2), TEAL, 0.66, 2, DASH)
        line(ax, (edge, BAND_MARK + 18), (edge, y), TEAL, 0.66, 2, DASH)

    intervals(ax, l, r, y)


def intervals(ax, l, r, y):
    a, b = x(-R), x(R)

    def dimension(left, right, height, ink):
        for edge in (left, right):
            line(ax, (edge, height + 3), (edge, height - 3), ink, 0.8, 5)
        arrow(ax, (left, height), (right, height), ink, 0.95, 4.05, 4.0, both=True)

    dimension(l, r, y, TEAL)
    dimension(a, b, BAND_MARK, OCHRE)

    label(ax, (l + r) / 2, y + 10, r"Effective growth time $\tau_{\rm eff}$", TEAL)
    label(ax, STAR, BAND_MARK + 10, r"Time in band $\tau_{\rm cross}$", OCHRE)


BAND_MARK, WIDE_MARK = BASE + 29, BASE + 52


def title(ax, c, y, txt, size=10.45, align="center"):
    if mpl.rcParams["text.usetex"]:
        txt = r"\textsf{\textbf{" + txt + "}}"
        font = {}
    else:
        font = {"fontfamily": "sans-serif", "fontweight": "bold"}
    ax.text(
        c,
        y,
        txt,
        ha=align,
        va="center",
        fontsize=size,
        color=INK,
        zorder=12,
        **font,
    )


TIME, SEP = 21, 11.45


def draw_labels_and_axes(ax):
    for y, t, c in [
        (BASE, r"\mathrm{Re}\,u(t)", VIOLET),
        (MID + SEP, r"\mathrm{Re}\,\dot u(t)", VIOLET),
        (MID - SEP, r"h(t)", BLUE),
    ]:
        ax.text(
            LEFT - 9, y, "$" + t + "$", fontsize=11.8, color=c, va="center", ha="right"
        )

    label(ax, LEFT + 4, MID - SEP - 18, r"GW strain", BLUE, "left")
    label(ax, LEFT + 4, RATE - 16, r"Growth rate", INK, "left")
    label(
        ax,
        LEFT + 70,
        RATE - 16,
        r"$\frac{\mathrm{d}|u|}{\mathrm{d}t}\propto\cos\,\Delta\varphi$",
        INK,
        "left",
    )
    arrow(ax, (LEFT, FREQ - 18), (LEFT, FREQ + 24), INK, 1.04, 5.2, 4.6)
    line(ax, (LEFT - 2, FREQ), (LEFT + 2, FREQ), INK, 1, 7)

    label(ax, LEFT - 18, FREQ, r"Frequency $\omega$", INK, angle=90)

    # Project the selected times onto the detached common axis.
    for i in [0, 2]:
        c = x(event(i))
        line(
            ax,
            (c, RATE + GAIN * (1 if i == 0 else -1)),
            (c, TIME),
            "#B2BFC6",
            0.56,
            1.36,
            (0, (2.1, 2.6)),
        )
        dot(ax, (c, TIME), 1.7, TEAL if i == 0 else RED, "white", 0.52)
    arrow(ax, (LEFT - 10, TIME), (RIGHT + 10, TIME), INK, 1.15, 7.2, 6.2)
    line(ax, (STAR, TIME), (STAR, TIME - 4), INK, 1)
    label(ax, STAR, TIME - 10.5, r"$t_*$")
    title(ax, RIGHT + 5, TIME - 10.5, r"Time $t$", 11.7, "right")


def make_figure():
    fig = Figure(figsize=(WIDTH / 72.27, HEIGHT / 72.27))
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(-LABEL_PAD, WIDTH - LABEL_PAD), ylim=(0, HEIGHT), aspect="equal")
    ax.set_axis_off()
    frequency(ax)
    waveforms(ax)
    growth(ax)
    signal(ax)
    draw_labels_and_axes(ax)
    return fig


def render(outdir, pdf_only=False):
    outdir.mkdir(parents=True, exist_ok=True)
    stem = outdir / "fig01-coherent-excitation"
    pdf = stem.with_suffix(".pdf")
    with mpl.rc_context(STYLE):
        make_figure().savefig(pdf, metadata={"Title": "Figure 1", "CreationDate": None})
    if not pdf_only:
        subprocess.run(
            ["pdftocairo", "-svg", pdf, stem.with_suffix(".svg")], check=True
        )
        subprocess.run(
            ["pdftocairo", "-png", "-singlefile", "-r", "300", pdf, stem], check=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent / "reproduced")
    parser.add_argument(
        "--pdf-only", action="store_true", help="Skip SVG and PNG export."
    )
    render(**vars(parser.parse_args()))
