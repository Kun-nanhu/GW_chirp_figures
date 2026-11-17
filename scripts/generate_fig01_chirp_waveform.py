# Adapted from GW_Chirp_Cavity_Schematic/01_generate_chirp_waveform.ipynb.

from pathlib import Path

output_dir = Path(__file__).resolve().parents[1] / "work" / "fig01"
output_dir.mkdir(parents=True, exist_ok=True)

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Chirp waveform tuned to match the schematic reference
# ============================================================

t = np.linspace(0.0, 1.0, 4000)

# Constant amplitude
A = 1.0

# ------------------------------------------------------------
# Instantaneous frequency:
#
#     f(t) = f0 + delta_f * t^p
#
# Tuned to give:
#   - about 18 cycles in total
#   - smooth frequency increase
#   - final frequency about 3 times the initial frequency
# ------------------------------------------------------------

f0 = 10.0
delta_f = 20.0
p = 1.5

# Phase = 2*pi * integral f(t) dt
phi = 2 * np.pi * (
    f0 * t
    + delta_f / (p + 1.0) * t**(p + 1.0)
)

h = A * np.sin(phi)

# ============================================================
# Figure
# ============================================================

fig, ax = plt.subplots(
    figsize=(16, 2.0),
    facecolor="none"
)

ax.set_facecolor("none")

ax.plot(
    t,
    h,
    color="#5A86FF",
    linewidth=2.2,
    solid_capstyle="round",
    solid_joinstyle="round"
)

# ============================================================
# Clean schematic appearance
# ============================================================

ax.set_xlim(0, 1)
ax.set_ylim(-1.08, 1.08)

ax.axis("off")

plt.subplots_adjust(
    left=0,
    right=1,
    top=1,
    bottom=0
)

# ============================================================
# Export
# ============================================================

plt.savefig(
    output_dir / "chirp_waveform.pdf",
    format="pdf",
    transparent=True,
    bbox_inches="tight",
    pad_inches=0
)

plt.savefig(
    output_dir / "chirp_waveform.png",
    dpi=300,
    transparent=True,
    bbox_inches="tight",
    pad_inches=0
)

plt.close(fig)
