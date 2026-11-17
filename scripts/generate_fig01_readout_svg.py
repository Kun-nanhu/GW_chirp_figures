# Adapted from GW_Chirp_Cavity_Schematic/02_generate_fast_sweep_readout_svg.py.

"""Generate an Illustrator-editable fast-sweep cavity response waveform.

The output is a transparent SVG containing one smooth Bezier path.  Adjust the
parameters in the USER PARAMETERS block and rerun this script when a different
rise time, ringdown time, peak position, or oscillation density is required.
"""

from __future__ import annotations

import math
from pathlib import Path


# ---------------------------- USER PARAMETERS ---------------------------- #
WIDTH = 1200
HEIGHT = 360
X_MARGIN = 24
Y_CENTER = HEIGHT / 2

COLOR = "#1464F4"
STROKE_WIDTH = 5.0

PEAK_AMPLITUDE = 145.0
PEAK_POSITION = 0.355       # Horizontal location of the maximum response.
RISE_WIDTH = 0.032          # Smaller -> shorter amplitude-growth process.
DECAY_TIME = 0.205          # Larger -> longer post-resonance ringdown.
CARRIER_CYCLES = 30.5       # Number of oscillations across the full width.
RESIDUAL_FLOOR = 0.0035     # Keeps the far tails visually continuous.

# Eight to ten samples per oscillation are sufficient after Bezier smoothing.
NUMBER_OF_POINTS = 320

OUTPUT_NAME = "fast_sweep_readout_waveform.svg"
# ------------------------------------------------------------------------ #


def envelope(t: float) -> float:
    """Asymmetric fast-sweep envelope: short Gaussian rise, long ringdown."""
    if t <= PEAK_POSITION:
        z = (t - PEAK_POSITION) / RISE_WIDTH
        value = math.exp(-0.5 * z * z)
    else:
        value = math.exp(-(t - PEAK_POSITION) / DECAY_TIME)
    return RESIDUAL_FLOOR + (1.0 - RESIDUAL_FLOOR) * value


def waveform(t: float) -> float:
    """Carrier phase chosen so the envelope maximum coincides with a crest."""
    phase_offset = math.pi / 2 - 2 * math.pi * CARRIER_CYCLES * PEAK_POSITION
    phase = 2 * math.pi * CARRIER_CYCLES * t + phase_offset
    return envelope(t) * math.sin(phase)


def build_points() -> list[tuple[float, float]]:
    usable_width = WIDTH - 2 * X_MARGIN
    points: list[tuple[float, float]] = []
    for index in range(NUMBER_OF_POINTS):
        t = index / (NUMBER_OF_POINTS - 1)
        x = X_MARGIN + usable_width * t
        y = Y_CENTER - PEAK_AMPLITUDE * waveform(t)
        points.append((x, y))
    return points


def catmull_rom_path(points: list[tuple[float, float]]) -> str:
    """Convert samples into a smooth cubic Bezier path with few anchor points."""
    if len(points) < 2:
        raise ValueError("At least two points are required")

    commands = [f"M {points[0][0]:.3f},{points[0][1]:.3f}"]
    for index in range(len(points) - 1):
        p0 = points[index - 1] if index > 0 else points[index]
        p1 = points[index]
        p2 = points[index + 1]
        p3 = points[index + 2] if index + 2 < len(points) else p2

        c1x = p1[0] + (p2[0] - p0[0]) / 6.0
        c1y = p1[1] + (p2[1] - p0[1]) / 6.0
        c2x = p2[0] - (p3[0] - p1[0]) / 6.0
        c2y = p2[1] - (p3[1] - p1[1]) / 6.0
        commands.append(
            f"C {c1x:.3f},{c1y:.3f} {c2x:.3f},{c2y:.3f} "
            f"{p2[0]:.3f},{p2[1]:.3f}"
        )
    return " ".join(commands)


def build_svg(path_data: str) -> str:
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
     width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">
  <title>Fast-sweep cavity readout waveform</title>
  <desc>Short coherent growth followed by a long exponentially decaying ringdown.</desc>
  <g id="fast_sweep_waveform" inkscape:groupmode="layer" inkscape:label="fast_sweep_waveform">
    <path id="response_curve"
          d="{path_data}"
          fill="none"
          stroke="{COLOR}"
          stroke-width="{STROKE_WIDTH}"
          stroke-linecap="round"
          stroke-linejoin="round"/>
  </g>
</svg>
'''


def main() -> None:
    output_dir = Path(__file__).resolve().parents[1] / "work" / "fig01"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / OUTPUT_NAME
    path_data = catmull_rom_path(build_points())
    output_path.write_text(build_svg(path_data), encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
