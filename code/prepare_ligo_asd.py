"""Reproduce the line-cleaned LIGO Livingston O4b ASD used in Figure 6."""

import argparse
import ast
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import median_filter


def read_gwtc_figure_data(path):
    """Extract the two Livingston O4b arrays from the LVK plotting script."""
    array_names = ("f_llo_o4b", "h_llo_o4b")
    arrays = {}
    tree = ast.parse(path.read_bytes(), filename=str(path))
    for statement in tree.body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            continue
        target = statement.targets[0]
        if not isinstance(target, ast.Name) or target.id not in array_names:
            continue
        if not isinstance(statement.value, (ast.List, ast.Tuple)):
            raise ValueError(f"Expected a sequence of numbers for {target.id} in {path}")
        values = []
        for item in statement.value.elts:
            if (
                isinstance(item, ast.Call)
                and isinstance(item.func, ast.Attribute)
                and isinstance(item.func.value, ast.Name)
                and item.func.value.id == "np"
                and item.func.attr == "float64"
                and len(item.args) == 1
                and not item.keywords
            ):
                item = item.args[0]
            value = ast.literal_eval(item)
            if type(value) not in (int, float):
                raise ValueError(f"Expected a number in {target.id} in {path}")
            values.append(value)
        arrays[target.id] = np.asarray(values, dtype=float)

    if not all(name in arrays for name in array_names):
        raise ValueError(f"Expected both Livingston O4b arrays in {path}")
    frequency, asd = (arrays[name] for name in array_names)
    if frequency.size == 0 or frequency.shape != asd.shape:
        raise ValueError(f"Expected nonempty Livingston O4b arrays of the same length in {path}")
    return frequency, asd


# ============================================================
# Input / output
# ============================================================

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--gwtc-figure-data", type=Path, metavar="PATH",
    help="Read the original GWTC-5.0 data_behind_fig2.py instead of the bundled CSV.",
)
parser.add_argument("--output-dir", type=Path, default=root / "reproduced" / "ligo")
args = parser.parse_args()

output_dir = args.output_dir
output_path = output_dir / "LLO_O4b_ASD_simple.csv"


# ============================================================
# Frequency range
# ============================================================

f_min = 10.0
f_max = 5000.0

# Boundary between sparse-line and dense-line treatments
f_transition = 900


# ============================================================
# Low-frequency filter parameters below f_transition
# ============================================================

window_low = 11
sigma_threshold = 3.0
min_spike_factor = 1.4
max_spike_run = 8

# Expand detected peak tops into their shoulders
shoulder_factor = 1.08
max_expand_points = 7
merge_gap = 1


# ============================================================
# High-frequency filter parameters at or above f_transition
# ============================================================

# Estimate local broadband floor from the lower part of the
# ASD distribution inside a moving window.
quantile_window = 25
baseline_quantile = 0.25

# Raw ASD must exceed estimated broadband floor by this factor
# before being replaced.
high_f_spike_factor = 1.30


# ============================================================
# Load data
# ============================================================

expected_columns = ("frequency_hz", "asd_1_per_sqrt_hz")
if args.gwtc_figure_data is not None:
    f, asd = read_gwtc_figure_data(args.gwtc_figure_data)
else:
    input_path = root / "data" / "ligo" / "LLO_O4b_ASD.csv"
    tab = np.genfromtxt(
        input_path,
        delimiter=",",
        names=True,
        dtype=float,
        encoding="utf-8"
    )

    if tab.dtype.names != expected_columns:
        raise ValueError(
            f"Unexpected CSV columns: {tab.dtype.names}; "
            f"expected {expected_columns}"
        )

    f = np.asarray(tab["frequency_hz"], dtype=float)
    asd = np.asarray(tab["asd_1_per_sqrt_hz"], dtype=float)


# ============================================================
# Basic cleaning
# ============================================================

valid = (
    np.isfinite(f)
    & np.isfinite(asd)
    & (f > 0.0)
    & (asd > 0.0)
    & (f >= f_min)
    & (f <= f_max)
)

f = f[valid]
asd = asd[valid]

# Sort
order = np.argsort(f)
f = f[order]
asd = asd[order]


# ============================================================
# Handle duplicate frequencies
#
# If duplicates exist, use the median ASD at that frequency.
# ============================================================

f_unique, inverse = np.unique(f, return_inverse=True)

if len(f_unique) != len(f):

    asd_unique = np.empty_like(f_unique)

    for i in range(len(f_unique)):
        asd_unique[i] = np.median(asd[inverse == i])

    print(
        f"Removed {len(f) - len(f_unique)} duplicate frequency entries."
    )

    f = f_unique
    asd = asd_unique


if not np.all(np.diff(f) > 0):
    raise RuntimeError(
        "Frequency grid is not strictly increasing after cleaning."
    )


# ============================================================
# Final arrays / masks
# ============================================================

asd_clean = asd.copy()

low_mask = f < f_transition
high_mask = f >= f_transition

modified_low = np.zeros(len(f), dtype=bool)
modified_high = np.zeros(len(f), dtype=bool)


# ============================================================
# PART I: low frequency (< 900 Hz)
# Hampel/MAD narrow-line detection
# ============================================================

f_low = f[low_mask]
asd_low = asd[low_mask]
log_asd_low = np.log(asd_low)

if window_low % 2 == 0:
    window_low += 1

# Local median broadband reference
local_median = median_filter(
    log_asd_low,
    size=window_low,
    mode="nearest"
)

residual = log_asd_low - local_median

# Robust local scatter using MAD
local_mad = median_filter(
    np.abs(residual),
    size=window_low,
    mode="nearest"
)

local_sigma = 1.4826 * local_mad

# Require both MAD significance and multiplicative excess
threshold = np.maximum(
    sigma_threshold * local_sigma,
    np.log(min_spike_factor)
)

candidate = residual > threshold


# ============================================================
# Keep only narrow low-frequency candidate runs
# ============================================================

spike_low = np.zeros_like(candidate, dtype=bool)

indices = np.where(candidate)[0]

if len(indices) > 0:

    runs = np.split(
        indices,
        np.where(np.diff(indices) != 1)[0] + 1
    )

    for run in runs:
        if len(run) <= max_spike_run:
            spike_low[run] = True


# ============================================================
# Expand low-frequency detected peaks into shoulders
# ============================================================

ratio_to_baseline = np.exp(log_asd_low - local_median)

initial_spikes = np.where(spike_low)[0]

for i in initial_spikes:

    # Expand left
    for step in range(1, max_expand_points + 1):

        j = i - step

        if j < 0:
            break

        if ratio_to_baseline[j] > shoulder_factor:
            spike_low[j] = True
        else:
            break

    # Expand right
    for step in range(1, max_expand_points + 1):

        j = i + step

        if j >= len(asd_low):
            break

        if ratio_to_baseline[j] > shoulder_factor:
            spike_low[j] = True
        else:
            break


# ============================================================
# Merge low-frequency spike regions separated by very small gaps
# ============================================================

masked_idx = np.where(spike_low)[0]

if len(masked_idx) > 1:

    for i in range(len(masked_idx) - 1):

        left = masked_idx[i]
        right = masked_idx[i + 1]

        gap = right - left - 1

        if 0 < gap <= merge_gap:
            spike_low[left:right + 1] = True


# ============================================================
# Replace low-frequency spectral lines
#
# Only masked values are changed.
# Use log(f)-log(ASD) interpolation through clean points.
# ============================================================

good_low = ~spike_low

asd_low_clean = asd_low.copy()

if np.any(spike_low):

    log_interp = np.interp(
        np.log(f_low[spike_low]),
        np.log(f_low[good_low]),
        np.log(asd_low[good_low])
    )

    asd_low_clean[spike_low] = np.exp(log_interp)


asd_clean[low_mask] = asd_low_clean
modified_low[np.where(low_mask)[0][spike_low]] = True


# ============================================================
# PART II: high frequency (>= 900 Hz)
# Rolling lower-quantile broadband-floor estimator
# ============================================================

f_high = f[high_mask]
asd_high = asd[high_mask]
log_asd_high = np.log(asd_high)


def rolling_quantile(x, window, q):
    """
    Rolling quantile without changing the original frequency grid.
    """
    if window % 2 == 0:
        window += 1

    half = window // 2
    out = np.empty_like(x)

    for i in range(len(x)):

        lo = max(0, i - half)
        hi = min(len(x), i + half + 1)

        out[i] = np.quantile(
            x[lo:hi],
            q
        )

    return out


# Estimate local broadband lower envelope
log_baseline_high = rolling_quantile(
    log_asd_high,
    quantile_window,
    baseline_quantile
)

baseline_high = np.exp(log_baseline_high)

# Identify points significantly above the broadband floor
ratio_high = asd_high / baseline_high

spike_high = ratio_high > high_f_spike_factor


# ============================================================
# Replace high-frequency contaminated points
#
# Keep ALL non-spike raw points exactly unchanged.
# ============================================================

asd_high_clean = asd_high.copy()

asd_high_clean[spike_high] = baseline_high[spike_high]

asd_clean[high_mask] = asd_high_clean
modified_high[np.where(high_mask)[0][spike_high]] = True


# ============================================================
# Combined modification mask
# ============================================================

modified = modified_low | modified_high


# ============================================================
# Diagnostics
# ============================================================

n_total = len(f)
n_low = np.count_nonzero(modified_low)
n_high = np.count_nonzero(modified_high)
n_modified = np.count_nonzero(modified)

print("=== O4b broadband ASD line removal ===")
print(f"Input points           : {n_total}")
print(f"Modified below {f_transition:g} Hz: {n_low}")
print(f"Modified at/above {f_transition:g} Hz: {n_high}")
print(f"Total modified         : {n_modified}")
print(f"Preserved unchanged    : {n_total - n_modified}")
print(f"Modified fraction      : {100*n_modified/n_total:.3f}%")
print(f"Frequency range        : {f[0]:.6g} -- {f[-1]:.6g} Hz")

print("\nHigh-frequency settings:")
print(f"quantile window        : {quantile_window}")
print(f"baseline quantile      : {baseline_quantile}")
print(f"high-f spike factor    : {high_f_spike_factor}")


# ============================================================
# Print modified points
# ============================================================

print("\nModified points:")

for i in np.where(modified)[0]:

    region = "LOW " if f[i] < f_transition else "HIGH"

    print(
        f"{region}  "
        f"{f[i]:10.3f} Hz : "
        f"{asd[i]:.5e} -> {asd_clean[i]:.5e} "
        f"(factor {asd[i]/asd_clean[i]:.3f})"
    )


# ============================================================
# Save
#
# Frequency grid is retained.
# Only identified spectral-line points are modified.
# ============================================================

output_dir.mkdir(parents=True, exist_ok=True)
np.savetxt(
    output_path,
    np.column_stack((f, asd_clean)),
    delimiter=",",
    header="frequency_hz,asd_1_per_sqrt_hz",
    comments="",
    fmt="%.12e"
)

print(f"\nSaved cleaned O4b ASD to:\n{output_path}")


# ============================================================
# Plot
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 11,
    "axes.labelsize": 14,
    "axes.linewidth": 1.0,
})

fig, ax = plt.subplots(figsize=(8.4, 5.2))

# Raw ASD
ax.loglog(
    f,
    asd,
    lw=1.0,
    alpha=0.45,
    label="O4b raw ASD"
)

# Cleaned ASD
ax.loglog(
    f,
    asd_clean,
    lw=1.8,
    label="O4b broadband ASD"
)

# Modified raw points
ax.scatter(
    f[modified],
    asd[modified],
    s=18,
    marker="x",
    zorder=5,
    label="removed spectral-line points"
)

# Show the transition between the two filters.
ax.axvline(
    f_transition,
    lw=1.0,
    ls="--",
    alpha=0.45
)

ax.set_xlim(f_min, f_max)

ax.set_xlabel(
    r"Frequency $f\,[\mathrm{Hz}]$"
)

ax.set_ylabel(
    r"ASD $\sqrt{S_n(f)}\,[\mathrm{Hz}^{-1/2}]$"
)

ax.tick_params(
    which="both",
    direction="out",
    top=True,
    right=True
)

ax.grid(
    True,
    which="major",
    lw=0.8,
    alpha=0.35
)

ax.grid(
    False,
    which="minor"
)

ax.legend(
    frameon=False
)

fig.tight_layout()
fig.savefig(output_dir / "o4b_asd_diagnostic.png", dpi=160)
plt.close(fig)
