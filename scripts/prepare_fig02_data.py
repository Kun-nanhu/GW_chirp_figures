"""Extract the sampled curves used in version4 Figure 2."""

# Adapted from time_domain_solution/04_time_domain_chirp_limits.ipynb.

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

WORK_DIR = Path(__file__).resolve().parents[1] / "work" / "fig02"
EDGE_FRACTION = 0.01
MAX_PLOT_POINTS = 15_000
T_STAR = 0.0
SLOW_WINDOW = 5.0


def get(data, *keys):
    for key in keys:
        if key in data.files:
            return np.asarray(data[key])
    raise KeyError(f"None of {keys} found. Available keys: {data.files}")


def load_numerical(path, max_envelope_points=80000, chunk_size=1000000, overlap=65536):
    """Load a numerical trace and extract its envelope in overlapping chunks.

    Chunking avoids the large temporary complex array created by applying
    ``hilbert`` to the full high-cadence record.  Sampling is performed only
    after the analytic signal is formed, so the carrier-scale information
    needed for the envelope is retained.
    """
    with np.load(path) as d:
        t = get(d, "t", "time_s", "time_axis")
        x = get(d, "x", "displacement", "xc_full")
        f0, Q, alpha = float(d["f0"]), float(d["Q"]), float(d["alpha"])

    span = t[-1] - t[0]
    i0 = np.searchsorted(t, t[0] + EDGE_FRACTION * span, side="left")
    i1 = np.searchsorted(t, t[-1] - EDGE_FRACTION * span, side="right")
    stride = max(1, int(np.ceil((i1 - i0) / max_envelope_points)))
    x_mean = float(np.mean(x))
    t_parts, env_parts = [], []

    for core_start in range(i0, i1, chunk_size):
        core_end = min(core_start + chunk_size, i1)
        ext_start = max(0, core_start - overlap)
        ext_end = min(len(x), core_end + overlap)
        env_ext = np.abs(hilbert(x[ext_start:ext_end] - x_mean))

        first = core_start + (- (core_start - i0)) % stride
        idx = np.arange(first, core_end, stride)
        t_parts.append(t[idx].copy())
        env_parts.append(env_ext[idx - ext_start].copy())

    return (np.concatenate(t_parts), np.concatenate(env_parts),
            f0, Q, alpha)


def thin(*arrays, max_points=MAX_PLOT_POINTS):
    n = len(arrays[0])
    stride = max(1, int(np.ceil(n / max_points)))
    return tuple(a[::stride] for a in arrays)


def prepare_slow(numerical_path, theory_path):
    t_sn, env_sn, f0_s, Q_s, alpha_s = load_numerical(numerical_path)

    with np.load(theory_path) as d:
        t_st = get(d, "t", "time_s", "time_axis")
        env_st = get(d, "x_abs_norm_slow")

    omega0_s = 2 * np.pi * f0_s
    gamma_s = omega0_s / (2 * Q_s)

    # Natural ultra-slow coordinate: Delta/gamma ~ alpha(t-t*)/gamma
    x_sn = alpha_s * (t_sn - T_STAR) / gamma_s
    x_st = alpha_s * (t_st - T_STAR) / gamma_s

    mask_sn = (x_sn >= -SLOW_WINDOW) & (x_sn <= SLOW_WINDOW)
    mask_st = (x_st >= -SLOW_WINDOW) & (x_st <= SLOW_WINDOW)

    x_sn, env_sn = thin(x_sn[mask_sn], env_sn[mask_sn])
    x_st_raw, env_st_raw = x_st[mask_st], env_st[mask_st]

    # Put theory on the numerical plotting grid
    env_st_plot = np.interp(x_sn, x_st_raw, env_st_raw)
    return dict(
        detuning_over_gamma=x_sn,
        numerical_envelope=env_sn,
        theory_envelope=env_st_plot,
        f0_hz=f0_s,
        quality_factor=Q_s,
        alpha_rad_s2=alpha_s,
        resonance_time_s=T_STAR,
    )


def prepare_fast(numerical_path, theory_path):
    t_fn, env_fn, f0_f, Q_f, alpha_f = load_numerical(numerical_path)

    with np.load(theory_path) as d:
        t_ft = get(d, "t", "time_s", "time_axis")
        env_ft = get(d, "x_abs_norm_theory")
        t0_fast = float(d["t0"]) if "t0" in d.files else None

    # Common numerical/theory range
    tmin = max(t_fn[0], t_ft[0])
    tmax = min(t_fn[-1], t_ft[-1])
    mask = (t_fn >= tmin) & (t_fn <= tmax)

    t_fc, env_fn = t_fn[mask], env_fn[mask]
    env_ft_interp = np.interp(t_fc, t_ft, env_ft)

    # Fast dimensionless coordinate
    x_fc = np.sqrt(alpha_f) * (t_fc - T_STAR)
    x_fc, env_fn, env_ft_interp = thin(x_fc, env_fn, env_ft_interp)

    # Theoretical peak t0
    if t0_fast is None:
        i0 = np.nanargmax(env_ft_interp)
        t0_fast = T_STAR + x_fc[i0] / np.sqrt(alpha_f)
    return dict(
        scaled_time=x_fc,
        numerical_envelope=env_fn,
        theory_envelope=env_ft_interp,
        f0_hz=f0_f,
        quality_factor=Q_f,
        alpha_rad_s2=alpha_f,
        resonance_time_s=T_STAR,
        theory_peak_time_s=t0_fast,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--green-dir", type=Path, default=WORK_DIR / "solution_chirp_Green")
    parser.add_argument("--theory-dir", type=Path, default=WORK_DIR / "solution_chirp_theory")
    parser.add_argument("--output-dir", type=Path, default=WORK_DIR / "plot_data")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, alpha_tag, prepare in (
        ("slow", "9.0e-06", prepare_slow),
        ("fast", "4.0e+00", prepare_fast),
    ):
        tag = f"Q1.0e+06_f01.9e+03_alpha{alpha_tag}.npz"
        numerical_path = args.green_dir / f"green_chirp_response_{tag}"
        theory_path = args.theory_dir / f"sec23_theory_{tag}"
        output_path = args.output_dir / f"{name}_chirp_plot.npz"
        print(f"Preparing {name} chirp from {numerical_path.name}", flush=True)
        np.savez_compressed(output_path, **prepare(numerical_path, theory_path))
        print(f"Wrote {output_path}", flush=True)


if __name__ == "__main__":
    main()
