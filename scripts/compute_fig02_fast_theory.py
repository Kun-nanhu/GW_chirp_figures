# Adapted from time_domain_solution/02_fast_limit_theory.ipynb.

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

FLOAT = np.float64
WORK_DIR = Path(__file__).resolve().parents[1] / "work" / "fig02"
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Sec23TheoryConfig:
    """
    Theory-envelope calculation based on Sec. 2.3.

    This version uses only the quadratic phase-dephasing time before the peak,

        |Delta(t) tau - 1/2 alpha(t) tau^2| = pi/4,

    takes the branch-switch discontinuity point as the maximum point, and then
    evolves the theory envelope as exp[-gamma (t - t_peak)].

    The saved .npz file name and saved data keys are kept consistent with the
    user's previous version.
    """

    # f0: resonant/reference frequency, in Hz.
    f0: float = 1.2e4

    # Q: mechanical quality factor.
    Q: float = 1.0e6

    # alpha: chirp-rate parameter at resonance, in rad / s^2.
    alpha: float = 1.0

    # A0: source-amplitude normalization in Eq. (2.5).
    A0: float = 1.0

    # phi0: phase offset, in rad.
    phi0: float = 0.0

    # t_min, t_max: calculation window, in s.
    # If both are None, use [-window_gamma/gamma, window_gamma/gamma].
    t_min: Optional[float] = None
    t_max: Optional[float] = None

    # window_gamma: default time-window half-width in units of 1/gamma.
    # This only controls the time axis when reference_npz is None.
    window_gamma: float = 2.0

    # n_samples: number of samples used for the theoretical curve.
    n_samples: int = 200_000

    # reference_npz: optional numerical-solution file.
    # If provided, the theory is evaluated on the same time range as that file.
    reference_npz: Optional[str] = None

    # These are kept for compatibility with the previous data format.
    # They do not enter the active theory curve except that gamma is used
    # for the post-peak ringdown.
    c_gamma: float = 1.0
    c_delta: float = 1.0 / np.pi

    # Relative amplitude/time-scale adjustment for the quadratic phase time.
    c_alpha: float = 1.0

    # If True, replace the post-peak local estimate by gamma ringdown.
    apply_fast_ringdown: bool = True

    # Output directory.
    out_dir: str = "solution_chirp_theory"


def get_array(data: np.lib.npyio.NpzFile, candidate_keys: list[str]) -> np.ndarray:
    """Read an array from an npz file using possible key names."""
    for key in candidate_keys:
        if key in data.files:
            return data[key]

    raise KeyError(
        f"None of the requested keys {candidate_keys} were found. "
        f"Available keys are: {data.files}"
    )


def oscillator_parameters(config: Sec23TheoryConfig) -> tuple[float, float, float]:
    """
    Return omega0, gamma, and Omega0.

    omega0: undamped angular resonance frequency.
    gamma: damping rate, gamma = omega0 / (2Q).
    Omega0: damped angular resonance frequency.
    """
    if config.f0 <= 0.0:
        raise ValueError("f0 must be positive.")

    if config.Q <= 0.5:
        raise ValueError("Q must be larger than 0.5 for an underdamped oscillator.")

    omega0 = 2.0 * np.pi * config.f0
    gamma = omega0 / (2.0 * config.Q)
    Omega0 = np.sqrt(omega0**2 - gamma**2)

    return omega0, gamma, Omega0


def resolve_time_axis(config: Sec23TheoryConfig) -> np.ndarray:
    """
    Construct the time axis for the Sec. 2.3 theory calculation.

    If reference_npz is provided, only the time range of the reference
    solution is used. The number of points is still controlled by
    config.n_samples.
    """
    if config.reference_npz is not None:
        reference_path = WORK_DIR / config.reference_npz

        with np.load(reference_path) as data:
            t_ref = get_array(data, ["t", "time_s", "time_axis"])

        t_min = float(t_ref[0])
        t_max = float(t_ref[-1])

        if t_max <= t_min:
            raise ValueError("The reference time axis must be increasing.")

        if config.n_samples < 2:
            raise ValueError("n_samples must be at least 2.")

        return np.linspace(t_min, t_max, config.n_samples, dtype=FLOAT)

    _, gamma, _ = oscillator_parameters(config)

    if config.t_min is None and config.t_max is None:
        if config.window_gamma <= 0.0:
            raise ValueError("window_gamma must be positive.")

        t_min = -config.window_gamma / gamma
        t_max = config.window_gamma / gamma

    elif config.t_min is not None and config.t_max is not None:
        t_min = float(config.t_min)
        t_max = float(config.t_max)

    else:
        raise ValueError("t_min and t_max must either both be set or both be None.")

    if t_max <= t_min:
        raise ValueError("t_max must be larger than t_min.")

    if config.n_samples < 2:
        raise ValueError("n_samples must be at least 2.")

    return np.linspace(t_min, t_max, config.n_samples, dtype=FLOAT)


def chirp_base(t: np.ndarray, omega0: float, alpha: float) -> np.ndarray:
    """
    Return the chirp-domain factor

        b(t) = 1 - 8 alpha t / (3 omega0).
    """
    return 1.0 - 8.0 * alpha * t / (3.0 * omega0)


def chirp_quantities(
    t: np.ndarray,
    omega0: float,
    alpha: float,
    A0: float,
    phi0: float,
) -> dict[str, np.ndarray]:
    """
    Return A(t), phi(t), omega_d(t), and alpha_d(t) for the inspiral-like chirp.

    The phase model is

        phi(t) = 3 omega0^2 / (5 alpha) * [1 - b(t)^(5/8)] + phi0,

    so that

        omega_d(t) = d phi / dt = omega0 b(t)^(-3/8),
        dot{omega}_d(t) = alpha b(t)^(-11/8).

    The source-amplitude envelope follows

        A(t) = A0 b(t)^(-1/4).
    """
    if alpha <= 0.0:
        raise ValueError("alpha must be positive.")

    b = chirp_base(t, omega0, alpha)

    if np.any(b <= 0.0):
        t_crit = 3.0 * omega0 / (8.0 * alpha)
        raise ValueError(
            "The chirp model requires b(t) = 1 - 8 alpha t / (3 omega0) > 0. "
            f"For alpha > 0, use t < t_crit = {t_crit:.6e} s."
        )

    A_t = A0 * b ** (-0.25)

    phi = (
        3.0
        * omega0**2
        / (5.0 * alpha)
        * (1.0 - b ** (5.0 / 8.0))
        + phi0
    )

    omega_d = omega0 * b ** (-3.0 / 8.0)
    alpha_d = alpha * b ** (-11.0 / 8.0)

    return {
        "b": b,
        "A_t": A_t,
        "phi": phi,
        "omega_d": omega_d,
        "alpha_d": alpha_d,
    }


def tau_alpha_strict(delta: np.ndarray, alpha_d: np.ndarray) -> np.ndarray:
    """
    Compute tau_alpha^(0)(t) from the quadratic phase condition

        |Delta tau - 1/2 alpha tau^2| = pi/4.

    This is the same first-root construction as the user's current phase
    analysis code. The branch-switch point for Delta > 0 is later used as
    the physical maximum point of the theory envelope.
    """
    if np.any(alpha_d <= 0.0):
        raise ValueError("alpha_d must be positive everywhere.")

    # phase mismatch threshold theta = pi/4.
    theta = 0.25 * np.pi
    two_alpha_theta = 2.0 * alpha_d * theta

    tau = np.empty_like(delta, dtype=FLOAT)

    neg = delta < 0.0
    zero = delta == 0.0
    pos = delta > 0.0

    # Delta < 0:
    # |Delta tau - 1/2 alpha tau^2|
    # = |Delta| tau + 1/2 alpha tau^2 = theta.
    tau[neg] = (
        np.sqrt(delta[neg] ** 2 + two_alpha_theta[neg])
        - np.abs(delta[neg])
    ) / alpha_d[neg]

    # Delta = 0:
    # 1/2 alpha tau^2 = theta.
    tau[zero] = np.sqrt(2.0 * theta / alpha_d[zero])

    # Delta > 0:
    # If Delta^2 >= 2 alpha theta, the first root comes from
    # Delta tau - 1/2 alpha tau^2 = +theta.
    #
    # If Delta^2 < 2 alpha theta, the positive branch cannot reach +theta,
    # and the first root comes from the later negative-side crossing.
    pos_large = pos & (delta**2 >= two_alpha_theta)
    pos_small = pos & ~pos_large

    tau[pos_large] = (
        delta[pos_large]
        - np.sqrt(delta[pos_large] ** 2 - two_alpha_theta[pos_large])
    ) / alpha_d[pos_large]

    tau[pos_small] = (
        delta[pos_small]
        + np.sqrt(delta[pos_small] ** 2 + two_alpha_theta[pos_small])
    ) / alpha_d[pos_small]

    return tau


def find_phase_switch_peak(
    t: np.ndarray,
    A_t: np.ndarray,
    Delta: np.ndarray,
    alpha_d: np.ndarray,
    Omega0: float,
) -> tuple[float, float, int, bool]:
    """
    Find the branch-switch point for Delta > 0:

        Delta(t)^2 = 2 alpha(t) theta,  theta = pi/4.

    This point is treated as the maximum point. The peak amplitude is evaluated
    from the left branch, i.e. the pos_small branch just before the discontinuity.

    Returns:
        t_peak, u_peak, peak_index, found_switch
    """
    theta = 0.25 * np.pi
    g = Delta**2 - 2.0 * alpha_d * theta

    after_res = Delta > 0.0

    # Search for the first crossing g: negative -> nonnegative after resonance.
    candidate = np.where(after_res & (g >= 0.0))[0]

    if candidate.size == 0:
        # Fallback: use the maximum of the local quadratic-phase estimate.
        tau_alpha0 = tau_alpha_strict(Delta, alpha_d)
        u_abs_local = A_t * tau_alpha0 / (2.0 * Omega0)
        peak_index = int(np.argmax(u_abs_local))
        return (
            float(t[peak_index]),
            float(u_abs_local[peak_index]),
            peak_index,
            False,
        )

    i_right = int(candidate[0])

    if i_right <= 0:
        tau_alpha0 = tau_alpha_strict(Delta, alpha_d)
        u_abs_local = A_t * tau_alpha0 / (2.0 * Omega0)
        peak_index = int(np.argmax(u_abs_local))
        return (
            float(t[peak_index]),
            float(u_abs_local[peak_index]),
            peak_index,
            False,
        )

    i_left = i_right - 1

    # Linear interpolation for the switch point g(t_peak)=0.
    g_left = float(g[i_left])
    g_right = float(g[i_right])

    if g_right == g_left:
        frac = 0.0
    else:
        frac = -g_left / (g_right - g_left)

    frac = float(np.clip(frac, 0.0, 1.0))

    t_peak = float(t[i_left] + frac * (t[i_right] - t[i_left]))
    Delta_peak = float(Delta[i_left] + frac * (Delta[i_right] - Delta[i_left]))
    alpha_peak = float(alpha_d[i_left] + frac * (alpha_d[i_right] - alpha_d[i_left]))
    A_peak = float(A_t[i_left] + frac * (A_t[i_right] - A_t[i_left]))

    # Evaluate the peak from the left branch:
    # tau_left = [Delta + sqrt(Delta^2 + 2 alpha theta)] / alpha.
    two_alpha_theta_peak = 2.0 * alpha_peak * theta
    tau_peak_left = (
        Delta_peak + np.sqrt(Delta_peak**2 + two_alpha_theta_peak)
    ) / alpha_peak

    u_peak = float(A_peak * tau_peak_left / (2.0 * Omega0))

    # Use the sample immediately before the switch as the peak index for logging.
    peak_index = i_left

    return t_peak, u_peak, peak_index, True


def compute_sec23_theory(config: Sec23TheoryConfig) -> dict[str, object]:
    """
    Compute the Sec. 2.3 theory envelope.

    Active theory:
        1. Before the branch-switch point, use only the pi/4 quadratic
           phase-dephasing first-root time.
        2. The branch-switch point is treated as the maximum.
        3. After that point, the theory envelope follows exp[-gamma(t-t_peak)].

    Diagnostic quantities tau_gamma, tau_delta, and tau_gamma_delta are still
    saved under the old names but do not enter tau_acc or the pre-peak theory.
    """
    omega0, gamma, Omega0 = oscillator_parameters(config)
    t = resolve_time_axis(config)

    chirp = chirp_quantities(
        t=t,
        omega0=omega0,
        alpha=config.alpha,
        A0=config.A0,
        phi0=config.phi0,
    )

    A_t = chirp["A_t"]
    omega_d = chirp["omega_d"]
    alpha_d = chirp["alpha_d"]

    Delta = omega_d - Omega0

    # Diagnostic-only time scales, kept for saved-data compatibility.
    tau_gamma = np.full_like(t, config.c_gamma / gamma)

    tau_delta = np.full_like(t, np.inf)
    nonzero = np.abs(Delta) > 0.0
    tau_delta[nonzero] = config.c_delta * np.pi / np.abs(Delta[nonzero])

    tau_gamma_delta = 1.0 / np.sqrt(
        (gamma / config.c_gamma) ** 2
        + (Delta / (config.c_delta * np.pi)) ** 2
    )

    # Active quadratic phase-dephasing time with theta = pi/4.
    tau_alpha0 = tau_alpha_strict(Delta, alpha_d)
    tau_alpha = config.c_alpha * tau_alpha0

    # Active accumulation time before the peak.
    # No min with tau_gamma, tau_delta, or tau_gamma_delta is used.
    tau_acc = tau_alpha.copy()

    u_abs_local = A_t * tau_acc / (2.0 * Omega0)

    # Branch-switch point is the maximum point.
    t_peak_switch, u_peak_switch_raw, peak_index, found_switch = find_phase_switch_peak(
        t=t,
        A_t=A_t,
        Delta=Delta,
        alpha_d=alpha_d,
        Omega0=Omega0,
    )

    # Apply c_alpha to the analytically interpolated peak.
    u_peak_switch = config.c_alpha * u_peak_switch_raw

    u_abs_theory = u_abs_local.copy()

    t_peak = float(t_peak_switch)
    u_peak = float(u_peak_switch)

    if config.apply_fast_ringdown:
        if not found_switch:
            LOGGER.warning(
                "No Delta^2 = 2 alpha theta branch-switch point was found "
                "inside the time window. Falling back to the local maximum."
            )

        after_peak = t >= t_peak
        before_peak = ~after_peak

        u_abs_theory[before_peak] = u_abs_local[before_peak]
        u_abs_theory[after_peak] = u_peak * np.exp(
            -gamma * (t[after_peak] - t_peak)
        )

    else:
        # Compatibility mode: keep the full local first-root curve.
        peak_index = int(np.argmax(u_abs_local))
        t_peak = float(t[peak_index])
        u_peak = float(u_abs_local[peak_index])
        u_abs_theory = u_abs_local.copy()

    # Normalization consistent with the numerical code:
    # numerical x = u / (Q / Omega0^2).
    norm_scale = config.Q / Omega0**2

    x_abs_norm_local = u_abs_local / norm_scale
    x_abs_norm_theory = u_abs_theory / norm_scale

    return {
        "t": t,
        "u_abs_local": u_abs_local,
        "u_abs_theory": u_abs_theory,
        "x_abs_norm_local": x_abs_norm_local,
        "x_abs_norm_theory": x_abs_norm_theory,
        "tau_acc": tau_acc,
        "tau_gamma": tau_gamma,
        "tau_delta": tau_delta,
        "tau_gamma_delta": tau_gamma_delta,
        "tau_alpha0": tau_alpha0,
        "tau_alpha": tau_alpha,
        "Delta": Delta,
        "omega_d": omega_d,
        "alpha_d": alpha_d,
        "A_t": A_t,
        "phi": chirp["phi"],
        "b": chirp["b"],
        "omega0": omega0,
        "gamma": gamma,
        "Omega0": Omega0,
        "t_peak": t_peak,
        "u_peak": u_peak,
        "x_peak_norm": float(u_peak / norm_scale),
    }


def save_sec23_theory(result: dict[str, object], config: Sec23TheoryConfig) -> Path:
    """
    Save Sec. 2.3 theory data to a compressed NumPy archive.

    The output file name and saved key names are kept unchanged relative to
    the user's provided version.
    """
    out_dir = Path(config.out_dir)

    if not out_dir.is_absolute():
        out_dir = WORK_DIR / out_dir

    out_dir.mkdir(parents=True, exist_ok=True)

    output_path = out_dir / (
        "sec23_theory_"
        f"Q{config.Q:.1e}_"
        f"f0{config.f0:.1e}_"
        f"alpha{config.alpha:.1e}.npz"
    )

    np.savez_compressed(
        output_path,
        t=result["t"],
        u_abs_local=result["u_abs_local"],
        u_abs_theory=result["u_abs_theory"],
        x_abs_norm_local=result["x_abs_norm_local"],
        x_abs_norm_theory=result["x_abs_norm_theory"],
        tau_acc=result["tau_acc"],
        tau_gamma=result["tau_gamma"],
        tau_delta=result["tau_delta"],
        tau_gamma_delta=result["tau_gamma_delta"],
        tau_alpha0=result["tau_alpha0"],
        tau_alpha=result["tau_alpha"],
        Delta=result["Delta"],
        omega_d=result["omega_d"],
        alpha_d=result["alpha_d"],
        A_t=result["A_t"],
        phi=result["phi"],
        b=result["b"],
        f0=np.float64(config.f0),
        Q=np.float64(config.Q),
        alpha=np.float64(config.alpha),
        A0=np.float64(config.A0),
        phi0=np.float64(config.phi0),
        omega0=np.float64(result["omega0"]),
        gamma=np.float64(result["gamma"]),
        Omega0=np.float64(result["Omega0"]),
        c_gamma=np.float64(config.c_gamma),
        c_delta=np.float64(config.c_delta),
        c_alpha=np.float64(config.c_alpha),
        apply_fast_ringdown=np.bool_(config.apply_fast_ringdown),
        t_peak=np.float64(result["t_peak"]),
        u_peak=np.float64(result["u_peak"]),
        x_peak_norm=np.float64(result["x_peak_norm"]),
    )

    return output_path


def main() -> None:
    """Run the Sec. 2.3 theory-envelope calculation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    omega0 = 1.2e4
    Q = 1.0e6

    config = Sec23TheoryConfig(
        f0=omega0 / (2.0 * np.pi),
        Q=Q,
        alpha=4.0,
        A0=1.0,
        phi0=0.0,

        # Use only the time range of this numerical solution.
        reference_npz=(
            "solution_chirp_Green/"
            "green_chirp_response_Q1.0e+06_f01.9e+03_alpha4.0e+00.npz"
        ),

        # But use only this many points for the theory curve.
        n_samples=50_000,

        # Kept for saved-data compatibility.
        # They do not enter the active pre-peak theory curve.
        c_gamma=1.0,
        c_delta=1.0 / np.pi,

        # Relative size adjustment.
        c_alpha=1.0,

        # After the pi/4 branch-switch maximum, use gamma ringdown.
        apply_fast_ringdown=True,

        out_dir="solution_chirp_theory",
    )

    result = compute_sec23_theory(config)
    output_path = save_sec23_theory(result, config)

    LOGGER.info("gamma          = %.6e s^-1", result["gamma"])
    LOGGER.info("Omega0         = %.6e rad/s", result["Omega0"])
    LOGGER.info("t_min          = %.6e s", result["t"][0])
    LOGGER.info("t_max          = %.6e s", result["t"][-1])
    LOGGER.info("t_peak         = %.6e s", result["t_peak"])
    LOGGER.info("u_peak         = %.6e", result["u_peak"])
    LOGGER.info("x_peak_norm    = %.6e", result["x_peak_norm"])
    LOGGER.info("saved to       = %s", output_path.resolve())


if __name__ == "__main__":
    main()
