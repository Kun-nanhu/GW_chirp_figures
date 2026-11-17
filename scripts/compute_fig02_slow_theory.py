# Adapted from time_domain_solution/03_slow_limit_theory.ipynb.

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
class SlowTheoryConfig:
    # f0: resonant/reference frequency, in Hz.
    f0: float = 1.2e4/(2*np.pi)
    # Q: mechanical quality factor.
    Q: float = 1.0e6
    # alpha: chirp-rate parameter at resonance, in rad / s^2.
    alpha: float = 1e-6
    # A0: source-amplitude normalization.
    A0: float = 1.0
    # phi0: phase offset, in rad.
    # The slow-limit envelope does not depend on phi0, but it is saved for reference.
    phi0: float = 0.0
    # t_min, t_max: calculation window, in s.
    # If both are None, use [-window_gamma / gamma, window_gamma / gamma].
    t_min: Optional[float] = None
    t_max: Optional[float] = None
    # window_detuning: default half-width in units of gamma / alpha.
    # For example, window_detuning=5 gives
    # t in [-5 gamma / alpha, 5 gamma / alpha].
    window_detuning: float = 5.0
    # n_samples: number of samples used for the theory curve.
    n_samples: int = 200_000
    # reference_npz: optional numerical-solution file.
    # If provided, only its time range is used; the point number is still n_samples.
    reference_npz: Optional[str] = None
    # Matching coefficients for Eq. (2.32).
    c_gamma: float = 1.0
    c_delta: float = 1.0 / np.pi
    # Output directory.
    out_dir: str = "solution_chirp_theory_slow"


def get_array(data: np.lib.npyio.NpzFile, candidate_keys: list[str]) -> np.ndarray:
    """Read an array from an npz file using possible key names."""
    for key in candidate_keys:
        if key in data.files:
            return data[key]

    raise KeyError(
        f"None of the requested keys {candidate_keys} were found. "
        f"Available keys are: {data.files}"
    )


def oscillator_parameters(config: SlowTheoryConfig) -> tuple[float, float, float]:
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


def resolve_time_axis(config: SlowTheoryConfig) -> np.ndarray:
    """
    Construct the time axis.

    If reference_npz is provided, this function uses only the reference time range
    [t_ref[0], t_ref[-1]], but still generates config.n_samples points.

    If no reference file and no explicit t_min/t_max are given, the default
    slow-limit window is

        t in [-window_detuning * gamma / alpha,
               window_detuning * gamma / alpha].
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
        if config.alpha <= 0.0:
            raise ValueError("alpha must be positive.")

        if config.window_detuning <= 0.0:
            raise ValueError("window_detuning must be positive.")

        # Natural slow-limit window:
        # |Delta| ~ gamma and Delta ~= alpha t imply |t| ~ gamma / alpha.
        t_scale = gamma / config.alpha

        t_min = -config.window_detuning * t_scale
        t_max =  config.window_detuning * t_scale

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
    Return A(t), phi(t), omega_d(t), and dot{omega}_d(t).

    This uses the same chirp model as the numerical Green-function code.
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


def compute_slow_theory(config: SlowTheoryConfig) -> dict[str, object]:
    """
    Compute the ultra-slow adiabatic envelope.

    The output u_abs_slow corresponds to Eq. (2.32):

        |u_us(t)| = A(t)/(2 Omega0)
            * [ (gamma / c_gamma)^2 + (Delta / (c_delta pi))^2 ]^(-1/2).

    With c_gamma = 1 and c_delta = 1/pi, this becomes

        |u_us(t)| = A(t)/(2 Omega0 sqrt(gamma^2 + Delta^2)).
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

    # Detuning with respect to the damped resonance frequency.
    Delta = omega_d - Omega0

    denom = np.sqrt(
        (gamma / config.c_gamma) ** 2
        + (Delta / (config.c_delta * np.pi)) ** 2
    )

    u_abs_slow = A_t / (2.0 * Omega0) / denom

    # The numerical Green-function code saved the normalized quantity
    # x = u / (Q / Omega0^2). Use the same normalization for comparison.
    norm_scale = config.Q / Omega0**2
    x_abs_norm_slow = u_abs_slow / norm_scale

    # A useful diagnostic for checking whether slow limit is valid.
    slow_parameter = alpha_d / (gamma**2 + Delta**2)

    return {
        "t": t,
        "u_abs_slow": u_abs_slow,
        "x_abs_norm_slow": x_abs_norm_slow,
        "Delta": Delta,
        "omega_d": omega_d,
        "alpha_d": alpha_d,
        "slow_parameter": slow_parameter,
        "A_t": A_t,
        "phi": chirp["phi"],
        "b": chirp["b"],
        "omega0": omega0,
        "gamma": gamma,
        "Omega0": Omega0,
        "u_peak": float(np.max(u_abs_slow)),
        "x_peak_norm": float(np.max(x_abs_norm_slow)),
        "t_peak": float(t[int(np.argmax(u_abs_slow))]),
    }


def save_slow_theory(result: dict[str, object], config: SlowTheoryConfig) -> Path:
    """Save the slow-limit theory data to a compressed NumPy archive."""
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
        u_abs_slow=result["u_abs_slow"],
        x_abs_norm_slow=result["x_abs_norm_slow"],
        Delta=result["Delta"],
        omega_d=result["omega_d"],
        alpha_d=result["alpha_d"],
        slow_parameter=result["slow_parameter"],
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
        t_peak=np.float64(result["t_peak"]),
        u_peak=np.float64(result["u_peak"]),
        x_peak_norm=np.float64(result["x_peak_norm"]),
    )

    return output_path


def main() -> None:
    """Run the ultra-slow theory-envelope calculation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    omega0 = 1.2e4
    Q = 1.0e6
    gamma = omega0 / (2.0 * Q)

    config = SlowTheoryConfig(
        # f0: resonant/reference frequency, in Hz.
        f0=omega0 / (2.0 * np.pi),
        # Q: mechanical quality factor.
        Q=Q,
        # alpha: chirp rate, rad / s^2.
        # For this example, slow limit requires alpha << gamma^2.
        alpha=9.0e-6,
        # A0: source-amplitude normalization.
        A0=1.0,
        # phi0: phase offset, in rad.
        phi0=0.0,
        # Use an explicit window, or leave both None and use window_gamma.
        t_min=None,
        t_max=None,
        window_detuning=5,
        # Theory curve sampling.
        n_samples=200_000,
        # Optional: use only the time range of a numerical solution.
        # reference_npz="solution_chirp_Green/green_chirp_response_Q1.0e+06_f01.9e+03_alpha1.0e-06.npz",
        reference_npz=None,
        # Matching choice that reproduces the standard monochromatic response.
        c_gamma=1.0,
        c_delta=1.0 / np.pi,
        out_dir="solution_chirp_theory",
    )

    result = compute_slow_theory(config)
    output_path = save_slow_theory(result, config)

    LOGGER.info("gamma             = %.6e s^-1", result["gamma"])
    LOGGER.info("gamma^2           = %.6e s^-2", result["gamma"] ** 2)
    LOGGER.info("alpha             = %.6e rad/s^2", config.alpha)
    LOGGER.info("alpha/gamma^2     = %.6e", config.alpha / result["gamma"] ** 2)
    LOGGER.info("t_min             = %.6e s", result["t"][0])
    LOGGER.info("t_max             = %.6e s", result["t"][-1])
    LOGGER.info("t_peak            = %.6e s", result["t_peak"])
    LOGGER.info("u_peak            = %.6e", result["u_peak"])
    LOGGER.info("x_peak_norm       = %.6e", result["x_peak_norm"])
    LOGGER.info("saved to          = %s", output_path.resolve())


if __name__ == "__main__":
    main()
