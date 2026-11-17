# Adapted from time_domain_solution/01_green_function_solution.ipynb.

from __future__ import annotations
import gc
import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Optional
import numpy as np
from scipy.signal import fftconvolve
FLOAT = np.float64
WORK_DIR = Path(__file__).resolve().parents[1] / "work" / "fig02"
LOGGER = logging.getLogger(__name__)

@dataclass(frozen=True)
class GreenChirpConfig:
    """
    Input parameters for the Green-function chirp-response calculation.
    All parameters are written in notation close to the analytic derivation.
    SI units are used throughout the code.
    """

    # f0: resonant/reference frequency of the mechanical mode, in Hz.
    f0: float = 1.2e4/(2*np.pi)
    # Q: mechanical quality factor.
    Q: float = 1.0e6
    # alpha: chirp rate parameter, in rad / s^2.
    alpha: float = 1.0
    # phi0: initial phase offset of the chirped drive, in rad.
    phi0: float = 0.0
    # A: overall force-amplitude normalization.
    A: float = 1.0
    # t_min, t_max: integration window, in s.
    # If both are None, the default window is [-1 / gamma, 1 / gamma].
    t_min: Optional[float] = None
    t_max: Optional[float] = None
    # n_cyc: number of sampling points per shortest drive period.
    # Used only when fs is None.
    n_cyc: float = 20.0
    # fs: sampling rate, in Hz.
    # If fs is not None, it is used directly and n_cyc is ignored.
    fs: Optional[float] = None
    # N_max: maximum allowed number of samples.
    # This prevents accidental excessive memory usage.
    N_max: int = 50_000_000
    # out_dir: output directory for the compressed NumPy solution file.
    out_dir: str = "solution_chirp_Green"


def resolve_time_window(config: GreenChirpConfig) -> tuple[float, float]:
    """Resolve and validate the integration time window."""
    if config.alpha <= 0.0:
        raise ValueError("alpha must be positive.")

    if config.f0 <= 0.0:
        raise ValueError("f0 must be positive.")

    if config.Q <= 0.0:
        raise ValueError("Q must be positive.")

    # omega0: resonant angular frequency, in rad / s.
    omega0 = 2.0 * np.pi * config.f0

    # gamma: damping rate, gamma = omega0 / (2Q), in s^{-1}.
    gamma = omega0 / (2.0 * config.Q)

    if config.t_min is None and config.t_max is None:
        # Default integration window:
        # t in [-1/gamma, 1/gamma].
        t_min = -1.0 / gamma
        t_max =  1.0 / gamma

    elif config.t_min is not None and config.t_max is not None:
        t_min = float(config.t_min)
        t_max = float(config.t_max)

    else:
        raise ValueError("t_min and t_max must either both be set or both be None.")

    if t_max <= t_min:
        raise ValueError("t_max must be larger than t_min.")

    return t_min, t_max


def chirp_base(t: np.ndarray, omega0: float, alpha: float) -> np.ndarray:
    """
    Return the dimensionless chirp-domain factor

        b(t) = 1 - 8 alpha t / (3 omega0).
    """
    return 1.0 - 8.0 * alpha * t / (3.0 * omega0)


def validate_chirp_domain(t: np.ndarray, omega0: float, alpha: float) -> np.ndarray:
    """
    Validate the chirp-domain condition b(t) > 0.

    The present analytic chirp model is defined only when

        1 - 8 alpha t / (3 omega0) > 0.
    """
    b = chirp_base(t, omega0, alpha)

    if np.any(b <= 0.0):
        t_crit = 3.0 * omega0 / (8.0 * alpha)
        raise ValueError(
            "The chirp model requires 1 - 8 alpha t / (3 omega0) > 0. "
            f"For alpha > 0, use t < {t_crit:.6e} s."
        )

    return b


def chirped_drive(
    t: np.ndarray,
    omega0: float,
    alpha: float,
    phi0: float,
) -> np.ndarray:
    """
    Evaluate the dimensionless chirped drive F(t).

    The phase model is

        phi(t) = 3 omega0^2 / (5 alpha) * [1 - b(t)^(5/8)] + phi0,

    and the drive is

        F(t) = b(t)^(-1/4) sin(phi(t)).
    """
    b = validate_chirp_domain(t, omega0, alpha)

    phi = (
        3.0
        * omega0**2
        / (5.0 * alpha)
        * (1.0 - b ** (5.0 / 8.0))
        + phi0
    )

    return (b ** (-0.25) * np.sin(phi)).astype(FLOAT, copy=False)


def max_instantaneous_frequency(t_min: float, t_max: float, omega0: float, alpha: float) -> float:
    """
    Estimate the maximum instantaneous drive frequency in the selected window.

    For the adopted chirp phase,

        omega_inst(t) = d phi / dt = omega0 b(t)^(-3/8).
    """
    t_endpoints = np.array([t_min, t_max], dtype=FLOAT)
    b = validate_chirp_domain(t_endpoints, omega0, alpha)

    omega_inst = omega0 * b ** (-3.0 / 8.0)
    f_inst = np.abs(omega_inst) / (2.0 * np.pi)

    return float(np.max(f_inst))


def select_sampling_rate(
    config: GreenChirpConfig,
    t_min: float,
    t_max: float,
    omega0: float,
) -> float:
    """
    Select the sampling rate fs.

    If fs is given explicitly, it is used directly. Otherwise, fs is determined
    from n_cyc times the maximum instantaneous frequency in the window.
    """
    if config.fs is not None:
        if config.fs <= 0.0:
            raise ValueError("fs must be positive.")
        return float(config.fs)

    if config.n_cyc <= 0.0:
        raise ValueError("n_cyc must be positive.")

    f_max = max_instantaneous_frequency(
        t_min=t_min,
        t_max=t_max,
        omega0=omega0,
        alpha=config.alpha,
    )

    return config.n_cyc * f_max


def make_time_axis(
    t_min: float,
    t_max: float,
    fs: float,
    N_max: int,
) -> tuple[np.ndarray, float]:
    """Construct the uniformly sampled time axis."""
    dt = 1.0 / fs
    N = int(np.floor((t_max - t_min) / dt)) + 1

    if N < 2:
        raise ValueError("The time window contains fewer than two samples.")

    if N > N_max:
        bytes_per_float = np.dtype(FLOAT).itemsize
        estimated_gib = N * bytes_per_float * 8 / 1024**3

        raise MemoryError(
            f"N={N} exceeds N_max={N_max}. "
            f"The calculation may require at least {estimated_gib:.2f} GiB."
        )

    t = t_min + np.arange(N, dtype=FLOAT) * dt
    return t, dt


def solve_green_response(config: GreenChirpConfig) -> dict[str, object]:
    """
    Solve the mechanical response using causal Green-function convolution.

    The response is computed as

        x(t) = A * omega_d^2 / Q * int dt' G(t - t') F(t'),

    where

        G(tau) = exp(-lambda tau) sin(omega_d tau) / omega_d,

    with tau >= 0.
    """
    if config.f0 <= 0.0:
        raise ValueError("f0 must be positive.")

    if config.Q <= 0.5:
        raise ValueError("Q must be larger than 0.5 for an underdamped oscillator.")

    t_min, t_max = resolve_time_window(config)

    # omega0: undamped angular resonance frequency.
    omega0 = 2.0 * np.pi * config.f0

    # lambda_: damping rate.
    lambda_ = omega0 / (2.0 * config.Q)

    # omega_d: damped angular resonance frequency.
    omega_d = np.sqrt(omega0**2 - lambda_**2)

    fs = select_sampling_rate(
        config=config,
        t_min=t_min,
        t_max=t_max,
        omega0=omega0,
    )

    t, dt = make_time_axis(
        t_min=t_min,
        t_max=t_max,
        fs=fs,
        N_max=config.N_max,
    )

    LOGGER.info("t_min  = %.6e s", t_min)
    LOGGER.info("t_max  = %.6e s", t_max)
    LOGGER.info("fs     = %.6e Hz", fs)
    LOGGER.info("dt     = %.6e s", dt)
    LOGGER.info("N      = %d", t.size)

    F = chirped_drive(
        t=t,
        omega0=omega0,
        alpha=config.alpha,
        phi0=config.phi0,
    )

    tau = np.arange(t.size, dtype=FLOAT) * dt

    G = (
        np.exp(-lambda_ * tau)
        * np.sin(omega_d * tau)
        / omega_d
    ).astype(FLOAT, copy=False)

    start = perf_counter()

    x = fftconvolve(F, G, mode="full")[: t.size].copy()
    x *= dt * config.A * omega_d**2 / config.Q

    elapsed = perf_counter() - start
    LOGGER.info("Green convolution time = %.6f s", elapsed)

    return {
        "t": t,
        "x": x.astype(FLOAT, copy=False),
        "F": F,
        "dt": dt,
        "fs": fs,
        "t_min": t_min,
        "t_max": t_max,
        "x_max": float(np.max(x)),
        "abs_x_max": float(np.max(np.abs(x))),
        "convolution_time": elapsed,
    }


def save_solution(result: dict[str, object], config: GreenChirpConfig) -> Path:
    """Save the response, drive, time axis, and metadata to a compressed NumPy archive."""
    out_dir = Path(config.out_dir)

    if not out_dir.is_absolute():
        out_dir = WORK_DIR / out_dir

    out_dir.mkdir(parents=True, exist_ok=True)

    output_path = out_dir / (
        "green_chirp_response_"
        f"Q{config.Q:.1e}_"
        f"f0{config.f0:.1e}_"
        f"alpha{config.alpha:.1e}.npz"
    )

    np.savez_compressed(
        output_path,
        t=result["t"],
        x=result["x"],
        F=result["F"],
        f0=np.float64(config.f0),
        Q=np.float64(config.Q),
        alpha=np.float64(config.alpha),
        phi0=np.float64(config.phi0),
        A=np.float64(config.A),
        fs=np.float64(result["fs"]),
        dt=np.float64(result["dt"]),
        t_min=np.float64(result["t_min"]),
        t_max=np.float64(result["t_max"]),
        x_max=np.float64(result["x_max"]),
        abs_x_max=np.float64(result["abs_x_max"]),
        convolution_time=np.float64(result["convolution_time"]),
    )

    return output_path


def main() -> None:
    """Run the default Green-function calculation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # omega0: resonant angular frequency, in rad / s.
    omega0 = 1.2e4
    # f0: resonant/reference frequency, in Hz.
    f0 = omega0 / (2.0 * np.pi)
    # Q: mechanical quality factor.
    Q = 1.0e6
    # gamma: damping rate, gamma = omega0 / (2Q), in s^{-1}.
    gamma = omega0 / (2.0 * Q)
    # Generate the slow and fast benchmark cases used by the final figure.
    cases = (
        dict(name="slow", alpha=9.0e-6,
             t_min=-6.0 * gamma / 9.0e-6,
             t_max= 6.0 * gamma / 9.0e-6, N_max=70_000_000),
        dict(name="fast", alpha=4.0,
             t_min=-2.0 / gamma, t_max=2.0 / gamma, N_max=20_000_000),
    )

    for case in cases:
        config = GreenChirpConfig(
            f0=f0,
            Q=Q,
            alpha=case["alpha"],
            phi0=0.0,
            A=1.0,
            t_min=case["t_min"],
            t_max=case["t_max"],
            n_cyc=4,
            fs=None,
            N_max=case["N_max"],
            out_dir="solution_chirp_Green",
        )

        LOGGER.info("running %s benchmark", case["name"])
        result = solve_green_response(config)
        output_path = save_solution(result, config)

        LOGGER.info("gamma      = %.6e s^-1", gamma)
        LOGGER.info("t_min      = %.6e s", case["t_min"])
        LOGGER.info("t_max      = %.6e s", case["t_max"])
        LOGGER.info("x_max      = %.6e", result["x_max"])
        LOGGER.info("abs_x_max  = %.6e", result["abs_x_max"])
        LOGGER.info("saved to   = %s", output_path.resolve())

        del result
        gc.collect()


if __name__ == "__main__":
    main()
