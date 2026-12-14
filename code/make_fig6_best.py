from pathlib import Path
import numpy as np
from paperstyle import PAPER_RC, FS
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext

base_dir = Path(__file__).resolve().parent
output_dir = base_dir / "reproduced"
output_dir.mkdir(exist_ok=True)

with plt.rc_context():
    # ============================================================
    # Physical constants (SI)
    # ============================================================

    G = 6.67430e-11
    c = 2.99792458e8
    mu0 = 4.0*np.pi*1e-7
    kB = 1.380649e-23
    hbar = 1.054571817e-34
    M_sun = 1.98847e30
    pc = 3.085677581491367e16
    pi = np.pi

    snr_target = 10.0
    t_int = 7200  # common integration time for all four channels [s]


    # ============================================================
    # Benchmark parameters
    # ============================================================

    # Mechanical channel (Table 3)
    mech = dict(
        omega1=2*pi*1e9,
        omegap=1.2e4,
        Q1=1e5,
        Qp=1e6,
        T=1.8,
        V=0.03,
        Mcav=10.0,
        B0=0.1,
        u_rms=0.0,
        eta_em=1.0,
        eta_g=0.35,
        beta=1e5,
    )

    # Static-field EM conversion (Table 1)
    dc = dict(
        omega_a=2*pi*1e9,
        Qa=1e4,
        T=0.01,
        V=1.0,
        B0=4.0,
        eta=0.1,
        beta=1.0,
    )

    # Heterodyne EM conversion (Table 2)
    ac = dict(
        omega_a=2*pi*1e9,
        omega_g=1.0e4,
        Qa=1e12,
        T=1.8,
        V=1.0,
        B0=0.2,
        eta=0.1,
        beta=1.0,
    )
    ac["omega_B"] = ac["omega_a"] - ac["omega_g"]


    # ============================================================
    # Compact-binary formulas
    # ============================================================

    def h_prefactor_m(Mc_solar, omega_g):
        Mc_kg = np.asarray(Mc_solar) * M_sun
        return 4.0*(G*Mc_kg)**(5.0/3.0)*(omega_g/2.0)**(2.0/3.0)/c**4

    def alpha_pbh(Mc_solar, omega_g):
        Mc_kg = np.asarray(Mc_solar) * M_sun
        return (12.0/5.0)*2.0**(1.0/3.0)*(G*Mc_kg)**(5.0/3.0)*omega_g**(11.0/3.0)/c**5

    def Mc_contact_equal_mass_solar(f_gw_hz):
        eta = 0.25
        Mtot_max = c**3/(2.0**1.5*pi*G*f_gw_hz)
        return eta**(3.0/5.0)*Mtot_max/M_sun


    # ============================================================
    # Mechanical channel
    # ============================================================

    def strain_rate_mechanical(omega_g, p):
        # One-sided inverse strain PSD per Hz, calibrated at the upper readout sideband.
        omega1, omegap = p["omega1"], p["omegap"]
        Q1, Qp, beta = p["Q1"], p["Qp"], p["beta"]
        offset = omega_g - omegap
        omega = omega1 + offset
        den_em = (offset*(2*omega1 + offset))**2 + (omega*omega1/Q1)**2
        den_mech = ((omega_g - omegap)*(omega_g + omegap))**2 + (omega_g*omegap/Qp)**2
        force_psd = 4*p["Mcav"]*omegap*kB*p["T"]/Qp
        force_psd += 4*p["Mcav"]**2*omegap**4*p["u_rms"]**2/(Qp*omega_g)
        noise_mech = (beta/(2*(1+beta))*p["eta_em"]**2*p["V"]**(1/3)
                      *p["B0"]**2/(mu0*p["Mcav"]**2)
                      *(omega1**4/den_em)*(force_psd/den_mech)*(omega1/Q1))
        noise_em = 4*kB*p["T"]*beta/(1+beta)**2*(omega*omega1/Q1)**2/den_em
        noise_amp = hbar*omega1
        force_per_strain = p["Mcav"]*p["V"]**(1/3)*omega_g**2*p["eta_g"]/2
        return (force_per_strain**2/force_psd)*noise_mech/(noise_mech + noise_em + noise_amp)

    def strain_rate_em_at_resonance(omega_g, p, sideband_power):
        # Readout noise (author's decision, 2026-12-08): white, with
        # n = T_eff/omega_a + 1 quanta per unit bandwidth at the readout
        # (thermal occupation + zero point + SQL amplifier half quantum),
        # i.e. one-sided power PSD S_n = k_B T_eff + hbar omega_a.
        # S_h^-1 = beta/(1+beta) * port signal per unit strain / S_n, which in
        # the earlier mode-referred form replaces 4 k_B T_eff / Q_a by S_n.
        # AC: the oscillating background field carries the extra factor
        # (omega_B V^{1/3}/c)^2 of the effective current (MAGO 2.0 eq. 11).
        mix = (p["omega_B"]*p["V"]**(1/3)/c)**2 if "omega_B" in p else 1.0
        noise = kB*p["T"] + hbar*p["omega_a"]
        return (p["beta"]/(1+p["beta"])*sideband_power*(p["B0"]**2/mu0)
                *p["V"]**(5/3)*p["Qa"]*omega_g**4*p["eta"]**2*mix
                /(noise*p["omega_a"]*c**2))

    def centered_chirp_window(Mc_solar, omega_x, Mc_cut, observation_time):
        # Fractional offsets (omega / omega_x) - 1, including the leading-order
        # Newtonian chirp evolution and the adopted horizon-contact termination.
        alpha = alpha_pbh(Mc_solar, omega_x)
        sweep = (4/3)*(alpha/omega_x)*observation_time
        lower = np.expm1((-3/8)*np.log1p(sweep))
        upper = np.full_like(sweep, np.inf)
        regular = sweep < 1
        upper[regular] = np.expm1((-3/8)*np.log1p(-sweep[regular]))
        return lower, np.minimum(upper, Mc_cut/Mc_solar - 1), alpha

    def mechanical_band_integral(lower, upper, p, points=120_001):
        # Integrate [h0(f)/h0(f_X)]^2 [f_dot(f_X)/f_dot(f)] / S_h(f).
        # In fractional frequency x=omega/omega_p, the waveform weight is x^(-7/3).
        x = np.geomspace(1e-4, 1e5, points)
        left, right = 1+lower, 1+upper
        if np.min(left) < x[0] or np.max(right) > x[-1]:
            raise ValueError("Chirp window lies outside the mechanical integration grid.")
        omega_x = p["omegap"]
        rate = strain_rate_mechanical(x*omega_x, p) * x**(-7/3)
        cumulative = np.concatenate(([0.0], np.cumsum((rate[:-1]+rate[1:])*np.diff(x)/2)))
        # A midpoint approximation avoids subtracting nearly equal cumulative integrals.
        narrow = upper - lower < 1e-4
        result = np.interp(right, x, cumulative) - np.interp(left, x, cumulative)
        middle = 1+(lower[narrow]+upper[narrow])/2
        result[narrow] = (upper[narrow]-lower[narrow])*strain_rate_mechanical(middle*omega_x, p)*middle**(-7/3)
        return omega_x*result

    def lorentzian_band_integral(lower, upper, omega_x, p, sideband_power):
        # Treat h0^2 / f_dot and the overlap as constant across the narrow EM line.
        gamma = p["omega_a"]/(2*p["Qa"])
        rate = strain_rate_em_at_resonance(omega_x, p, sideband_power)
        return rate*gamma*(np.arctan(upper*omega_x/gamma) - np.arctan(lower*omega_x/gamma))

    channels = {
        "mech": {"omega_g": mech["omegap"], "color": "#0b8c8f"},
        "dc": {"omega_g": dc["omega_a"], "color": "#f77f00"},
        "ac": {"omega_g": ac["omega_g"], "color": "#6a3d9a"},
    }

    # ============================================================
    # Mass range
    # ============================================================

    Mc_min, Mc_max = 1e-14, 1e1
    base_masses = np.logspace(np.log10(Mc_min), np.log10(Mc_max), 2200)
    cutoff_masses = [Mc_contact_equal_mass_solar(ch["omega_g"]/(2*pi))
                     for ch in channels.values()]
    Mc_vals = np.sort(np.r_[base_masses, cutoff_masses])

    for key, ch in channels.items():
        omega_x = ch["omega_g"]
        ch["Mc_cut"] = Mc_contact_equal_mass_solar(omega_x/(2*pi))
        mask = Mc_vals <= ch["Mc_cut"]
        masses = Mc_vals[mask]
        lower, upper, alpha = centered_chirp_window(masses, omega_x, ch["Mc_cut"], t_int)
        if key == "mech":
            integral = mechanical_band_integral(lower, upper, mech)
        else:
            parameters = dc if key == "dc" else ac
            sideband_power = 1.0 if key == "dc" else 0.5
            integral = lorentzian_band_integral(lower, upper, omega_x, parameters, sideband_power)
        ch["r"] = np.full_like(Mc_vals, np.nan)
        ch["r"][mask] = h_prefactor_m(masses, omega_x)*np.sqrt(integral/alpha)/(snr_target*pc)

    # ============================================================
    # LIGO O4b ASD
    #
    # White-paper-inspired broadband matched-filter calculation:
    # SNR = 10, equal masses, Newtonian inspiral, ISCO cutoff.
    #
    # Use the same finite observation time, t_int = 7200 s,
    # as for the three resonant-detector channels.
    # ============================================================

    ligo_csv = base_dir.parent / "data" / "ligo" / "LLO_O4b_ASD_simple.csv"

    if not ligo_csv.is_file():
        raise FileNotFoundError(f"Could not locate LIGO ASD file:\n{ligo_csv}")

    ligo_tab = np.genfromtxt(ligo_csv, delimiter=",", names=True, dtype=float, encoding="utf-8")
    expected_columns = ("frequency_hz", "asd_1_per_sqrt_hz")
    if ligo_tab.dtype.names != expected_columns:
        raise ValueError(f"Unexpected LIGO CSV columns: {ligo_tab.dtype.names}; expected {expected_columns}")

    ligo_f_csv = np.asarray(ligo_tab["frequency_hz"], float)
    ligo_asd_csv = np.asarray(ligo_tab["asd_1_per_sqrt_hz"], float)

    valid_data = (np.isfinite(ligo_f_csv) & np.isfinite(ligo_asd_csv)
                  & (ligo_f_csv > 0) & (ligo_asd_csv > 0))
    ligo_f_csv, ligo_asd_csv = ligo_f_csv[valid_data], ligo_asd_csv[valid_data]

    if not np.all(np.diff(ligo_f_csv) > 0):
        raise ValueError("LIGO O4b frequency grid must be strictly increasing.")

    # Use calibrated O4b band only
    band = (ligo_f_csv >= 10.0) & (ligo_f_csv <= 5000.0)
    ligo_f, ligo_asd = ligo_f_csv[band], ligo_asd_csv[band]
    ligo_f_low, ligo_f_max = ligo_f[0], ligo_f[-1]
    ligo_psd = ligo_asd**2

    log_ligo_f, log_ligo_psd = np.log(ligo_f), np.log(ligo_psd)

    def ligo_Sn(f_hz):
        f_hz = np.asarray(f_hz, float)
        if np.any((f_hz < ligo_f_low) | (f_hz > ligo_f_max)):
            raise ValueError("LIGO PSD interpolation requested outside the O4b band.")
        return np.exp(np.interp(np.log(f_hz), log_ligo_f, log_ligo_psd))

    def ligo_f_isco(Mc_solar):
        Mtot = 2.0**(6.0/5.0)*np.asarray(Mc_solar, float)*M_sun
        return c**3/(6.0**1.5*pi*G*Mtot)

    def ligo_swept_width(Mc_solar, f_end_hz, T=t_int):
        mt = G*np.asarray(Mc_solar, float)*M_sun/c**3
        sweep = (256.0/5.0)*pi**(8.0/3.0)*mt**(5.0/3.0)*T*f_end_hz**(8.0/3.0)
        # The width may be smaller than the spacing of floats near f_end_hz.
        return -f_end_hz*np.expm1((-3.0/8.0)*np.log1p(sweep))

    # Dense cumulative integral J(f) = ∫ f^(-7/3)/Sn(f) df
    def build_ligo_cumulative_integral(subdivisions=32):
        pieces = [np.geomspace(ligo_f[i], ligo_f[i+1], subdivisions+1)[:-1]
                  for i in range(len(ligo_f)-1)]
        fq = np.concatenate((*pieces, ligo_f[-1:]))
        integrand = fq**(-7.0/3.0)/ligo_Sn(fq)
        dJ = 0.5*(integrand[1:]+integrand[:-1])*np.diff(fq)
        return fq, np.concatenate(([0.0], np.cumsum(dJ)))

    ligo_fq, ligo_J = build_ligo_cumulative_integral(32)

    def ligo_cumI(f_hz):
        return np.interp(f_hz, ligo_fq, ligo_J)

    def ligo_window_integral(f1, f2, width):
        """Stable integral over [f1,f2], including extremely narrow low-mass windows."""
        mid = 0.5*(f1 + f2)

        # For an extremely narrow chirp interval, cumulative subtraction can lose precision.
        if width/mid < 1e-5:
            return mid**(-7.0/3.0)/float(ligo_Sn(mid))*width

        return ligo_cumI(f2) - ligo_cumI(f1)

    def ligo_reach_pc(Mc_solar, T=t_int):
        Mc = np.asarray(Mc_solar, float)
        fend = np.minimum(ligo_f_isco(Mc), ligo_f_max)
        valid = fend > ligo_f_low

        fend_safe = np.where(valid, fend, ligo_f_low)
        width = np.minimum(ligo_swept_width(Mc, fend_safe, T), fend_safe - ligo_f_low)
        fstart = np.maximum(ligo_f_low, fend_safe - width)

        I = np.full_like(Mc, np.nan, dtype=float)
        for i in np.where(valid & (width > 0))[0]:
            I[i] = ligo_window_integral(float(fstart[i]), float(fend[i]), float(width[i]))

        mt = G*Mc*M_sun/c**3

        # White-paper Eq. (56), k=1
        d_time = (np.sqrt(5.0/24.0)/pi**(2.0/3.0)
                  * mt**(5.0/6.0)
                  * (2.0/snr_target)*np.sqrt(I))

        return c*d_time/pc, fstart, fend

    ligo_r, ligo_fstart, ligo_fend = ligo_reach_pc(Mc_vals)
    ligo_valid = np.isfinite(ligo_r) & (ligo_r > 0)

    # ============================================================
    # Best two-hour window for every detector (Claude, 2026-12-08)
    # The window of duration t_int is placed on the part of each
    # inspiral track that maximizes the SNR.  Mechanical and LIGO
    # searches follow Codex's compare_windows.py; the narrow EM lines
    # use the exact optimum of the Lorentzian band integral.
    # ============================================================
    from scipy.optimize import minimize_scalar

    centered_r = {k: ch["r"].copy() for k, ch in channels.items()}
    ligo_r_final = ligo_r.copy()

    def _cumulative(x, integrand):
        return np.r_[0.0, np.cumsum(np.diff(x)*(integrand[:-1] + integrand[1:])/2)]

    def _largest_integral(sample_ends, objective):
        values = objective(sample_ends)
        peak = int(np.argmax(values))
        best = values[peak]
        if 0 < peak < len(sample_ends)-1:
            lo, hi = sample_ends[[peak-1, peak+1]]
            fit = minimize_scalar(lambda le: -objective(np.array([np.exp(le)]))[0],
                                  bounds=(np.log(lo), np.log(hi)), method="bounded",
                                  options={"xatol": 1e-12})
            best = max(best, -fit.fun)
        return best

    def best_mechanical_reach(masses_eval, subdivisions):
        omega_p = mech["omegap"]
        x = np.geomspace(1e-4, 1e5, 120_001)
        integrated = _cumulative(x, strain_rate_mechanical(omega_p*x, mech)*x**(-7/3))
        candidate_ends = np.geomspace(.01, 100, subdivisions)
        cut = channels["mech"]["Mc_cut"]
        out = np.full_like(masses_eval, np.nan)
        for i in np.flatnonzero(masses_eval <= cut):
            mass = masses_eval[i]
            alpha = alpha_pbh(mass, omega_p)
            rel = (8/3)*(alpha*t_int/omega_p)
            upper_x = cut/mass
            def objective(end):
                sweep = rel*end**(8/3)
                width = -end*np.expm1((-3/8)*np.log1p(sweep))
                start = end - width
                area = np.interp(end, x, integrated) - np.interp(start, x, integrated)
                narrow = width/end < 1e-5
                mid = (start[narrow] + end[narrow])/2
                area[narrow] = width[narrow]*strain_rate_mechanical(omega_p*mid, mech)*mid**(-7/3)
                return omega_p*area
            sampled = np.r_[candidate_ends[candidate_ends < upper_x], min(upper_x, x[-1])]
            out[i] = h_prefactor_m(mass, omega_p)*np.sqrt(_largest_integral(sampled, objective)/alpha)/(snr_target*pc)
        return out

    def best_ligo_reach(masses_eval, subdivisions):
        candidate_ends = np.unique(np.r_[ligo_f, np.geomspace(ligo_f_low, ligo_f_max, subdivisions)])
        out = np.full_like(masses_eval, np.nan)
        for i, (mass, upper) in enumerate(zip(masses_eval, ligo_f_isco(masses_eval))):
            upper = min(upper, ligo_f_max)
            if upper <= ligo_f_low:
                continue
            def objective(end):
                width = np.minimum(ligo_swept_width(mass, end), end - ligo_f_low)
                start = np.maximum(ligo_f_low, end - width)
                area = ligo_cumI(end) - ligo_cumI(start)
                narrow = width/end < 1e-5
                mid = (start[narrow] + end[narrow])/2
                area[narrow] = width[narrow]*mid**(-7/3)/ligo_Sn(mid)
                return area
            sampled = np.r_[candidate_ends[candidate_ends < upper], upper]
            area = _largest_integral(sampled, objective)
            mt = G*mass*M_sun/c**3
            out[i] = c/(pc*snr_target)*(5/6)**.5/np.pi**(2/3)*mt**(5/6)*np.sqrt(area)
        return out

    def best_lorentzian_reach(key, p, sideband_power):
        # Narrow line: h0^2/alpha and the overlap are constant across it, as in
        # lorentzian_band_integral.  A window ending at fractional offset e
        # covers [e - w, e]; the band integral is maximal for e = w/2 unless the
        # horizon-contact end e_max lies below w/2, in which case e = e_max.
        omega_x = channels[key]["omega_g"]
        gamma = p["omega_a"]/(2*p["Qa"])
        k = omega_x/gamma
        rate = strain_rate_em_at_resonance(omega_x, p, sideband_power)
        cut = channels[key]["Mc_cut"]
        out = np.full_like(Mc_vals, np.nan)
        mask = Mc_vals <= cut
        mass = Mc_vals[mask]
        alpha = alpha_pbh(mass, omega_x)
        rel = (8/3)*(alpha*t_int/omega_x)
        e_max = cut/mass - 1
        w = -np.expm1((-3/8)*np.log1p(rel))            # width for a window ending at x = 1
        e = np.minimum(w/2, e_max)
        w = -(1 + e)*np.expm1((-3/8)*np.log1p(rel*(1 + e)**(8/3)))
        integral = rate*gamma*(np.arctan(e*k) - np.arctan((e - w)*k))
        out[mask] = h_prefactor_m(mass, omega_x)*np.sqrt(integral/alpha)/(snr_target*pc)
        return out

    channels["mech"]["r"] = best_mechanical_reach(Mc_vals, 3_000)
    # The centered window is one of the candidate windows, so keep the larger value.
    channels["dc"]["r"] = np.fmax(best_lorentzian_reach("dc", dc, 1.0), centered_r["dc"])
    channels["ac"]["r"] = np.fmax(best_lorentzian_reach("ac", ac, 0.5), centered_r["ac"])
    ligo_r = best_ligo_reach(Mc_vals, 4_000)
    ligo_valid = np.isfinite(ligo_r) & (ligo_r > 0)

    # Checks: the best window is never worse than the earlier windows, and the
    # mechanical and LIGO searches converge on a mass subsample.
    for key in channels:
        ok = np.isfinite(channels[key]["r"]) & np.isfinite(centered_r[key])
        assert np.all(channels[key]["r"][ok] >= 0.9999*centered_r[key][ok]), key
    ok = np.isfinite(ligo_r) & np.isfinite(ligo_r_final)
    assert np.all(ligo_r[ok] >= 0.9999*ligo_r_final[ok])
    sub = np.flatnonzero(np.isfinite(channels["mech"]["r"]))[::17]
    assert np.allclose(channels["mech"]["r"][sub], best_mechanical_reach(Mc_vals[sub], 8_000), rtol=3e-4)
    sub = np.flatnonzero(ligo_valid)[::17]
    assert np.allclose(ligo_r[sub], best_ligo_reach(Mc_vals[sub], 8_000), rtol=3e-4)

    # Diagnostic low-mass slope
    ligo_slope_mask = ligo_valid & (Mc_vals >= 1e-10) & (Mc_vals <= 1e-7)
    if np.count_nonzero(ligo_slope_mask) > 2:
        ligo_low_mass_slope = np.polyfit(
            np.log10(Mc_vals[ligo_slope_mask]),
            np.log10(ligo_r[ligo_slope_mask]), 1
        )[0]
        print("\n=== LIGO O4b ===")
        print(f"Frequency band: {ligo_f_low:.6g} -- {ligo_f_max:.6g} Hz")
        print(f"ASD points: {len(ligo_f)}")
        print(f"Low-mass slope: {ligo_low_mass_slope:.6f}  (5/3 = {5/3:.6f})")


    # ============================================================
    # Plot helpers
    # ============================================================

    def interp_logy(x0, x, y):
        mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        lx, ly = np.log10(x[mask]), np.log10(y[mask])
        return 10**np.interp(np.log10(x0), lx, ly)

    def line_angle_at_x(ax, x0, x, y, frac=0.06):
        mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        xx, yy = x[mask], y[mask]
        l0 = np.log10(x0)
        x1, x2 = 10**(l0-frac), 10**(l0+frac)
        x1, x2 = max(x1, xx.min()), min(x2, xx.max())
        y1, y2 = interp_logy(x1, xx, yy), interp_logy(x2, xx, yy)
        p1, p2 = ax.transData.transform((x1, y1)), ax.transData.transform((x2, y2))
        return np.degrees(np.arctan2(p2[1]-p1[1], p2[0]-p1[0]))

    def put_curve_label(ax, x0, x, y, text, color, dx_pts=0, dy_pts=0, fs=FS):
        y0 = interp_logy(x0, x, y)
        ang = line_angle_at_x(ax, x0, x, y)
        ax.annotate(text, xy=(x0, y0), xytext=(dx_pts, dy_pts), textcoords="offset points",
                    color=color, fontsize=fs, ha="left", va="center",
                    rotation=ang, rotation_mode="anchor")


    # ============================================================
    # Plot style
    # ============================================================

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 11,
        "axes.labelsize": 16,
        "axes.linewidth": 1.1,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })
    plt.rcParams.update(PAPER_RC)

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_axisbelow(True)


    # ============================================================
    # Resonant curves + horizon-contact cutoffs
    # ============================================================

    plot_order = ["dc", "mech", "ac"]

    for key in plot_order:
        ch = channels[key]
        mask = Mc_vals <= ch["Mc_cut"]

        ax.plot(Mc_vals[mask], ch["r"][mask], color=ch["color"], lw=2.2, zorder=3)

        if Mc_min < ch["Mc_cut"] < Mc_max:
            y_cut = interp_logy(ch["Mc_cut"], Mc_vals, ch["r"])
            ax.vlines(ch["Mc_cut"], ymin=1e-12, ymax=y_cut,
                      color=ch["color"], lw=2.2, ls=":", alpha=0.95, zorder=2)


    # ============================================================
    # LIGO O4b curve
    # ============================================================

    ligo_color = "#3b6fb6"

    ax.plot(
        Mc_vals[ligo_valid],
        ligo_r[ligo_valid],
        color=ligo_color,
        lw=2.2,
        zorder=3
    )


    # ============================================================
    # Axes limits
    # ============================================================

    ax.set_xlim(Mc_min, Mc_max)
    ax.set_ylim(1e-12, 1e9)

    ax.set_xlabel(r"Chirp mass $\mathcal{M}_c\,[M_\odot]$")
    ax.set_ylabel(r"Luminosity distance $r\,[\mathrm{pc}]$")


    # ============================================================
    # Major ticks only
    # ============================================================

    x_major = 10.0**np.arange(-12, 2, 3)
    y_major = 10.0**np.arange(-12, 10, 3)

    ax.set_xticks(x_major)
    ax.set_yticks(y_major)

    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_major_formatter(LogFormatterMathtext())

    ax.set_xticks(10.0**np.arange(-14, 2), minor=True)
    ax.set_yticks(10.0**np.arange(-12, 10), minor=True)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.tick_params(which="major", direction="out", top=True, right=True,
                   length=6.5, width=1.0)


    # ============================================================
    # Major grid only
    # ============================================================

    ax.grid(True, which="major", ls="-", lw=0.9, alpha=0.35, color="0.80")

    # Finalize the axes geometry before computing display-space label angles.
    fig.tight_layout()

    # Common matched-filter assumptions for all four channels.
    ax.text(
        0.025, 0.96,
        r"$\mathrm{SNR}=10$" + "\n" + r"$\tau_{\mathrm{int}}=7200\,\mathrm{s}$",
        transform=ax.transAxes,
        ha="left", va="top", fontsize=FS,
    )


    # ============================================================
    # Inline labels
    # ============================================================

    label_specs = {
        "dc":   dict(text="DC",             x=5e-10, dx_pts=0, dy_pts=10),
        "mech": dict(text="Mechanical",  x=3e-4,  dx_pts=2, dy_pts=9),
        "ac":   dict(text="AC",             x=7e-3,  dx_pts=2, dy_pts=10),
    }

    for key in plot_order:
        ch = channels[key]
        spec = label_specs[key]
        mask = Mc_vals <= ch["Mc_cut"]
        put_curve_label(ax, spec["x"], Mc_vals[mask], ch["r"][mask],
                        spec["text"], ch["color"],
                        dx_pts=spec["dx_pts"], dy_pts=spec["dy_pts"], fs=FS)

    # LIGO label: adjust x/dy here if it overlaps another curve
    put_curve_label(
        ax,
        1e-5,
        Mc_vals[ligo_valid],
        ligo_r[ligo_valid],
        "LIGO",
        ligo_color,
        dx_pts=2,
        dy_pts=13,
        fs=FS
    )


    # ============================================================
    # Save
    # ============================================================

    # Keep the printed axes at their manuscript dimensions (PDF points).
    # This avoids sub-point changes when tight_layout measures TeX text.
    width, height = 356.0422589761 / 72, 210.1992595784 / 72
    fig.set_size_inches(width + 1, height + 1)
    ax.set_position([0.5 / (width + 1), 0.5 / (height + 1),
                     width / (width + 1), height / (height + 1)])
    fig.savefig(output_dir / "fig06-detection-reach.pdf",
                bbox_inches="tight", pad_inches=0.02,
                metadata={"CreationDate": None, "ModDate": None})
    np.savetxt(output_dir / "reach_three_channels_ligo.csv",
               np.column_stack((Mc_vals, channels["mech"]["r"], channels["dc"]["r"],
                                channels["ac"]["r"], ligo_r,
                                centered_r["mech"], centered_r["dc"], centered_r["ac"], ligo_r_final)),
               delimiter=",", header="chirp_mass_msun,mechanical_pc,dc_pc,ac_pc,ligo_pc,"
               "mechanical_centered_pc,dc_centered_pc,ac_centered_pc,ligo_final_two_hours_pc", comments="")
    plt.close(fig)
