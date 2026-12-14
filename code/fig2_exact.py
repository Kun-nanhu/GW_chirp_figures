# Exact linear-chirp look-back integral for Fig. 3: before t* use the local chirp (A, alpha, Delta at t);
# after t* use the linear chirp anchored at t* (the stationary contribution carries A(t*) and alpha(t*)).
import sys, numpy as np
from scipy.special import wofz
from pathlib import Path
d = Path(sys.argv[1]) / "data/fig02"
f = dict(np.load(d/"fast_chirp_plot.npz"))
s = f["scaled_time"]; num = f["numerical_envelope"]
al = float(f["alpha_rad_s2"]); Q = float(f["quality_factor"]); w0 = 2*np.pi*float(f["f0_hz"])
g = w0/(2*Q); Om = np.sqrt(w0**2 - g**2); t = s/np.sqrt(al)
def I_abs(Delta, gam, a):
    s0 = (Delta - 1j*gam)/a; k = np.sqrt(-1j*a/2); z = -k*s0
    return np.abs(np.exp(-1j*a*s0**2/2)*(np.sqrt(np.pi)/(2*k))*np.exp(-z**2)*wofz(1j*z))
b = 1 - 8*al*t/(3*w0); A = b**(-0.25); om = w0*b**(-3/8); ald = al*b**(-11/8)
local = A*g*I_abs(om - Om, g, ald)
anchored = g*I_abs(al*t, g, al)
th = np.where(t <= 0, local, anchored)
r = th/num
for lo, hi in [(-650,-100),(-100,-10),(-10,-1),(-1,1),(1,10),(10,100),(100,650)]:
    k = (s > lo) & (s < hi); print(f"s in [{lo},{hi}]: exact/num {r[k].min():.4f}-{r[k].max():.4f}")
tt = np.linspace(0, 6/np.sqrt(al), 60001); ee = g*I_abs(al*tt, g, al); j = np.argmax(ee)
print(f"exact peak at t-t* = {tt[j]*np.sqrt(al):.4f}/sqrt(alpha), value {ee[j]/g*np.sqrt(al):.4f}/sqrt(alpha)")
f["theory_envelope"] = th; f["theory_peak_time_s"] = np.float64(tt[j])
np.savez(d/"fast_chirp_plot.npz", **f); print("written")
