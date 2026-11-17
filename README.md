# Resonant Detection of High-Frequency Gravitational Waves

This package contains the six figures for version4 of *Resonant Detection of High-Frequency Gravitational Waves: Response Framework and Sensitivity Reach*.

## Run the notebook

From this folder, install the dependencies and start JupyterLab.

~~~text
python -m pip install -r requirements.txt
python -m jupyterlab
~~~

Open [make_figures.ipynb](make_figures.ipynb). Each figure has its own code cell. Fig. 1 displays the schematic. Figs. 2–6 calculate or load the necessary data and save new PDFs under `reproduced/`. The PDFs under `figures/` are the exact files used in version4. The reference rendering was verified with Python 3.8.19, NumPy 1.24.3, SciPy 1.9.1, and Matplotlib 3.7.3.

| Figure | Manuscript PDF | Inputs |
| --- | --- | --- |
| 1 · Chirp and resonant cavity | [PDF](figures/gw_chirp_cavity_schematic.pdf) | [Editable AI and SVG](assets/fig01), plus a preview rendered from the manuscript PDF |
| 2 · Time-domain chirp limits | [PDF](figures/time_domain_chirp_limits.pdf) | [Numerical and analytic envelope data](data/fig02) |
| 3 · Windowed chirp spectrum | [PDF](figures/windowed_chirp_spectrum.pdf) | Finite-window Fourier spectrum evaluated in the cell |
| 4 · Resonant Fourier component and spectral width | [PDF](figures/frequency_domain.pdf) | Finite-window Fourier component and FWHM calculated in the cell |
| 5 · Sensitivity reach | [PDF](figures/binary_summary_four_channels.pdf) | [LIGO Livingston O4b ASD](data/fig05) and three cavity-channel models calculated in the cell |
| 6 · Coherence-time matching | [PDF](figures/chirp_response_coherence_timescales.pdf) | Damping-, detuning-, and chirp-dominated trajectories calculated in the cell |

## Figure 1 source

Use the [editable schematic](assets/fig01) to revise the composition. Run `python scripts/generate_fig01_chirp_waveform.py` and `python scripts/generate_fig01_readout_svg.py` to regenerate the component waveforms in `work/fig01/`.

## Figure 2 data and calculation

The two `.npz` files in [data/fig02](data/fig02) contain the exact samples fed to the Fig. 2 plotting code. Both use the manuscript benchmarks with $\omega_0 = 1.2 \times 10^4\ \mathrm{rad\,s^{-1}}$ and $Q = 10^6$.

| Key | Meaning |
| --- | --- |
| `detuning_over_gamma` | Slow-chirp plotting coordinate $\alpha(t-t_*)/\gamma$ |
| `scaled_time` | Fast-chirp plotting coordinate $\sqrt{\alpha}(t-t_*)$, shared by panels (b) and (c) |
| `numerical_envelope` | Dimensionless numerical response envelope at the plotted samples |
| `theory_envelope` | Dimensionless analytic envelope interpolated onto the same samples |
| `f0_hz`, `quality_factor`, `alpha_rad_s2` | Benchmark resonance frequency, quality factor, and chirp rate |
| `resonance_time_s`, `theory_peak_time_s` | Resonance-crossing time and, for the fast case, the theoretical peak time in seconds |

The plotting data are ready to use. To regenerate them from the physical model, run these commands in order.

~~~text
python scripts/compute_fig02_green.py
python scripts/compute_fig02_fast_theory.py
python scripts/compute_fig02_slow_theory.py
python scripts/prepare_fig02_data.py
~~~

The Green-function script computes both numerical responses. The theory scripts produce the corresponding analytic curves. The final script applies the same overlapping Hilbert transform, sampling, and interpolation used to make the manuscript figure. It writes new plotting data to `work/fig02/plot_data/`. The raw numerical responses are generated locally under `work/fig02/solution_chirp_Green/`. The slow benchmark uses about 61 million time samples, so raw regeneration requires several gigabytes of available memory and more than 1 GB of local disk space.

When the numerical and theory archives already exist, pass their directories to `prepare_fig02_data.py` with `--green-dir` and `--theory-dir`. To use regenerated curves in the notebook, pass `--output-dir data/fig02` explicitly to replace the two input archives.

## Figure 5 data

`LLO_O4b_ASD.csv` is the unfiltered ASD table used in this analysis. `LLO_O4b_ASD_simple.csv` is the cleaned table read by the notebook. Its columns are frequency in Hz and strain amplitude spectral density in $1/\sqrt{\mathrm{Hz}}$. Run `python scripts/prepare_fig05_o4b_asd.py` to regenerate the cleaned table and diagnostic plot in `work/fig05/`.

The comparison uses LIGO Livingston O4b data cited in the manuscript. The LIGO Scientific, Virgo, and KAGRA Collaborations provide the public release through the Gravitational Wave Open Science Center. [GWOSC O4b data release](https://gwosc.org/O4/O4b/) · [Data DOI](https://doi.org/10.7935/8emv-ag54)
