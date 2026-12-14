# Resonant detection of high-frequency gravitational waves

Figure reproduction for *Resonant detection of high-frequency gravitational waves: response framework and sensitivity reach*. This repository includes the plotting code and input data for the seven figures in the final manuscript.

## Reproduce the figures

The reference environment uses Python 3.12.7 and TeX Live 2024. Install the pinned Python dependencies in `requirements.txt`. Figure labels use the `latex` executable on your PATH, with `amsmath`, `type1cm`, and the `cm-super` fonts (`type1ec.sty`).

Run from the repository root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1` for the first two commands.

The script recomputes the Figure 3 peak marker on a temporary copy of the input. It runs the notebook's plotting cells without Jupyter and writes seven PDFs and `reach_three_channels_ligo.csv` to `reproduced/`. Use `--output-dir PATH` to choose a different destination. To check the figure calculations on a machine without LaTeX, use `python reproduce.py --mathtext`. This uses Matplotlib for labels and may change their typography and placement.

For interactive use, install JupyterLab separately and start it from `code/`. Open `make_figures.ipynb` there. It uses the bundled peak marker and writes outputs to `code/reproduced/`.

## Figure sources

| Figure | Output | Source and inputs |
| --- | --- | --- |
| 1 | `fig1.pdf` | `code/fig01/fig1.py` renders the fast-chirp schematic. |
| 2 | `time_domain_slow_chirp.pdf` | The notebook evaluates the coherence-time estimate and reads the supplied numerical envelope in `code/data/fig02/slow_chirp_plot.npz`. |
| 3 | `time_domain_fast_chirp.pdf` | The notebook reads `code/data/fig02/fast_chirp_plot.npz` and evaluates the envelope estimate. `code/fig2_exact.py` computes the analytic peak marker. |
| 4 | `windowed_chirp_spectrum.pdf` | The notebook evaluates the finite-window Fourier spectrum. |
| 5 | `frequency_domain.pdf` | The notebook evaluates the resonant Fourier amplitude and spectral width. |
| 6 | `reach_three_channels_ligo.pdf` | `code/make_fig6_best.py` calculates the detector reach curves using the processed Livingston O4b ASD. The CSV includes distances for the plotted curves and for the reference observation-window choices. |
| 7 | `chirp_response_coherence_timescales.pdf` | The notebook calculates the coherence integrals. |

The numerical envelopes in Figures 2 and 3 are supplied plot inputs. The workflow starts from these envelopes.

## LIGO Livingston O4b noise input

`code/data/ligo/LLO_O4b_ASD.csv` contains the Livingston O4b curve from Figure 2 of the LVK [GWTC-5.0 data release](https://doi.org/10.5281/zenodo.20283666) (`f_llo_o4b` and `h_llo_o4b` in `data_behind_fig2.py`). Both ASD tables give frequency in Hz and strain amplitude spectral density in `Hz^-1/2`.

Figure 6 uses `code/data/ligo/LLO_O4b_ASD_simple.csv`, a version restricted to the calibrated band used in the manuscript, with bins identified as spectral lines replaced by estimates of the local broadband ASD. Regenerate the table from the repository root.

```sh
python code/prepare_ligo_asd.py
```

The regenerated CSV and a diagnostic plot are written to `reproduced/ligo/`.
