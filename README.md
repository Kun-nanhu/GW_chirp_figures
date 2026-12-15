# Resonant detection of high-frequency gravitational waves

Figures and reproduction code for *Resonant detection of high-frequency gravitational waves: response framework and sensitivity reach*.

[Paper figures](#paper-figures) · [Reproduce the figures](#reproduce-the-figures) · [Input data](data/)

![Overview of Figures 1–7, from the fast-chirp schematic to the reach curves and coherence-time calculations](figures/overview.png)

## Paper figures

The [`figures/`](figures/) directory contains the seven vector PDFs used in the manuscript. The overview above was rendered from those PDFs. Plotting scripts are in [`code/`](code/) and the inputs are in [`data/`](data/).

| Figure | Topic | Download | Reproduction source |
| --- | --- | --- | --- |
| 1 | Coherent excitation by a fast chirp | [PDF](figures/fig01-coherent-excitation.pdf) | [Schematic script](code/fig1_schematic.py) |
| 2 | Time-domain response to a slow chirp | [PDF](figures/fig02-slow-chirp.pdf) | Notebook and [slow-chirp envelope](data/time_domain/slow_chirp_plot.npz) |
| 3 | Time-domain response to a fast chirp | [PDF](figures/fig03-fast-chirp.pdf) | Notebook, [fast-chirp envelope](data/time_domain/fast_chirp_plot.npz), and [peak calculation](code/fig2_exact.py) |
| 4 | Windowed Fourier spectrum of a chirp | [PDF](figures/fig04-windowed-spectrum.pdf) | Notebook |
| 5 | Resonant Fourier amplitude and spectral width | [PDF](figures/fig05-frequency-response.pdf) | Notebook |
| 6 | Benchmark detection reach | [PDF](figures/fig06-detection-reach.pdf) | [Reach calculation](code/make_fig6_best.py), [ASD processing](code/prepare_ligo_asd.py), and [processed O4b ASD](data/ligo/LLO_O4b_ASD_simple.csv) |
| 7 | Coherence-time matching | [PDF](figures/fig07-coherence-time.pdf) | Notebook |

The [plotting notebook](code/make_figures.ipynb) uses the supplied numerical envelopes as its starting point for Figures 2 and 3.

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

The script recomputes the Figure 3 peak marker on a temporary copy of the input. It runs the notebook's plotting cells without Jupyter and writes seven PDFs and `reach_three_channels_ligo.csv` to `reproduced/`. The PDFs use the same filenames as the reference PDFs in `figures/`. Use `--output-dir PATH` to choose a different destination. To check the figure calculations on a machine without LaTeX, use `python reproduce.py --mathtext`. This uses Matplotlib for labels and may change their typography and placement.

For interactive use, install JupyterLab separately and start it from `code/`. Open `make_figures.ipynb` there. It uses the bundled peak marker and writes outputs to `code/reproduced/`.

## LIGO Livingston O4b noise input

[LLO_O4b_ASD.csv](data/ligo/LLO_O4b_ASD.csv) contains the published Livingston O4b strain amplitude spectral density (ASD) from Figure 2 of the [LVK GWTC-5.0 data release](https://doi.org/10.5281/zenodo.20283666). It contains the `f_llo_o4b` and `h_llo_o4b` arrays from [data_behind_fig2.py](https://zenodo.org/records/20283666/files/data_behind_fig2.py?download=1). Both CSVs list frequency in Hz and ASD in `Hz^-1/2`.

[prepare_ligo_asd.py](code/prepare_ligo_asd.py) produces the [processed ASD used in Figure 6](data/ligo/LLO_O4b_ASD_simple.csv). It selects the samples in 10–5000 Hz. Below 900 Hz it detects narrow peaks using a local median and median absolute deviation in log ASD, then replaces the flagged bins by log–log interpolation across neighboring unflagged samples. At and above 900 Hz it replaces bins more than 1.30 times the local 25th-percentile ASD with that percentile, estimated in a 25-sample moving window. The frequency grid and unflagged ASD values are retained. The Figure 6 calculation squares the processed ASD to obtain the noise PSD.

Run from the repository root with the bundled input.

```sh
python code/prepare_ligo_asd.py
```

To reproduce the same result directly from the LVK release, download `data_behind_fig2.py` from the link above and pass its path.

```sh
python code/prepare_ligo_asd.py --gwtc-figure-data path/to/data_behind_fig2.py
```

Both commands write `LLO_O4b_ASD_simple.csv` and a before-and-after diagnostic plot to `reproduced/ligo/`. The processed table has 618 rows, of which 53 ASD values were replaced. `--output-dir PATH` selects another destination.
