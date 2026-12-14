"""Regenerate the seven manuscript figures from the supplied inputs."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import warnings


ROOT = Path(__file__).resolve().parent
OUTPUT_FILES = (
    "fig01-coherent-excitation.pdf",
    "fig02-slow-chirp.pdf",
    "fig03-fast-chirp.pdf",
    "fig04-windowed-spectrum.pdf",
    "fig05-frequency-response.pdf",
    "fig06-detection-reach.pdf",
    "reach_three_channels_ligo.csv",
    "fig07-coherence-time.pdf",
)


def render_figures(code_dir, mathtext):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    original_dir = Path.cwd()
    sys.path.insert(0, str(code_dir))
    try:
        os.chdir(code_dir)
        if mathtext:
            from fig1_schematic import STYLE
            from paperstyle import PAPER_RC

            for style in (STYLE, PAPER_RC):
                style.update({
                    "text.usetex": False,
                    "font.serif": ["DejaVu Serif"],
                    "mathtext.fontset": "cm",
                })

        notebook = json.loads(Path("make_figures.ipynb").read_text(encoding="utf-8"))
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=".*(?:Agg|agg).*non-(?:interactive|GUI).*"
            )
            for cell in notebook["cells"]:
                if cell["cell_type"] == "markdown":
                    heading = "".join(cell["source"]).splitlines()[0]
                    print(heading.lstrip("# "), flush=True)
                elif cell["cell_type"] == "code":
                    # Each plotting cell is self-contained.
                    source = "".join(cell["source"])
                    exec(compile(source, cell["id"], "exec"), {"__name__": "__main__"})
                    plt.close("all")
    finally:
        os.chdir(original_dir)
        sys.path.pop(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reproduced")
    parser.add_argument(
        "--mathtext", action="store_true",
        help="Use Matplotlib math text instead of LaTeX for figure labels.",
    )
    args = parser.parse_args()
    if not args.mathtext:
        latex = shutil.which("latex")
        if not latex:
            parser.error("LaTeX is unavailable. Install it or use --mathtext.")
        try:
            subprocess.run(
                [latex, "--version"], stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, check=True,
            )
        except (OSError, subprocess.CalledProcessError) as error:
            parser.error(f"LaTeX could not start ({error}). Use --mathtext to check the figures.")

    with tempfile.TemporaryDirectory(prefix="hfgw-figures-") as temporary:
        work = Path(temporary).resolve()
        code_dir = work / "code"
        shutil.copytree(
            ROOT / "code", code_dir,
            ignore=shutil.ignore_patterns("reproduced", "__pycache__", ".ipynb_checkpoints"),
        )
        data_dir = work / "data"
        shutil.copytree(ROOT / "data", data_dir)
        subprocess.run(
            [sys.executable, "fig2_exact.py", str(data_dir / "time_domain")],
            cwd=code_dir, check=True,
        )
        os.environ.setdefault("MPLCONFIGDIR", str(work / "matplotlib"))
        render_figures(code_dir, args.mathtext)
        generated = code_dir / "reproduced"
        for filename in OUTPUT_FILES:
            expected = generated / filename
            if not expected.is_file() or not expected.stat().st_size:
                raise RuntimeError(f"Expected a nonempty output file: {filename}")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for filename in OUTPUT_FILES:
            shutil.copy2(generated / filename, args.output_dir / filename)

    print(f"Reproduced seven figures and the reach CSV in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
