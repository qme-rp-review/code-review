#!/usr/bin/env python3
"""Compute the leading-band diffusion coefficient from small-k RP data.

For the cell momentum k, the fit is

    log(abs(lambda(k))) = a - diffusion * k**2.

The first four nonnegative momenta in the input spectrum are used.  The input
columns are ``[k, lambda(k)]`` and the output is a one-element array containing
``diffusion``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def output_name(spectrum: Path) -> str:
    name = spectrum.stem.replace("rp_z_", "rp_diffusion_", 1)
    return f"{name}.npy"


def run(args: argparse.Namespace) -> Path:
    spectrum = np.load(args.spectrum, allow_pickle=False)
    nonnegative = spectrum[spectrum[:, 0].real >= 0.0]
    order = np.argsort(nonnegative[:, 0].real)
    small_k = nonnegative[order[:4]]
    momenta = small_k[:, 0].real
    eigenvalues = np.abs(small_k[:, 1])
    slope, _ = np.polyfit(momenta**2, np.log(eigenvalues), 1)
    diffusion = -float(slope)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / output_name(args.spectrum)
    np.save(path, np.asarray([diffusion]), allow_pickle=False)
    print(f"k={momenta}")
    print(f"abs(lambda)={eigenvalues}")
    print(f"diffusion={diffusion:.12g}")
    print(f"wrote {path}")
    return path


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[2]
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--spectrum", type=Path, default=root / "data_submit" / "qca" / "rp_z_r13.npy"
    )
    result.add_argument("--output-dir", type=Path, default=root / "data_submit")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
