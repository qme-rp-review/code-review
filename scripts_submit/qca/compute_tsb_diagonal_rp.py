#!/usr/bin/env python3
"""No-fit leading RP curve for a diagonal finite-defect product state.

Only the sites selected by ``--defect-sites`` have

    rho_j = (I + m Z) / 2,

and every other site is maximally mixed.  The saved dominant RP band, its
biorthogonal zero-momentum eigenvectors, and the diffusion data determine

    D_HS^2(t) = B(m) * abs(lambda(0))**(2*t) / (4*pi*diffusion*t).

The output columns are ``[time, D_HS^2]`` and the value at zero time is NaN.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np


SUBSYSTEM = (0, 1, 2, 3)


def infer_support(mode: np.ndarray) -> int:
    return int(round(math.log2(len(mode) // 4))) + 1


def index_for_sites(sites: tuple[int, ...], support: int) -> int:
    left = min(sites)
    word = sum(1 << (site - left) for site in sites)
    return (left % 4) * (1 << (support - 1)) + (word >> 1)


def output_indices(support: int) -> np.ndarray:
    return np.asarray(
        [
            index_for_sites(
                tuple(
                    site
                    for offset, site in enumerate(SUBSYSTEM)
                    if subset & (1 << offset)
                ),
                support,
            )
            for subset in range(1, 1 << len(SUBSYSTEM))
        ],
        dtype=np.int64,
    )


def defect_source(
    support: int,
    defect_sites: tuple[int, ...],
    magnetization: float,
) -> np.ndarray:
    source = np.zeros(4 * (1 << (support - 1)), dtype=np.float64)
    for subset in range(1, 1 << len(defect_sites)):
        sites = tuple(
            site
            for offset, site in enumerate(defect_sites)
            if subset & (1 << offset)
        )
        if max(sites) - min(sites) + 1 <= support:
            source[index_for_sites(sites, support)] += magnetization ** len(sites)
    return source


def zero_momentum_eigenvalue(spectrum: np.ndarray) -> complex:
    index = int(np.argmin(np.abs(spectrum[:, 0].real)))
    return complex(spectrum[index, 1])


def number_tag(value: float) -> str:
    return (
        f"{value:.8g}"
        .replace("-", "neg")
        .replace("+", "")
        .replace(".", "p")
    )


def site_tag(site: int) -> str:
    return f"neg{abs(site)}" if site < 0 else str(site)


def output_name(
    defect_sites: tuple[int, ...], magnetization: float, support: int
) -> str:
    sites = "_".join(site_tag(site) for site in defect_sites)
    return (
        f"dhs_rp_tsb_diagonal_defect{sites}_m{number_tag(magnetization)}_"
        f"r{support}.npy"
    )


def run(args: argparse.Namespace) -> Path:
    spectrum = np.load(args.spectrum, allow_pickle=False)
    mode = np.load(args.mode, allow_pickle=False)
    diffusion = float(np.load(args.diffusion_data, allow_pickle=False)[0])
    support = infer_support(mode)
    right = np.asarray(mode[:, 0], dtype=np.complex128)
    left = np.asarray(mode[:, 1], dtype=np.complex128)
    lambda_zero = zero_momentum_eigenvalue(spectrum)
    defect_sites = tuple(sorted(set(args.defect_sites)))

    source = defect_source(support, defect_sites, args.m)
    source_projection = np.dot(source, right)
    amplitude = source_projection * np.conj(left[output_indices(support)])
    coefficient = float(
        np.sum(np.abs(amplitude) ** 2) / 16.0
    )

    times = np.arange(args.t_max + 1)
    exponential = abs(lambda_zero) ** (2 * times)
    curve = np.full(args.t_max + 1, np.nan, dtype=np.float64)
    positive = times > 0
    curve[positive] = (
        coefficient
        * exponential[positive]
        / (4.0 * math.pi * diffusion * times[positive])
    )
    result = np.column_stack((times, curve))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / output_name(defect_sites, args.m, support)
    np.save(path, result, allow_pickle=False)
    print(f"lambda(0)={lambda_zero.real:+.12g}{lambda_zero.imag:+.3g}i")
    print(f"diffusion={diffusion:.12g}; B={coefficient:.12g}")
    print(f"wrote {path}")
    return path


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[2]
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--defect-sites", type=int, nargs="+", default=(0, 1, 2))
    result.add_argument("--m", type=float, default=1.0)
    result.add_argument("--t-max", type=int, default=15)
    result.add_argument(
        "--diffusion-data",
        type=Path,
        default=root / "data_submit" / "rp_diffusion_r13.npy",
    )
    result.add_argument(
        "--spectrum", type=Path, default=root / "data_submit" / "qca" / "rp_z_r13.npy"
    )
    result.add_argument(
        "--mode", type=Path, default=root / "data_submit" / "qca" / "rp_z_k0_vectors_r13.npy"
    )
    result.add_argument("--output-dir", type=Path, default=root / "data_submit")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
