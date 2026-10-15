#!/usr/bin/env python3
"""Save the no-fit leading RP saddle for an isolated diagonal point defect.

The defect is ``|0><0|`` at ``center`` in an otherwise maximally mixed chain.
Equivalently, this is the ``L -> infinity`` limit of one point defect per
``L`` four-site cells.  The saved columns are ``[time, D_HS^2]``.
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


def saddle_curve(
    spectrum: np.ndarray,
    mode: np.ndarray,
    diffusion: float,
    center: int,
    t_max: int,
) -> tuple[np.ndarray, float, float]:
    support = infer_support(mode)
    zero = int(np.argmin(np.abs(spectrum[:, 0].real)))
    eigenvalue = abs(complex(spectrum[zero, 1]))
    right = np.asarray(mode[:, 0], dtype=np.complex128)
    left = np.asarray(mode[:, 1], dtype=np.complex128)
    left /= np.conj(np.vdot(left, right))

    source = index_for_sites((center,), support)
    output_norm = np.sum(np.abs(left[output_indices(support)]) ** 2) / 16.0
    coefficient = float(abs(right[source]) ** 2 * output_norm)

    times = np.arange(t_max + 1, dtype=np.float64)
    values = np.full(t_max + 1, np.nan, dtype=np.float64)
    positive = times[1:]
    values[1:] = (
        coefficient
        * eigenvalue ** (2.0 * positive)
        / (4.0 * np.pi * diffusion * positive)
    )
    return np.column_stack((times, values)), coefficient, eigenvalue


def output_name(center: int, support: int) -> str:
    return f"dhs2_rp_point_Linf_c{center % 4}_r{support}.npy"


def run(args: argparse.Namespace) -> Path:
    spectrum = np.load(args.spectrum, allow_pickle=False)
    mode = np.load(args.mode, allow_pickle=False)
    diffusion = float(np.load(args.diffusion, allow_pickle=False)[0])
    support = infer_support(mode)
    curve, coefficient, eigenvalue = saddle_curve(
        spectrum,
        mode,
        diffusion,
        args.center,
        args.t_max,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / output_name(args.center, support)
    np.save(path, curve, allow_pickle=False)
    print(f"lambda_0={eigenvalue:.12g}")
    print(f"diffusion={diffusion:.12g}; B_0={coefficient:.12g}")
    print(f"wrote {path}")
    return path


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[2]
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--center", type=int, default=0)
    result.add_argument("--t-max", type=int, default=200)
    result.add_argument(
        "--spectrum", type=Path, default=root / "data_submit" / "qca" / "rp_z_r13.npy"
    )
    result.add_argument(
        "--mode",
        type=Path,
        default=root / "data_submit" / "qca" / "rp_z_k0_vectors_r13.npy",
    )
    result.add_argument(
        "--diffusion",
        type=Path,
        default=root / "data_submit" / "rp_diffusion_r13.npy",
    )
    result.add_argument("--output-dir", type=Path, default=root / "data_submit")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
