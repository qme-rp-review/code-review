#!/usr/bin/env python3
"""No-fit leading RP curve for diagonal iid random-sign product states.

Each site starts in ``rho_j = (I + m*s_j*Z)/2``, where the signs ``s_j``
are independent and balanced.  The output columns are
``[time, sqrt(E[D_HS^2])]`` and start at ``time=1``.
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


def source_power(right: np.ndarray, support: int, magnetization: float) -> float:
    words_per_sublattice = 1 << (support - 1)
    degrees = np.fromiter(
        ((1 + 2 * local).bit_count() for local in range(words_per_sublattice)),
        dtype=np.int64,
        count=words_per_sublattice,
    )
    weights = magnetization ** (2 * degrees)
    modes = right.reshape(4, words_per_sublattice)
    return float(np.sum(np.abs(modes) ** 2 * weights[None, :]))


def number_tag(value: float) -> str:
    text = f"{value:.6g}"
    if text.startswith("-"):
        text = "neg" + text[1:]
    return text.replace(".", "p")


def output_name(magnetization: float, support: int) -> str:
    return (
        f"d_rms_rp_iid_diagonal_randomsign_m{number_tag(magnetization)}_"
        f"r{support}.npy"
    )


def run(args: argparse.Namespace) -> Path:
    spectrum = np.load(args.spectrum, allow_pickle=False)
    mode = np.load(args.mode, allow_pickle=False)
    diffusion = float(np.load(args.diffusion_data, allow_pickle=False)[0])
    support = infer_support(mode)
    zero = int(np.argmin(np.abs(spectrum[:, 0].real)))
    lambda_zero = abs(complex(spectrum[zero, 1]))
    right = np.asarray(mode[:, 0], dtype=np.complex128)
    left = np.asarray(mode[:, 1], dtype=np.complex128)

    s_zero = source_power(right, support, args.m)
    q_a = float(np.sum(np.abs(left[output_indices(support)]) ** 2) / 16.0)
    amplitude = math.sqrt(q_a * s_zero / math.sqrt(8.0 * math.pi * diffusion))

    times = np.arange(1, args.t_max + 1, dtype=np.float64)
    values = amplitude * lambda_zero**times * times ** (-0.25)
    result = np.column_stack((times, values))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / output_name(args.m, support)
    np.save(path, result, allow_pickle=False)
    print(f"wrote {path}")
    return path


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[2]
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--m", type=float, default=0.5)
    result.add_argument("--t-max", type=int, default=14)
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
