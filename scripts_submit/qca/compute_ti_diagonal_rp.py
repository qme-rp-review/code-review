#!/usr/bin/env python3
"""No-fit leading RP curve for a diagonal T^4-periodic product state.

Sites ``j = sublattice (mod 4)`` start in ``(I + m Z)/2`` and all other
sites start in ``I/2``.  The saved dominant band and its biorthogonal
zero-momentum mode give

    D_HS^2(t) = B(m) * abs(lambda(0))**(2*t).

The output is a plain two-column array ``[time, D_HS^2]``.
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


def initial_row(
    support: int, magnetization: float, sublattice: int
) -> np.ndarray:
    words_per_sublattice = 1 << (support - 1)
    row = np.zeros(4 * words_per_sublattice, dtype=np.float64)
    for source_sublattice in range(4):
        for local in range(words_per_sublattice):
            word = 1 + 2 * local
            offsets = [
                offset
                for offset in range(word.bit_length())
                if word & (1 << offset)
            ]
            if all(
                (source_sublattice + offset) % 4 == sublattice
                for offset in offsets
            ):
                row[source_sublattice * words_per_sublattice + local] = (
                    magnetization ** len(offsets)
                )
    return row


def number_tag(value: float) -> str:
    text = f"{value:.6g}"
    if text.startswith("-"):
        text = "neg" + text[1:]
    return text.replace(".", "p")


def output_name(sublattice: int, magnetization: float, support: int) -> str:
    return (
        f"dhs_rp_ti_diagonal_sub{sublattice % 4}_"
        f"m{number_tag(magnetization)}_r{support}.npy"
    )


def run(args: argparse.Namespace) -> Path:
    spectrum = np.load(args.spectrum, allow_pickle=False)
    mode = np.load(args.mode, allow_pickle=False)
    support = infer_support(mode)
    sublattice = args.sublattice % 4
    zero = np.argmin(np.abs(spectrum[:, 0].real))
    lambda_zero = abs(complex(spectrum[zero, 1]))
    right = np.asarray(mode[:, 0], dtype=np.complex128)
    left = np.asarray(mode[:, 1], dtype=np.complex128)

    source = initial_row(support, args.m, sublattice)
    output_projection = np.conj(left[output_indices(support)])
    amplitude = np.dot(source, right) * output_projection
    prefactor = float(np.sum(np.abs(amplitude) ** 2) / 16.0)

    times = np.arange(args.t_max + 1, dtype=np.float64)
    values = prefactor * lambda_zero ** (2.0 * times)
    result = np.column_stack((times, values))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / output_name(sublattice, args.m, support)
    np.save(path, result, allow_pickle=False)
    print(f"lambda(0)={lambda_zero:.12g}")
    print(f"B={prefactor:.12g}")
    print(f"wrote {path}")
    return path


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[2]
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--m", type=float, default=0.5)
    result.add_argument("--sublattice", type=int, default=0)
    result.add_argument("--t-max", type=int, default=15)
    result.add_argument("--spectrum", type=Path, default=root / "data_submit" / "qca" / "rp_z_r13.npy")
    result.add_argument(
        "--mode", type=Path, default=root / "data_submit" / "qca" / "rp_z_k0_vectors_r13.npy"
    )
    result.add_argument("--output-dir", type=Path, default=root / "data_submit")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
