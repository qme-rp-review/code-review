#!/usr/bin/env python3
"""Compute c_{1,0} for one pure Z defect per l four-site cells.

Output columns are [l, c_{1,0}], l=2,...,12. The overlap uses the same
right-mode gauge as the spectrum package. Each canonical Z string has a
nonzero expectation only if all its sites belong to the defect sublattice;
averaging its four-site translates over one period supplies the factor 1/l.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def periodic_overlap(mode: np.ndarray, period: int) -> complex:
    words = mode.shape[0] // 4
    support = words.bit_length()
    offsets = range(4 * period, support, 4 * period)
    indices = [0]
    for offset in offsets:
        indices += [index | (1 << (offset - 1)) for index in indices]
    # Only the source sublattice a=0 can overlap the defects at j=0 mod 4l.
    return complex(np.sum(mode[indices, 0]) / period)


def run(args: argparse.Namespace) -> Path:
    mode = np.load(args.mode, allow_pickle=False)
    support = (mode.shape[0] // 4).bit_length()
    result = np.asarray(
        [(period, periodic_overlap(mode, period)) for period in range(2, 13)],
        dtype=np.complex128,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"c10_rp_point_periodic_c0_r{support}.npy"
    np.save(path, result, allow_pickle=False)
    print(f"wrote {path}", flush=True)
    return path


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[2] / "data_submit"
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--mode", type=Path, default=root / "qca/rp_z_k0_vectors_r13.npy")
    result.add_argument("--output-dir", type=Path, default=root)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
