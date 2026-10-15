#!/usr/bin/env python3
"""Monte Carlo D_HS^2 for a periodic point-defect product state.

The MQCA is invariant under four-site translations.  With ``L`` four-site
cells per period, the initial diagonal product state is

    rho_j = |0><0|  if j = center (mod 4*L),
            I/2     otherwise.

The subsystem is ``A={0,1,2,3}``.  The saved columns are
``[time, D_HS^2, standard error]``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import numpy as np


SUBSYSTEM = (0, 1, 2, 3)
PARTITIONS = (2, 0)
UINT64_MAX = np.iinfo(np.uint64).max
BYTE_POPCOUNT = np.asarray(
    [value.bit_count() for value in range(256)], dtype=np.uint8
)


def block_start(site: int, partition: int) -> int:
    return site - ((site - partition) % 4)


def backward_cone(depth: int) -> tuple[int, int]:
    active = set(SUBSYSTEM)
    for _ in range(depth):
        for partition in reversed(PARTITIONS):
            starts = {block_start(site, partition) for site in active}
            active = {wire for start in starts for wire in range(start, start + 4)}
    return min(active), max(active)


def apply_gate(states: np.ndarray) -> None:
    blocks = states.reshape(*states.shape[:-1], -1, 4)
    x0, x1, x2, x3 = (blocks[..., site] for site in range(4))
    control = x0 & x3
    x1 ^= control
    x2 ^= control
    control = x1 & x2
    x0 ^= control
    x3 ^= control
    x1 ^= x0
    x2 ^= x3
    control = x1 & x2
    x0 ^= control
    x3 ^= control
    x2 ^= x0
    x1 ^= x3


def floquet(states: np.ndarray) -> None:
    apply_gate(states)
    apply_gate(states[:, 2:-2])


def random_words(
    rng: np.random.Generator, shape: tuple[int, ...]
) -> np.ndarray:
    return rng.integers(
        0, UINT64_MAX, endpoint=True, size=shape, dtype=np.uint64
    )


def defect_mask(
    coordinates: np.ndarray, period_cells: int, center: int
) -> np.ndarray:
    """Select sites satisfying ``j = center (mod 4*period_cells)``."""
    return np.remainder(coordinates - center, 4 * period_cells) == 0


def initial_states(
    rng: np.random.Generator,
    words: int,
    coordinates: np.ndarray,
    period_cells: int,
    center: int,
) -> np.ndarray:
    """Sample the mixed sites and set every point defect exactly to zero."""
    states = random_words(rng, (words, len(coordinates)))
    states[:, defect_mask(coordinates, period_cells, center)] = np.uint64(0)
    return states


def final_word_mask(samples: int) -> np.uint64:
    remainder = samples % 64
    if remainder == 0:
        return UINT64_MAX
    return (np.uint64(1) << np.uint64(remainder)) - np.uint64(1)


def count_set_bits(words: np.ndarray) -> int:
    if hasattr(np, "bitwise_count"):
        return int(np.bitwise_count(words).sum(dtype=np.uint64))
    return int(BYTE_POPCOUNT[words.view(np.uint8)].sum(dtype=np.uint64))


def subsystem_histogram(
    states: np.ndarray,
    subsystem_offset: int,
    last_mask: np.uint64,
) -> np.ndarray:
    local = states[:, subsystem_offset : subsystem_offset + 4]
    counts = np.empty(16, dtype=np.int64)
    for label in range(16):
        selected = np.full(states.shape[0], UINT64_MAX, dtype=np.uint64)
        for site in range(4):
            bit = local[:, site]
            selected &= bit if label & (8 >> site) else ~bit
        selected[-1] &= last_mask
        counts[label] = count_set_bits(selected)
    return counts


def collision_dhs2(histograms: np.ndarray, samples: int) -> np.ndarray:
    """Return the unbiased collision estimate of D_HS^2."""
    centered = histograms.astype(np.float64) - samples / 16.0
    return (
        np.sum(centered * centered, axis=1) / samples - 15.0 / 16.0
    ) / (samples - 1)


def simulate_replicate(
    t_max: int,
    samples: int,
    chunk_words: int,
    seed: int,
    period_cells: int,
    center: int,
) -> np.ndarray:
    coordinate_minimum, coordinate_maximum = backward_cone(t_max)
    coordinates = np.arange(coordinate_minimum, coordinate_maximum + 1)
    subsystem_offset = SUBSYSTEM[0] - coordinate_minimum
    total_words = (samples + 63) // 64
    last_mask = final_word_mask(samples)
    histograms = np.zeros((t_max + 1, 16), dtype=np.int64)
    rng = np.random.default_rng(seed)

    for start in range(0, total_words, chunk_words):
        words = min(chunk_words, total_words - start)
        states = initial_states(
            rng, words, coordinates, period_cells, center
        )
        chunk_last_mask = last_mask if start + words == total_words else UINT64_MAX
        for time in range(t_max + 1):
            histograms[time] += subsystem_histogram(
                states, subsystem_offset, chunk_last_mask
            )
            if time < t_max:
                floquet(states)

    return collision_dhs2(histograms, samples)


def simulate_replicate_star(
    task: tuple[int, int, int, int, int, int]
) -> np.ndarray:
    return simulate_replicate(*task)


def output_name(period_cells: int, center: int) -> str:
    center_residue = center % (4 * period_cells)
    return f"dhs2_mc_point_L{period_cells}_c{center_residue}.npy"


def run(args: argparse.Namespace) -> Path:
    tasks = [
        (
            args.t_max,
            args.samples,
            args.chunk_words,
            args.seed + 104729 * replicate,
            args.period_cells,
            args.center,
        )
        for replicate in range(args.replicates)
    ]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            values = np.stack(list(executor.map(simulate_replicate_star, tasks)))
    else:
        values = np.stack([simulate_replicate_star(task) for task in tasks])

    mean = np.mean(values, axis=0)
    error = (
        np.std(values, axis=0, ddof=1) / math.sqrt(args.replicates)
        if args.replicates > 1
        else np.zeros(args.t_max + 1)
    )
    result = np.column_stack((np.arange(args.t_max + 1), mean, error))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / output_name(args.period_cells, args.center)
    np.save(path, result, allow_pickle=False)
    print(f"wrote {path}", flush=True)
    return path


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--period-cells", type=int, default=8)
    result.add_argument("--center", type=int, default=0)
    result.add_argument("--t-max", type=int, default=20)
    result.add_argument("--replicates", type=int, default=16)
    result.add_argument("--samples", type=int, default=8388608)
    result.add_argument("--chunk-words", type=int, default=4096)
    result.add_argument("--workers", type=int, default=1)
    result.add_argument("--seed", type=int, default=2026081202)
    result.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data_submit",
    )
    return result


if __name__ == "__main__":
    run(parser().parse_args())
