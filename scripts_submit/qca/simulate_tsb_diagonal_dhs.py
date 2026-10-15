#!/usr/bin/env python3
"""Full D_HS for a diagonal finite-defect product state in the MQCA.

Only the sites selected by ``--defect-sites`` have

    rho_j = (I + m Z) / 2,

and every other site is maximally mixed.  Since the QCA is a permutation in
the computational basis, the reduced state remains diagonal.  The full
Hilbert--Schmidt distance is therefore obtained from an unbiased collision
U-statistic.  Sixty-four trajectories are evolved in each uint64 word.

The output columns are ``[time, D_HS, standard error]``.
The filename records every defect coordinate and ``m``, for example
``dhs_mc_tsb_diagonal_defect0_1_2_m1.npy``.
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


def bernoulli_words(
    rng: np.random.Generator, words: int, probability_one: float
) -> np.ndarray:
    bits = rng.random((words, 64)) < probability_one
    shifts = np.arange(64, dtype=np.uint64)
    return np.sum(
        bits.astype(np.uint64) << shifts,
        axis=1,
        dtype=np.uint64,
    )


def initial_states(
    rng: np.random.Generator,
    words: int,
    length: int,
    coordinate_minimum: int,
    defect_sites: tuple[int, ...],
    magnetization: float,
) -> np.ndarray:
    states = random_words(rng, (words, length))
    probability_one = 0.5 * (1.0 - magnetization)
    for site in defect_sites:
        if coordinate_minimum <= site < coordinate_minimum + length:
            states[:, site - coordinate_minimum] = bernoulli_words(
                rng, words, probability_one
            )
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


def simulate_replicate(
    t_max: int,
    samples: int,
    chunk_words: int,
    seed: int,
    defect_sites: tuple[int, ...],
    magnetization: float,
) -> np.ndarray:
    coordinate_minimum, coordinate_maximum = backward_cone(t_max)
    length = coordinate_maximum - coordinate_minimum + 1
    subsystem_offset = SUBSYSTEM[0] - coordinate_minimum
    total_words = (samples + 63) // 64
    last_mask = final_word_mask(samples)
    histograms = np.zeros((t_max + 1, 16), dtype=np.int64)
    rng = np.random.default_rng(seed)

    for start in range(0, total_words, chunk_words):
        words = min(chunk_words, total_words - start)
        states = initial_states(
            rng,
            words,
            length,
            coordinate_minimum,
            defect_sites,
            magnetization,
        )
        chunk_last_mask = last_mask if start + words == total_words else UINT64_MAX
        for time in range(t_max + 1):
            histograms[time] += subsystem_histogram(
                states, subsystem_offset, chunk_last_mask
            )
            if time < t_max:
                floquet(states)

    collisions = np.sum(
        histograms * (histograms - 1), axis=1, dtype=np.float64
    )
    return collisions / (samples * (samples - 1)) - 1.0 / 16.0


def simulate_replicate_star(
    task: tuple[int, int, int, int, tuple[int, ...], float]
) -> np.ndarray:
    return simulate_replicate(*task)


def number_tag(value: float) -> str:
    return (
        f"{value:.8g}"
        .replace("-", "neg")
        .replace("+", "")
        .replace(".", "p")
    )


def site_tag(site: int) -> str:
    return f"neg{abs(site)}" if site < 0 else str(site)


def output_name(defect_sites: tuple[int, ...], magnetization: float) -> str:
    sites = "_".join(site_tag(site) for site in defect_sites)
    return f"dhs_mc_tsb_diagonal_defect{sites}_m{number_tag(magnetization)}.npy"


def run(args: argparse.Namespace) -> Path:
    defect_sites = tuple(sorted(set(args.defect_sites)))
    tasks = [
        (
            args.t_max,
            args.samples,
            args.chunk_words,
            args.seed + 104729 * replicate,
            defect_sites,
            args.m,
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
    path = args.output_dir / output_name(defect_sites, args.m)
    np.save(path, result, allow_pickle=False)
    print(f"wrote {path}")
    return path


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--defect-sites", type=int, nargs="+", default=(0, 1, 2))
    result.add_argument("--m", type=float, default=1.0)
    result.add_argument("--t-max", type=int, default=15)
    result.add_argument("--replicates", type=int, default=16)
    result.add_argument("--samples", type=int, default=16777216)
    result.add_argument("--chunk-words", type=int, default=4096)
    result.add_argument("--workers", type=int, default=1)
    result.add_argument("--seed", type=int, default=2026080502)
    result.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data_submit",
    )
    return result


if __name__ == "__main__":
    run(parser().parse_args())
