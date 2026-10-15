#!/usr/bin/env python3
"""Bit-packed MQCA simulation for a diagonal T^4-periodic product state.

Sites ``j = sublattice (mod 4)`` start in ``(I + m Z)/2`` and all other
sites start in ``I/2``.  The subsystem is ``A={0,1,2,3}``.  Since both the
state and MQCA remain diagonal in the computational basis, the full
Hilbert--Schmidt distance is the classical collision probability minus
``1/16``.  Each replicate estimates that probability with its unbiased
U-statistic and advances 64 trajectories in every ``uint64``.

The saved array has the columns ``[time, D_HS^2, standard_error]``.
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


def apply_gate_bitpacked(states: np.ndarray) -> None:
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


def floquet_bitpacked(states: np.ndarray) -> None:
    apply_gate_bitpacked(states)
    apply_gate_bitpacked(states[:, 2:-2])


def random_words(
    rng: np.random.Generator, shape: tuple[int, ...]
) -> np.ndarray:
    return rng.integers(
        0, UINT64_MAX, endpoint=True, size=shape, dtype=np.uint64
    )


def bernoulli_words(
    rng: np.random.Generator, probability: float, shape: tuple[int, ...]
) -> np.ndarray:
    """Pack independent Bernoulli samples for any floating-point probability."""
    if probability <= 0.0:
        return np.zeros(shape, dtype=np.uint64)
    if probability >= 1.0:
        return np.full(shape, UINT64_MAX, dtype=np.uint64)

    numerator, denominator = probability.as_integer_ratio()
    unresolved = np.full(shape, UINT64_MAX, dtype=np.uint64)
    result = np.zeros(shape, dtype=np.uint64)
    for shift in range(denominator.bit_length() - 2, -1, -1):
        draw = random_words(rng, shape)
        if (numerator >> shift) & 1:
            result |= unresolved & ~draw
            unresolved &= draw
        else:
            unresolved &= ~draw
        if not np.any(unresolved):
            break
    return result


def initial_state(
    rng: np.random.Generator,
    shape: tuple[int, int],
    coordinate_minimum: int,
    magnetization: float,
    sublattice: int,
) -> np.ndarray:
    states = random_words(rng, shape)
    first = (sublattice - coordinate_minimum) % 4
    selected = states[:, first::4]
    states[:, first::4] = bernoulli_words(
        rng, 0.5 * (1.0 - magnetization), selected.shape
    )
    return states


def count_set_bits(words: np.ndarray) -> int:
    if hasattr(np, "bitwise_count"):
        return int(np.bitwise_count(words).sum(dtype=np.uint64))
    return int(BYTE_POPCOUNT[words.view(np.uint8)].sum(dtype=np.uint64))


def final_word_mask(samples: int) -> np.uint64:
    remainder = samples % 64
    if remainder == 0:
        return UINT64_MAX
    return (np.uint64(1) << np.uint64(remainder)) - np.uint64(1)


def packed_histogram(
    states: np.ndarray, subsystem_offset: int, last_mask: np.uint64
) -> np.ndarray:
    local = states[:, subsystem_offset : subsystem_offset + 4]
    counts = np.empty(16, dtype=np.int64)
    for label in range(16):
        selected = np.full(states.shape[0], UINT64_MAX, dtype=np.uint64)
        selected[-1] = last_mask
        for site in range(4):
            bit = local[:, site]
            selected &= bit if label & (8 >> site) else ~bit
        counts[label] = count_set_bits(selected)
    return counts


def simulate_replicate(
    t_max: int,
    samples: int,
    chunk_words: int,
    seed: int,
    magnetization: float,
    sublattice: int,
) -> np.ndarray:
    coordinate_minimum, coordinate_maximum = backward_cone(t_max)
    length = coordinate_maximum - coordinate_minimum + 1
    subsystem_offset = -coordinate_minimum
    total_words = (samples + 63) // 64
    last_mask = final_word_mask(samples)
    histograms = np.zeros((t_max + 1, 16), dtype=np.int64)
    rng = np.random.default_rng(seed)

    for start in range(0, total_words, chunk_words):
        words = min(chunk_words, total_words - start)
        states = initial_state(
            rng,
            (words, length),
            coordinate_minimum,
            magnetization,
            sublattice,
        )
        chunk_last_mask = last_mask if start + words == total_words else UINT64_MAX
        for time in range(t_max + 1):
            histograms[time] += packed_histogram(
                states, subsystem_offset, chunk_last_mask
            )
            if time < t_max:
                floquet_bitpacked(states)

    collisions = np.sum(
        histograms * (histograms - 1), axis=1, dtype=np.float64
    )
    return collisions / (samples * (samples - 1)) - 1.0 / 16.0


def simulate_replicate_star(task: tuple[int, int, int, int, float, int]) -> np.ndarray:
    return simulate_replicate(*task)


def number_tag(value: float) -> str:
    text = f"{value:.6g}"
    if text.startswith("-"):
        text = "neg" + text[1:]
    return text.replace(".", "p")


def output_name(sublattice: int, magnetization: float) -> str:
    return (
        f"dhs_mc_ti_diagonal_sub{sublattice % 4}_"
        f"m{number_tag(magnetization)}.npy"
    )


def run(args: argparse.Namespace) -> Path:
    sublattice = args.sublattice % 4
    tasks = [
        (
            args.t_max,
            args.samples,
            args.chunk_words,
            args.seed + 104729 * replicate,
            args.m,
            sublattice,
        )
        for replicate in range(args.replicates)
    ]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            values = np.stack(list(executor.map(simulate_replicate_star, tasks)))
    else:
        values = np.stack([simulate_replicate_star(task) for task in tasks])

    mean = values.mean(axis=0)
    if len(values) > 1:
        error = values.std(axis=0, ddof=1) / math.sqrt(len(values))
    else:
        error = np.zeros_like(mean)
    result = np.column_stack((np.arange(args.t_max + 1), mean, error))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / output_name(sublattice, args.m)
    np.save(path, result, allow_pickle=False)
    print(f"wrote {path}")
    return path


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[2]
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--m", type=float, default=0.5)
    result.add_argument("--sublattice", type=int, default=0)
    result.add_argument("--t-max", type=int, default=15)
    result.add_argument("--replicates", type=int, default=16)
    result.add_argument("--samples", type=int, default=8388608)
    result.add_argument("--chunk-words", type=int, default=4096)
    result.add_argument("--workers", type=int, default=1)
    result.add_argument("--seed", type=int, default=2026080309)
    result.add_argument("--output-dir", type=Path, default=root / "data_submit")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
