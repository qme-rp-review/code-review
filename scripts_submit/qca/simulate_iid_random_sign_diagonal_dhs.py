#!/usr/bin/env python3
"""Disorder-averaged RMS Hilbert--Schmidt distance for a diagonal MQCA state.

The initial product state is

    rho_j = [I + m*s_j*Z]/2,

with independent equiprobable signs.  For each keyed disorder realization,
two independent trajectory groups share the same sign mask.  Their 15
subsystem Walsh-moment vectors give the unbiased cross estimate

    Q_s = sum(P != I) <P>_1 <P>_2 / 16
        = Tr[(rho_A(s)-I/16)^2],

for ``A={0,1,2,3}``.  The saved columns are
``[time, sqrt(E_s Q_s), standard_error]``; the zero-time row is analytic.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import numpy as np


SUBSYSTEM = (0, 1, 2, 3)
PARTITIONS = (2, 0)
UINT64_MASK = (1 << 64) - 1
UINT64_MAX = np.iinfo(np.uint64).max
BYTE_POPCOUNT = np.asarray(
    [value.bit_count() for value in range(256)], dtype=np.uint8
)
WALSH = np.asarray(
    [
        [1.0 - 2.0 * ((value & mask).bit_count() & 1) for mask in range(1, 16)]
        for value in range(16)
    ],
    dtype=np.float64,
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


def mix_uint64(value: int) -> int:
    value &= UINT64_MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & UINT64_MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & UINT64_MASK
    return value ^ (value >> 31)


def keyed_signs(coordinates: np.ndarray, realization: int) -> np.ndarray:
    key = mix_uint64(realization + 0x9E3779B97F4A7C15)
    return np.fromiter(
        (
            1
            if mix_uint64((int(site) & UINT64_MASK) ^ key) >> 63
            else -1
            for site in coordinates
        ),
        dtype=np.int8,
        count=len(coordinates),
    )


def random_words(
    rng: np.random.Generator, shape: tuple[int, ...]
) -> np.ndarray:
    return rng.integers(
        0, UINT64_MAX, endpoint=True, size=shape, dtype=np.uint64
    )


def bernoulli_words(
    rng: np.random.Generator, probability: float, shape: tuple[int, ...]
) -> np.ndarray:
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


def initial_states(
    rng: np.random.Generator, words: int, signs: np.ndarray, magnetization: float
) -> np.ndarray:
    states = np.empty((words, len(signs)), dtype=np.uint64)
    probability_low = 0.5 * (1.0 - magnetization)
    for site, sign in enumerate(signs):
        low = bernoulli_words(rng, probability_low, (words,))
        states[:, site] = low if sign > 0 else ~low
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


def moment_group(
    magnetization: float,
    signs: np.ndarray,
    t_max: int,
    samples: int,
    chunk_words: int,
    seed: int,
) -> np.ndarray:
    minimum, maximum = backward_cone(t_max)
    length = maximum - minimum + 1
    subsystem_offset = SUBSYSTEM[0] - minimum
    total_words = (samples + 63) // 64
    last_mask = final_word_mask(samples)
    histograms = np.zeros((t_max + 1, 16), dtype=np.int64)
    rng = np.random.default_rng(seed)

    for start in range(0, total_words, chunk_words):
        words = min(chunk_words, total_words - start)
        states = initial_states(rng, words, signs, magnetization)
        chunk_last_mask = last_mask if start + words == total_words else UINT64_MAX
        for time in range(t_max + 1):
            histograms[time] += subsystem_histogram(
                states, subsystem_offset, chunk_last_mask
            )
            if time < t_max:
                floquet_bitpacked(states)
    return histograms @ WALSH / samples


def realization_estimate(
    magnetization: float,
    realization: int,
    t_max: int,
    samples: int,
    chunk_words: int,
    seed: int,
) -> np.ndarray:
    minimum, maximum = backward_cone(t_max)
    coordinates = np.arange(minimum, maximum + 1)
    signs = keyed_signs(coordinates, realization)
    streams = np.random.SeedSequence(seed).spawn(2)
    moments = [
        moment_group(
            magnetization,
            signs,
            t_max,
            samples,
            chunk_words,
            int(stream.generate_state(1, dtype=np.uint64)[0]),
        )
        for stream in streams
    ]
    return np.sum(moments[0] * moments[1], axis=1) / 16.0


def realization_task(
    task: tuple[float, int, int, int, int, int]
) -> np.ndarray:
    return realization_estimate(*task)


def analytic_q0(magnetization: float) -> float:
    local_purity = 0.5 * (1.0 + magnetization * magnetization)
    return local_purity**4 - 1.0 / 16.0


def rms_summary(q_realizations: np.ndarray, magnetization: float) -> np.ndarray:
    mean_q = np.mean(q_realizations, axis=0)
    if len(q_realizations) > 1:
        error_q = np.std(q_realizations, axis=0, ddof=1) / math.sqrt(
            len(q_realizations)
        )
    else:
        error_q = np.zeros_like(mean_q)
    mean_q[0] = analytic_q0(magnetization)
    error_q[0] = 0.0

    distance = np.full_like(mean_q, np.nan)
    error = np.full_like(mean_q, np.nan)
    positive = mean_q > 0.0
    distance[positive] = np.sqrt(mean_q[positive])
    error[positive] = error_q[positive] / (2.0 * distance[positive])
    return np.column_stack((np.arange(mean_q.size), distance, error))


def number_tag(value: float) -> str:
    return f"{value:.4g}".replace("-", "neg").replace(".", "p")


def output_name(magnetization: float) -> str:
    return f"dhs_rms_mc_tsb_iid_randomsign_diagonal_m{number_tag(magnetization)}.npy"


def run(args: argparse.Namespace) -> Path:
    tasks = [
        (
            args.m,
            args.seed + 10000019 * realization,
            args.t_max,
            args.samples_per_group,
            args.chunk_words,
            args.seed + 104729 * realization,
        )
        for realization in range(args.realizations)
    ]
    if args.workers == 1:
        values = np.stack([realization_task(task) for task in tasks])
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            values = np.stack(list(executor.map(realization_task, tasks)))
    result = rms_summary(values, args.m)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / output_name(args.m)
    np.save(path, result, allow_pickle=False)
    print(f"wrote {path}", flush=True)
    return path


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[2]
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--m", type=float, default=0.5)
    result.add_argument("--t-max", type=int, default=14)
    result.add_argument("--realizations", type=int, default=64)
    result.add_argument("--samples-per-group", type=int, default=65536)
    result.add_argument("--chunk-words", type=int, default=1024)
    result.add_argument("--workers", type=int, default=1)
    result.add_argument("--seed", type=int, default=2026081002)
    result.add_argument("--output-dir", type=Path, default=root / "data_submit")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
