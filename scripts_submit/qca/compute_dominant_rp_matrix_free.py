#!/usr/bin/env python3
"""Matrix-free dominant nonidentity MQCA Ruelle--Pollicott band.

This computes exactly the same finite-support diagonal Z/Walsh operator as
``old_script/compute_dominant_rp.py``, but never forms its increasingly dense
sparse matrix.  For an input coefficient vector, the source Walsh polynomial is
evaluated on every backward-cone configuration.  Only target Walsh
coefficients supported on at most ``r`` consecutive sites are then recovered
from sliding-window marginals.  The adjoint action reverses these operations.

Momentum ``k`` is conjugate to one four-site translation T^4.  The saved
spectrum and optional k=0 right/left modes have the same names, shapes, basis
order, normalization, and complex NumPy dtypes as the explicit-family script.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla


GATE_HEX = "07254cf8e93dab16"
PARTITION_A = 2
PARTITION_B = 0


def parse_gate(text: str) -> np.ndarray:
    clean = text.strip().replace(" ", "").replace(",", "")
    return np.asarray([int(char, 16) for char in clean], dtype=np.uint8)


def block_start(site: int, partition_start: int) -> int:
    return site - ((site - partition_start) % 4)


def dependency_geometry(
    left: int, support: int
) -> tuple[list[int], list[int], int, int]:
    """One-period backward cone of an interval [left,left+support)."""
    source_sites = range(left, left + support)
    second_starts = sorted({block_start(site, PARTITION_B) for site in source_sites})
    middle_sites = [site for start in second_starts for site in range(start, start + 4)]
    first_starts = sorted({block_start(site, PARTITION_A) for site in middle_sites})
    return first_starts, second_starts, min(first_starts), max(first_starts) + 3


def reverse_nibble(value: int) -> int:
    """Reverse four bits, converting little-endian site order to gate order."""
    return (
        ((value & 0x1) << 3)
        | ((value & 0x2) << 1)
        | ((value & 0x4) >> 1)
        | ((value & 0x8) >> 3)
    )


def little_endian_gate(gate: np.ndarray) -> np.ndarray:
    """Gate lookup with bit zero representing the leftmost physical site."""
    return np.asarray(
        [reverse_nibble(int(gate[reverse_nibble(code)])) for code in range(16)],
        dtype=np.uint32,
    )


def fwht_inplace(values: np.ndarray) -> None:
    """Unnormalized in-place Walsh--Hadamard transform."""
    half = 1
    while 2 * half <= len(values):
        view = values.reshape(-1, 2 * half)
        first = view[:, :half].copy()
        view[:, :half] = first + view[:, half:]
        view[:, half:] = first - view[:, half:]
        half *= 2


@dataclass(frozen=True)
class TargetGroup:
    """Target masks assigned to one length-r sliding window."""

    masks: np.ndarray
    rows: np.ndarray
    displacements: np.ndarray


@dataclass(frozen=True)
class ConePart:
    """Precomputed source map and target metadata for one sublattice."""

    source_codes: np.ndarray
    width: int
    target_groups: tuple[TargetGroup, ...]


def build_target_groups(
    support: int, cone_minimum: int, width: int
) -> tuple[TargetGroup, ...]:
    """Enumerate each nonzero target mask of span at most support once."""
    words_per_sublattice = 1 << (support - 1)
    final_window = width - support
    groups: list[TargetGroup] = []

    for window_left in range(final_window + 1):
        masks: list[np.ndarray] = []
        rows: list[np.ndarray] = []
        displacements: list[np.ndarray] = []

        # Earlier windows own masks whose first set bit is at their left edge.
        # The final window owns all remaining masks, including shorter tails.
        first_positions = (
            [window_left]
            if window_left < final_window
            else range(window_left, width)
        )
        for first in first_positions:
            available = min(support, width - first)
            local = np.arange(1 << (available - 1), dtype=np.intp)
            canonical_word = 1 + 2 * local
            masks.append(canonical_word << (first - window_left))

            physical_left = cone_minimum + first
            target_sublattice = physical_left % 4
            displacement = (physical_left - target_sublattice) // 4
            rows.append(target_sublattice * words_per_sublattice + local)
            displacements.append(
                np.full(len(local), displacement, dtype=np.int16)
            )

        groups.append(
            TargetGroup(
                masks=np.concatenate(masks),
                rows=np.concatenate(rows),
                displacements=np.concatenate(displacements),
            )
        )
    return tuple(groups)


class MatrixFreeFamily:
    """Exact finite-support Z-sector operator with reusable cone workspaces."""

    def __init__(
        self,
        gate: np.ndarray,
        support: int,
        *,
        chunk_size: int,
        progress: bool,
    ) -> None:
        self.support = support
        self.words_per_sublattice = 1 << (support - 1)
        self.dimension = 4 * self.words_per_sublattice
        self.chunk_size = chunk_size
        self.progress = progress

        geometries = [dependency_geometry(source, support) for source in range(4)]
        grouped_sources: dict[
            tuple[tuple[int, ...], tuple[int, ...], int, int], list[int]
        ] = defaultdict(list)
        for source, (first, second, minimum, maximum) in enumerate(geometries):
            grouped_sources[(tuple(first), tuple(second), minimum, maximum)].append(
                source
            )

        code_dtype: type[np.generic]
        if support <= 16:
            code_dtype = np.uint16
        elif support <= 32:
            code_dtype = np.uint32
        else:
            code_dtype = np.uint64

        gate_lookup = little_endian_gate(gate)
        source_codes: list[np.ndarray | None] = [None] * 4
        for (first, second, minimum, maximum), sources in grouped_sources.items():
            width = maximum - minimum + 1
            sample_count = 1 << width
            state_dtype = np.uint32 if width <= 32 else np.uint64
            outputs = {
                source: np.empty(sample_count, dtype=code_dtype)
                for source in sources
            }
            if progress:
                print(
                    f"  precomputing cone width={width} for sublattices "
                    f"{','.join(map(str, sources))}",
                    flush=True,
                )

            for start in range(0, sample_count, chunk_size):
                stop = min(start + chunk_size, sample_count)
                states = np.arange(start, stop, dtype=state_dtype)
                for block in (*first, *second):
                    shift = block - minimum
                    old = (states >> shift) & 0xF
                    mapped = gate_lookup[old]
                    states ^= (old ^ mapped) << shift
                for source in sources:
                    outputs[source][start:stop] = (
                        (states >> (source - minimum)) & ((1 << support) - 1)
                    ).astype(code_dtype)

            for source, codes in outputs.items():
                source_codes[source] = codes

        metadata_cache: dict[tuple[int, int], tuple[TargetGroup, ...]] = {}
        parts: list[ConePart] = []
        for source, (_, _, minimum, maximum) in enumerate(geometries):
            width = maximum - minimum + 1
            key = (minimum, width)
            if key not in metadata_cache:
                metadata_cache[key] = build_target_groups(support, minimum, width)
            codes = source_codes[source]
            parts.append(ConePart(codes, width, metadata_cache[key]))
        self.parts = tuple(parts)

        # All matvecs are serial in ARPACK, so one large reusable array suffices.
        maximum_samples = max(len(part.source_codes) for part in self.parts)
        self.workspace = np.empty(maximum_samples, dtype=np.complex128)

    @property
    def workspace_mib(self) -> float:
        return self.workspace.nbytes / 2.0**20

    @property
    def source_map_mib(self) -> float:
        return sum(part.source_codes.nbytes for part in self.parts) / 2.0**20

    def operator(self, momentum: float) -> spla.LinearOperator:
        return MomentumOperator(self, momentum).operator


class MomentumOperator:
    """One momentum member of a :class:`MatrixFreeFamily`."""

    def __init__(self, family: MatrixFreeFamily, momentum: float) -> None:
        self.family = family
        self.momentum = momentum
        self.forward_calls = 0
        self.adjoint_calls = 0
        self.started = time.perf_counter()
        self.phases = tuple(
            tuple(
                np.exp(1j * momentum * group.displacements)
                for group in part.target_groups
            )
            for part in family.parts
        )
        self.operator = spla.LinearOperator(
            (family.dimension, family.dimension),
            matvec=self.matvec,
            rmatvec=self.rmatvec,
            dtype=np.complex128,
        )

    def _report(self, adjoint: bool) -> None:
        if not self.family.progress:
            return
        calls = self.adjoint_calls if adjoint else self.forward_calls
        if calls % 10 == 0:
            label = "adjoint" if adjoint else "forward"
            print(
                f"  {label} matvec {calls}; "
                f"{time.perf_counter() - self.started:.1f} s",
                flush=True,
            )

    def _gather(
        self, values: np.ndarray, codes: np.ndarray, output: np.ndarray
    ) -> None:
        """Chunked gather avoids a second cone-sized temporary array."""
        chunk_size = self.family.chunk_size
        for start in range(0, len(codes), chunk_size):
            stop = min(start + chunk_size, len(codes))
            np.take(values, codes[start:stop], out=output[start:stop])

    def matvec(self, vector: np.ndarray) -> np.ndarray:
        """Apply K(k) using source evaluation and target-window marginals."""
        family = self.family
        vector = np.asarray(vector, dtype=np.complex128).reshape(-1)
        result = np.zeros(family.dimension, dtype=np.complex128)
        transform_size = 1 << family.support

        for source, (part, phase_groups) in enumerate(zip(family.parts, self.phases)):
            source_values = np.zeros(transform_size, dtype=np.complex128)
            column_start = source * family.words_per_sublattice
            source_values[1::2] = vector[
                column_start : column_start + family.words_per_sublattice
            ]
            fwht_inplace(source_values)

            sample_count = len(part.source_codes)
            evaluated = family.workspace[:sample_count]
            self._gather(source_values, part.source_codes, evaluated)

            for window_left, (group, phases) in enumerate(
                zip(part.target_groups, phase_groups)
            ):
                high = 1 << (part.width - window_left - family.support)
                low = 1 << window_left
                marginal = evaluated.reshape(high, transform_size, low).sum(
                    axis=(0, 2)
                )
                fwht_inplace(marginal)
                marginal /= sample_count
                np.add.at(result, group.rows, phases * marginal[group.masks])

        self.forward_calls += 1
        self._report(adjoint=False)
        return result

    def rmatvec(self, vector: np.ndarray) -> np.ndarray:
        """Apply K(k)^dagger by reversing the windowed transform."""
        family = self.family
        vector = np.asarray(vector, dtype=np.complex128).reshape(-1)
        result = np.zeros(family.dimension, dtype=np.complex128)
        transform_size = 1 << family.support

        for source, (part, phase_groups) in enumerate(zip(family.parts, self.phases)):
            sample_count = len(part.source_codes)
            evaluated = family.workspace[:sample_count]
            evaluated.fill(0.0)

            for window_left, (group, phases) in enumerate(
                zip(part.target_groups, phase_groups)
            ):
                coefficients = np.zeros(transform_size, dtype=np.complex128)
                coefficients[group.masks] = np.conj(phases) * vector[group.rows]
                fwht_inplace(coefficients)

                high = 1 << (part.width - window_left - family.support)
                low = 1 << window_left
                evaluated.reshape(high, transform_size, low)[:] += coefficients[
                    None, :, None
                ]

            # np.bincount may promote all indices at once.  Chunking bounds that
            # hidden temporary as well as the two weighted reductions.
            aggregated = np.zeros(transform_size, dtype=np.complex128)
            for start in range(0, sample_count, family.chunk_size):
                stop = min(start + family.chunk_size, sample_count)
                codes = part.source_codes[start:stop]
                values = evaluated[start:stop]
                aggregated.real += np.bincount(
                    codes, weights=values.real, minlength=transform_size
                )
                aggregated.imag += np.bincount(
                    codes, weights=values.imag, minlength=transform_size
                )
            fwht_inplace(aggregated)

            column_start = source * family.words_per_sublattice
            result[
                column_start : column_start + family.words_per_sublattice
            ] = aggregated[1::2] / sample_count

        self.adjoint_calls += 1
        self._report(adjoint=True)
        return result


@dataclass
class Eigenpair:
    value: complex
    vector: np.ndarray


def dominant_eigenpair(
    action: spla.LinearOperator,
    *,
    ncv: int,
    tolerance: float,
    maxiter: int,
    seed: int,
    initial: np.ndarray | None = None,
) -> Eigenpair:
    """Largest-modulus eigenpair of a matrix-free action."""
    dimension = action.shape[0]
    rng = np.random.default_rng(seed)
    if initial is None:
        vector0 = rng.standard_normal(dimension) + 1j * rng.standard_normal(dimension)
    else:
        vector0 = np.asarray(initial, dtype=np.complex128).copy()
    vector0 /= np.linalg.norm(vector0)
    values, vectors = spla.eigs(
        action,
        k=1,
        which="LM",
        v0=vector0,
        ncv=min(ncv, dimension),
        tol=tolerance,
        maxiter=maxiter,
    )
    value = complex(values[0])
    vector = np.asarray(vectors[:, 0], dtype=np.complex128)
    vector /= np.linalg.norm(vector)
    return Eigenpair(value, vector)


def momentum_grid(coarse_step_pi: float, small_step: float) -> np.ndarray:
    coarse = np.arange(0.0, 1.0 + 0.5 * coarse_step_pi, coarse_step_pi)
    coarse = np.append(coarse[coarse < 1.0], 1.0)
    fine = np.asarray([0.0])
    if small_step > 0.0:
        fine = small_step * np.arange(4)
    return np.unique(np.round(np.concatenate((math.pi * coarse, fine)), 14))


def phase_fix(vector: np.ndarray) -> np.ndarray:
    result = np.asarray(vector, dtype=np.complex128).copy()
    result /= np.linalg.norm(result)
    pivot = int(np.argmax(np.abs(result)))
    result *= np.exp(-1j * np.angle(result[pivot]))
    if result[pivot].real < 0.0:
        result *= -1.0
    return result


def scan_name(args: argparse.Namespace) -> str:
    return f"rp_z_r{args.r}.npy"


def mode_name(args: argparse.Namespace) -> str:
    return f"rp_z_k0_vectors_r{args.r}.npy"


def run(args: argparse.Namespace) -> tuple[Path, Path | None]:
    gate = parse_gate(GATE_HEX)
    print(f"precomputing matrix-free Z-sector family at r={args.r}", flush=True)
    started = time.perf_counter()
    family = MatrixFreeFamily(
        gate,
        args.r,
        chunk_size=args.chunk_size,
        progress=args.progress,
    )
    print(
        f"dimension={family.dimension}; setup={time.perf_counter() - started:.2f} s; "
        f"source maps={family.source_map_mib:.1f} MiB; "
        f"workspace={family.workspace_mib:.1f} MiB",
        flush=True,
    )

    if args.small_k_only:
        momenta = args.small_dk * np.arange(4)
    else:
        momenta = momentum_grid(args.dk_pi, args.small_dk)
    scan = np.empty((len(momenta), 2), dtype=np.complex128)
    previous: np.ndarray | None = None
    right_zero: Eigenpair
    operator_zero: spla.LinearOperator

    for index, momentum in enumerate(momenta):
        operator = family.operator(float(momentum))
        result = dominant_eigenpair(
            operator,
            ncv=args.ncv,
            tolerance=args.tol,
            maxiter=args.maxiter,
            seed=args.seed,
            initial=previous,
        )
        previous = result.vector
        if index == 0 and args.save_mode:
            right_zero = result
            operator_zero = operator
        scan[index] = (momentum, result.value)
        print(
            f"k/pi={momentum / math.pi:.6f}: lambda={result.value.real:+.10f}"
            f"{result.value.imag:+.10f}i; |lambda|={abs(result.value):.10f}",
            flush=True,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    spectrum_path = args.output_dir / scan_name(args)
    np.save(spectrum_path, scan, allow_pickle=False)
    print(f"wrote {spectrum_path}")

    mode_path: Path | None = None
    if args.save_mode:
        right = phase_fix(right_zero.vector)
        left_result = dominant_eigenpair(
            operator_zero.H,
            ncv=args.ncv,
            tolerance=args.tol,
            maxiter=args.maxiter,
            seed=args.seed + 1,
        )
        left = phase_fix(left_result.vector)
        overlap = np.vdot(left, right)
        left /= np.conj(overlap)

        mode = np.column_stack((right, left))
        mode_path = args.output_dir / mode_name(args)
        np.save(mode_path, mode, allow_pickle=False)
        print(f"wrote {mode_path}")
    return spectrum_path, mode_path


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--r", type=int, default=13)
    result.add_argument("--dk-pi", type=float, default=1.0)
    result.add_argument("--small-dk", type=float, default=0.04)
    result.add_argument("--small-k-only", action="store_true")
    result.add_argument("--ncv", type=int, default=20)
    result.add_argument("--tol", type=float, default=1.0e-10)
    result.add_argument("--maxiter", type=int, default=20000)
    result.add_argument("--seed", type=int, default=2026080102)
    result.add_argument("--progress", action="store_true")
    result.add_argument("--save-mode", action="store_true")
    result.add_argument(
        "--chunk-size",
        type=int,
        default=1 << 20,
        help="maximum cone entries handled by temporary gather/reduction chunks",
    )
    result.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parents[2] / "data_submit" / "qca"
    )
    return result


if __name__ == "__main__":
    run(parser().parse_args())
