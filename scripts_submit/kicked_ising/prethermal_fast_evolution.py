"""Optional cache-blocked Floquet evolution; independent of the frozen driver.

Canonical mode returns the ordinary computational-basis state after each step.
Rotating mode omits the final transpose and records a translation by L/2 on
every step.  Call canonical_state() before using basis-sensitive observables.
For the one-site translation-invariant initial family, local reduced density
matrices are unchanged by this known frame translation.
"""

from __future__ import annotations


import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def diagonal_phases(L, tau, hz, J):
    n = 1 << L
    mask = n - 1
    result = np.empty(n, dtype=np.complex128)
    for index in prange(n):
        signed_index = np.int64(index)
        rotated = ((signed_index << 1) & mask) | (signed_index >> (L - 1))
        different, count, walls, ones = signed_index ^ rotated, signed_index, 0, 0
        while different:
            different &= different - 1
            walls += 1
        while count:
            count &= count - 1
            ones += 1
        angle = tau * (J * (L - 2 * walls) + hz * (L - 2 * ones))
        result[index] = complex(np.cos(angle), np.sin(angle))
    return result


@njit(inline="always")
def _rx_block(state, start, bits, cosine, sine):
    width = 1 << bits
    for bit in range(bits):
        stride = 1 << bit
        for group in range(0, width, 2 * stride):
            for offset in range(stride):
                i0 = start + group + offset
                i1 = i0 + stride
                a, b = state[i0], state[i1]
                state[i0] = complex(cosine * a.real - sine * b.imag,
                                    cosine * a.imag + sine * b.real)
                state[i1] = complex(cosine * b.real - sine * a.imag,
                                    cosine * b.imag + sine * a.real)


@njit(parallel=True, cache=False)
def diagonal_and_low_rx(state, phases, bits, cosine, sine):
    width = 1 << bits
    for block in prange(state.size // width):
        start = block * width
        for offset in range(width):
            state[start + offset] *= phases[start + offset]
        _rx_block(state, start, bits, cosine, sine)


@njit(parallel=True, cache=False)
def low_rx(state, bits, cosine, sine):
    width = 1 << bits
    for block in prange(state.size // width):
        _rx_block(state, block * width, bits, cosine, sine)


@njit(parallel=True, cache=False)
def transpose_tiled(source, target, side, tile=32):
    tiles = (side + tile - 1) // tile
    for block in prange(tiles * tiles):
        first_row = (block // tiles) * tile
        first_col = (block % tiles) * tile
        for row in range(first_row, min(side, first_row + tile)):
            for col in range(first_col, min(side, first_col + tile)):
                target[col * side + row] = source[row * side + col]


@njit(parallel=True, cache=False)
def transpose_inplace(state, side, tile=32):
    tiles = (side + tile - 1) // tile
    for block in prange(tiles * tiles):
        tile_row, tile_col = block // tiles, block % tiles
        if tile_col >= tile_row:
            first_row, first_col = tile_row * tile, tile_col * tile
            for row in range(first_row, min(side, first_row + tile)):
                for col in range(max(first_col, row + 1), min(side, first_col + tile)):
                    a, b = row * side + col, col * side + row
                    value = state[a]
                    state[a] = state[b]
                    state[b] = value


class FloquetEvolution:
    """Two cache-sized gate transforms separated by a blocked transpose."""

    def __init__(self, state, L, tau=0.45, hx=0.9, hz=0.8, J=1.0,
                 rotating_frame=False, tile=32):
        self.state = np.ascontiguousarray(state)
        self.workspace = np.empty_like(self.state)
        self.L, self.half, self.side = L, L // 2, 1 << (L // 2)
        self.cosine, self.sine = np.cos(tau * hx), np.sin(tau * hx)
        self.phases = diagonal_phases(L, tau, hz, J)
        self.rotating_frame, self.tile, self.frame_parity = rotating_frame, tile, 0
        self.steps = 0

    def step(self):
        diagonal_and_low_rx(self.state, self.phases, self.half,
                            self.cosine, self.sine)
        transpose_tiled(self.state, self.workspace, self.side, self.tile)
        low_rx(self.workspace, self.half, self.cosine, self.sine)
        if self.rotating_frame:
            self.state, self.workspace = self.workspace, self.state
            self.frame_parity ^= 1
        else:
            transpose_tiled(self.workspace, self.state, self.side, self.tile)
        self.steps += 1
        return self.state

    def canonical_state(self, copy=True):
        if self.frame_parity:
            return self.state.reshape(self.side, self.side).T.copy().reshape(-1)
        return self.state.copy() if copy else self.state
