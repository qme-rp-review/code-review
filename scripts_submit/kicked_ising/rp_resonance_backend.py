"""Matrix-free RP transfer operator for the kicked Ising chain.

The active operator space has dimension ``3 * 4**(r - 1)``.  Krylov vectors
never contain the redundant sector whose first Pauli digit is the identity,
and a matrix-vector product uses only one ``4**r`` output and one
``4**(r-1)`` workspace.  The implementation is the compressed contraction used
for the original Fig. 3 calculation, with an explicit Ising coupling ``J``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy.sparse.linalg import LinearOperator, eigs


@njit(parallel=True, cache=False)
def _rotate_digit_pair(x, stride, a, b, c, s):
    npairs = x.size // 4
    period = 4 * stride
    for pair in prange(npairs):
        block = pair // stride
        offset = pair - block * stride
        ia = block * period + a * stride + offset
        ib = block * period + b * stride + offset
        va = x[ia]
        vb = x[ib]
        x[ia] = c * va - s * vb
        x[ib] = s * va + c * vb


@njit(parallel=True, cache=False)
def _apply_zz_bond(x, stride, c, s):
    ngroups = x.size // 16
    period = 16 * stride
    for item in prange(ngroups):
        block = item // stride
        offset = item - block * stride
        base = block * period + offset

        ia = base + 8 * stride
        ib = base + 13 * stride
        a = x[ia]
        b = x[ib]
        x[ia] = c * a - s * b
        x[ib] = s * a + c * b

        ia = base + 2 * stride
        ib = base + 7 * stride
        a = x[ia]
        b = x[ib]
        x[ia] = c * a - s * b
        x[ib] = s * a + c * b

        ia = base + 12 * stride
        ib = base + 9 * stride
        a = x[ia]
        b = x[ib]
        x[ia] = c * a - s * b
        x[ib] = s * a + c * b

        ia = base + 3 * stride
        ib = base + 6 * stride
        a = x[ia]
        b = x[ib]
        x[ia] = c * a - s * b
        x[ib] = s * a + c * b


@njit(parallel=True, cache=False)
def _scale_left_boundary(x, c):
    quarter = x.size // 4
    for i in prange(2 * quarter):
        x[i] *= c


@njit(parallel=True, cache=False)
def _scale_right_boundary(x, c):
    for i in prange(x.size):
        if (i & 3) < 2:
            x[i] *= c


@njit(parallel=True, cache=False)
def _contract_plus_packed(x, small, s):
    rest_size = small.size // 4
    for rest in prange(rest_size):
        small[rest] = -s * x[(2 * 4 + 1) * rest_size + rest]
        small[rest_size + rest] = s * x[(2 * 4) * rest_size + rest]
        small[2 * rest_size + rest] = 0
        small[3 * rest_size + rest] = 0


@njit(parallel=True, cache=False)
def _add_expand_plus(out, small, coeff, c, s):
    prefixes = small.size // 4
    for prefix in prange(prefixes):
        si = 4 * prefix
        oi = 16 * prefix
        y0 = small[si]
        y1 = small[si + 1]
        y2 = small[si + 2]
        y3 = small[si + 3]
        out[oi + 3] += coeff * c * y0
        out[oi + 6] += coeff * s * y0
        out[oi + 2] -= coeff * s * y1
        out[oi + 7] += coeff * c * y1
        out[oi + 11] += coeff * y2
        out[oi + 15] += coeff * y3


@njit(parallel=True, cache=False)
def _contract_minus_packed(x, small, r, c, s):
    prefixes = small.size // 4
    first_stride = 1 if r <= 2 else 4 ** (r - 3)
    for prefix in prange(prefixes):
        yi = 4 * prefix
        xi = 16 * prefix
        if r > 2 and (prefix // first_stride) == 3:
            small[yi] = 0
            small[yi + 1] = 0
            small[yi + 2] = 0
            small[yi + 3] = 0
        else:
            small[yi] = c * x[xi + 3] - s * x[xi + 6]
            small[yi + 1] = s * x[xi + 2] + c * x[xi + 7]
            small[yi + 2] = x[xi + 11]
            small[yi + 3] = 0 if r == 2 else x[xi + 15]


@njit(parallel=True, cache=False)
def _add_expand_minus_masked(out, small, coeff, s):
    rest_size = small.size // 4
    for rest in prange(rest_size):
        y0 = small[rest]
        y1 = small[rest_size + rest]
        out[(2 * 4 + 1) * rest_size + rest] += coeff * s * y0
        out[(2 * 4) * rest_size + rest] -= coeff * s * y1


@njit(parallel=True, cache=False)
def _contract_rplus_adjoint(x, small, c, s):
    prefixes = small.size // 4
    for prefix in prange(prefixes):
        si = 4 * prefix
        xi = 16 * prefix
        small[si] = c * x[xi + 3] + s * x[xi + 6]
        small[si + 1] = -s * x[xi + 2] + c * x[xi + 7]
        small[si + 2] = x[xi + 11]
        small[si + 3] = x[xi + 15]


@njit(parallel=True, cache=False)
def _add_lplus_adjoint_masked(out, small, coeff, s):
    rest_size = out.size // 16
    for rest in prange(rest_size):
        y0 = small[rest]
        y1 = small[rest_size + rest]
        out[(2 * 4 + 1) * rest_size + rest] -= coeff * s * y0
        out[(2 * 4) * rest_size + rest] += coeff * s * y1


@njit(parallel=True, cache=False)
def _contract_rminus_adjoint_masked(x, small, s):
    rest_size = small.size // 4
    for rest in prange(rest_size):
        small[rest] = s * x[(2 * 4 + 1) * rest_size + rest]
        small[rest_size + rest] = -s * x[(2 * 4) * rest_size + rest]
        small[2 * rest_size + rest] = 0
        small[3 * rest_size + rest] = 0


@njit(parallel=True, cache=False)
def _add_lminus_adjoint_masked(out, small, r, coeff, c, s):
    prefixes = out.size // 16
    first_stride = 1 if r <= 2 else 4 ** (r - 3)
    for prefix in prange(prefixes):
        if r > 2 and (prefix // first_stride) == 3:
            continue
        yi = 4 * prefix
        oi = 16 * prefix
        y0 = small[yi]
        y1 = small[yi + 1]
        y2 = small[yi + 2]
        y3 = small[yi + 3]
        out[oi + 3] += coeff * c * y0
        out[oi + 6] -= coeff * s * y0
        out[oi + 2] += coeff * s * y1
        out[oi + 7] += coeff * c * y1
        out[oi + 11] += coeff * y2
        if r > 2:
            out[oi + 15] += coeff * y3


class RPTransferOperator:
    """Exact compressed transfer operator in a fixed momentum sector."""

    def __init__(self, r, tau=0.60, hx=1.10, hz=0.70, J=1.0, k=0.0,
                 dtype=np.complex64):
        self.r = int(r)
        self.tau = float(tau)
        self.hx = float(hx)
        self.hz = float(hz)
        self.J = float(J)
        self.dtype = np.dtype(dtype)
        self.full_dimension = 4 ** self.r
        self.active_dimension = 3 * 4 ** (self.r - 1)
        real_type = np.float32 if self.dtype == np.dtype(np.complex64) else np.float64
        self.czz = real_type(np.cos(2 * self.tau * self.J))
        self.szz = real_type(np.sin(2 * self.tau * self.J))
        self.cz = real_type(np.cos(2 * self.tau * self.hz))
        self.sz = real_type(np.sin(2 * self.tau * self.hz))
        self.cx = real_type(np.cos(2 * self.tau * self.hx))
        self.sx = real_type(np.sin(2 * self.tau * self.hx))
        self._small = np.empty(self.full_dimension // 4, dtype=self.dtype)
        self.set_k(k)

    def set_k(self, k):
        self.k = float(k)
        phase = np.exp(1j * self.k)
        if self.dtype.kind == "f":
            self.phase_plus = self.dtype.type(phase.real)
            self.phase_minus = self.dtype.type(phase.real)
        else:
            self.phase_plus = self.dtype.type(phase)
            self.phase_minus = self.dtype.type(np.conjugate(phase))

    def _internal_zz(self, x, ndim, adjoint=False):
        sine = -self.szz if adjoint else self.szz
        axes = range(ndim - 2, -1, -1) if adjoint else range(ndim - 1)
        for axis in axes:
            _apply_zz_bond(x, 4 ** (ndim - axis - 2), self.czz, sine)

    def _onsite(self, x, ndim, adjoint=False):
        axes = range(ndim - 1, -1, -1) if adjoint else range(ndim)
        for axis in axes:
            stride = 4 ** (ndim - axis - 1)
            if adjoint:
                _rotate_digit_pair(x, stride, 1, 2, self.cx, -self.sx)
                _rotate_digit_pair(x, stride, 0, 1, self.cz, -self.sz)
            else:
                _rotate_digit_pair(x, stride, 0, 1, self.cz, self.sz)
                _rotate_digit_pair(x, stride, 1, 2, self.cx, self.sx)

    def matvec(self, vector):
        packed = np.asarray(vector, dtype=self.dtype).reshape(-1)
        out = np.zeros(self.full_dimension, dtype=self.dtype)
        out[:self.active_dimension] = packed
        _scale_left_boundary(out, self.czz)
        self._internal_zz(out, self.r)
        _scale_right_boundary(out, self.czz)
        _contract_plus_packed(packed, self._small, self.szz)
        self._internal_zz(self._small, self.r - 1)
        _add_expand_plus(out, self._small, self.phase_plus, self.czz, self.szz)
        _contract_minus_packed(packed, self._small, self.r, self.czz, self.szz)
        self._internal_zz(self._small, self.r - 1)
        _add_expand_minus_masked(out, self._small, self.phase_minus, self.szz)
        self._onsite(out, self.r)
        return np.ascontiguousarray(out[:self.active_dimension])

    def rmatvec(self, vector):
        packed = np.asarray(vector, dtype=self.dtype).reshape(-1)
        u = np.zeros(self.full_dimension, dtype=self.dtype)
        u[:self.active_dimension] = packed
        self._onsite(u, self.r, adjoint=True)
        out = u.copy()
        _scale_right_boundary(out, self.czz)
        self._internal_zz(out, self.r, adjoint=True)
        _scale_left_boundary(out, self.czz)
        _contract_rplus_adjoint(u, self._small, self.czz, self.szz)
        self._internal_zz(self._small, self.r - 1, adjoint=True)
        _add_lplus_adjoint_masked(out, self._small, self.phase_minus, self.szz)
        _contract_rminus_adjoint_masked(u, self._small, self.szz)
        self._internal_zz(self._small, self.r - 1, adjoint=True)
        _add_lminus_adjoint_masked(
            out, self._small, self.r, self.phase_plus, self.czz, self.szz
        )
        return np.ascontiguousarray(out[:self.active_dimension])


@dataclass
class Eigenpair:
    value: complex
    vector: np.ndarray


def dominant_eigenpair(backend, adjoint=False, tolerance=1e-7, maxiter=2000,
                       ncv=16, seed=0, initial_vector=None, progress_every=20):
    rng = np.random.default_rng(seed)
    if initial_vector is None:
        v0 = rng.standard_normal(backend.active_dimension)
        if backend.dtype.kind == "c":
            v0 = v0 + 1j * rng.standard_normal(backend.active_dimension)
        v0 = np.asarray(v0, dtype=backend.dtype)
    else:
        v0 = np.asarray(initial_vector, dtype=backend.dtype).reshape(-1).copy()
    v0 /= np.linalg.norm(v0)
    action = backend.rmatvec if adjoint else backend.matvec
    calls = 0

    def matvec(vector):
        nonlocal calls
        result = action(vector)
        calls += 1
        if progress_every and calls % progress_every == 0:
            print(f"matvec {calls}", flush=True)
        return result

    operator = LinearOperator(
        (backend.active_dimension, backend.active_dimension),
        matvec=matvec,
        dtype=backend.dtype,
    )
    values, vectors = eigs(
        operator, k=1, which="LM", v0=v0, tol=tolerance,
        maxiter=maxiter, ncv=min(ncv, backend.active_dimension - 1)
    )
    raw_vector = vectors[:, 0]
    if backend.dtype.kind == "f":
        raw_vector = np.real(raw_vector)
    vector = np.asarray(raw_vector, dtype=backend.dtype)
    vector /= np.linalg.norm(vector)
    return Eigenpair(complex(values[0]), vector)


def biorthonormalize(left, right):
    left = np.asarray(left).copy()
    right = np.asarray(right).copy()
    overlap = np.vdot(left, right)
    if left.dtype.kind == "f" and overlap < 0:
        left *= -1
        overlap = -overlap
    root = np.sqrt(overlap)
    left /= np.conjugate(root)
    right /= root
    return left, right
