#!/usr/bin/env python3
"""Recalculate every data point used by figures_submit/free_fermion.pdf.

Only NumPy is required. This is the thermodynamic-limit covariance calculation
for the four XY ground states in the Supplemental Material, not a finite-chain
approximation. The momentum integral uses the published 16,384-point grid.

The Fourier convention is
Gamma[i,j] = integral dq/(2*pi) exp(i*q*(i-j)) G(q).
All entropies use natural logarithms and are saved without division by ell.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


TAU, HX, J, ELL, NQ = 0.6, 1.1, 1.0, 128, 16384
PARAMS = ((10.0, -0.5), (-3.0, 1.5), (-1.0, -1.2), (1.0, 1.5))
TIMES = np.r_[np.arange(0, 257, 2), 384, 512, 1024]
PREFIX = "KIM_free_fermion_QME_"
COLUMNS = (
    "t", "relative_entropy", "entropy_deficit",
    "quasiparticle_entropy_deficit", "subsystem_entropy",
)


def label(gamma: float, h: float) -> str:
    return f"gamma{gamma:g}_h{h:g}".replace(".", "p")


def binary_entropy(n: np.ndarray) -> np.ndarray:
    """s(n) with the continuous convention 0 log 0 = 0."""
    n = np.clip(n, 0.0, 1.0)
    result = np.zeros_like(n)
    interior = (n > 0) & (n < 1)
    x = n[interior]
    result[interior] = -x * np.log(x) - (1 - x) * np.log1p(-x)
    return result


def mode_data(q: np.ndarray, gamma: float, h: float):
    """R(q), XY covariance, and the spectral terms in G(q,t)."""
    cx, sx = np.cos(2 * TAU * HX), np.sin(2 * TAU * HX)
    cj, sj = np.cos(2 * TAU * J), np.sin(2 * TAU * J)
    eps = np.arccos(np.clip(cx * cj + sx * sj * np.cos(q), -1, 1))
    rz = np.zeros((len(q), 2, 2), dtype=complex)
    rz[:, 0, 0] = rz[:, 1, 1] = cj
    rz[:, 0, 1] = -np.exp(-1j * q) * sj
    rz[:, 1, 0] = np.exp(1j * q) * sj
    r = np.array([[cx, sx], [-sx, cx]]) @ rz
    identity = np.eye(2)
    axis = (r - np.cos(eps)[:, None, None] * identity) / (
        1j * np.sin(eps)[:, None, None]
    )
    pp, pm = (identity + axis) / 2, (identity - axis) / 2
    norm = np.hypot(np.cos(q) - h, gamma * np.sin(q))
    f = (np.cos(q) - h - 1j * gamma * np.sin(q)) / norm
    g0 = np.zeros_like(r)
    g0[:, 0, 1], g0[:, 1, 0] = f, -f.conj()
    stationary = pp @ g0 @ pp + pm @ g0 @ pm
    oscillating = pp @ g0 @ pm, pm @ g0 @ pp
    n = ((1 + 1j * np.trace(pp @ g0, axis1=1, axis2=2)) / 2).real
    velocity = sx * sj * np.sin(q) / np.sin(eps)
    return eps, stationary, oscillating, n, velocity, r, g0


def covariance(symbol: np.ndarray, ell: int) -> np.ndarray:
    """Fourier-integrate the 2x2 symbol into the 2ell x 2ell covariance."""
    coefficients = np.fft.ifft(symbol, axis=0)
    sites = np.arange(ell)
    displacement = (sites[:, None] - sites[None, :]) % len(symbol)
    blocks = coefficients[displacement]
    gamma = blocks.transpose(0, 2, 1, 3).reshape(2 * ell, 2 * ell)
    return (gamma.real - gamma.real.T) / 2


def entropy(c: np.ndarray) -> float:
    """S(rho) = -Tr[C log C] for C = (I+i Gamma)/2."""
    eigenvalues = np.linalg.eigvalsh(c)
    eigenvalues = np.clip(eigenvalues, 0, 1)
    nonzero = eigenvalues > 0
    return float(-np.sum(eigenvalues[nonzero] * np.log(eigenvalues[nonzero])))


def calculate(
    gamma: float, h: float, *, ell: int = ELL,
    nq: int = NQ, times: np.ndarray = TIMES,
) -> tuple[np.ndarray, dict]:
    """Return [t, relative entropy, Delta S, Delta S_QP, S(t)] and metadata."""
    times = np.asarray(times)
    q = 2 * np.pi * np.arange(nq) / nq
    eps, stationary, oscillating, n, velocity = mode_data(q, gamma, h)[:5]
    identity = np.eye(2 * ell)
    ci = (identity + 1j * covariance(stationary, ell)) / 2
    si = entropy(ci)
    eigenvalues, vectors = np.linalg.eigh(ci)
    log_ci = (vectors * np.log(eigenvalues)) @ vectors.conj().T
    rows = []
    for t in times:
        phase = np.exp(2j * eps * t)[:, None, None]
        gt = stationary + phase * oscillating[0] + phase.conj() * oscillating[1]
        c = (identity + 1j * covariance(gt, ell)) / 2
        st = entropy(c)
        relative = -st - np.einsum("ij,ji->", c, log_ci).real
        quasiparticle = np.mean(
            np.maximum(ell - 2 * t * np.abs(velocity), 0) * binary_entropy(n)
        )
        rows.append([t, relative, si - st, quasiparticle, st])
    result = np.asarray(rows, dtype=float).reshape(-1, 5)
    return result, {
        "stationary_entropy": si,
    }


def regenerate(data_dir: Path, *, nq: int = NQ) -> list[Path]:
    """Recalculate all four published arrays into data_dir; return their paths."""
    data_dir = Path(data_dir).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "tau": TAU, "hx": HX, "hz": 0.0, "J": J, "ell": ELL, "nq": nq,
        "initial_state": "even-parity XY ground state; no onsite rotation",
        "H0": "-sum_j [(1+gamma)/2 Z_j Z_{j+1} +(1-gamma)/2 Y_j Y_{j+1} +h X_j]",
        "system_size": "thermodynamic limit",
        "columns": COLUMNS,
        "entropy_units": "natural logarithms, extensive (not divided by ell)",
        "states": {},
    }
    outputs = []
    for gamma, h in PARAMS:
        name = label(gamma, h)
        print(f"Free fermions: calculating {name} ({len(TIMES)} times)...", flush=True)
        data, info = calculate(gamma, h, nq=nq)
        path = data_dir / f"{PREFIX}{name}.npy"
        np.save(path, data, allow_pickle=False)
        outputs.append(path)
        metadata["states"][name] = {
            "gamma": gamma, "h": h, "data_file": path.name, **info,
        }
    (data_dir / f"{PREFIX}metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return outputs
