"""Exact Bures-distance trajectories for the Fig. 3 GHZ states."""

from __future__ import annotations


import numpy as np
from numba import njit, prange




def slug(value):
    return f"{value:.12g}".replace("-", "m").replace(".", "p")


def theta_values(text):
    return [float(item) for item in text.split(",")]


def output_path(output_dir, theta, L, ell, subsystem_start, t_max,
                tau, hx, hz, J):
    return output_dir / (
        f"bures_ghz_theta{slug(theta)}pi_L{L}_ell{ell}_sub{subsystem_start}_"
        f"t{t_max}_tau{slug(tau)}_hx{slug(hx)}_hz{slug(hz)}_J{slug(J)}.npy"
    )


@njit(parallel=True, cache=False)
def apply_one_site(state, stride, gate):
    for pair in prange(state.size // 2):
        block = pair // stride
        offset = pair - block * stride
        i0 = block * (2 * stride) + offset
        i1 = i0 + stride
        a = state[i0]
        b = state[i1]
        state[i0] = gate[0, 0] * a + gate[0, 1] * b
        state[i1] = gate[1, 0] * a + gate[1, 1] * b


@njit(parallel=True, cache=False)
def apply_periodic_zz(state, L, phases):
    mask = (1 << L) - 1
    for index in prange(state.size):
        rotated = ((index << 1) & mask) | (index >> (L - 1))
        different = index ^ rotated
        walls = 0
        while different:
            different &= different - 1
            walls += 1
        state[index] *= phases[walls]


@njit(parallel=True, cache=False)
def reduced_density(state, L, start, ell):
    subsystem_dim = 1 << ell
    right_bits = L - start - ell
    right_mask = (1 << right_bits) - 1
    environment_dim = state.size // subsystem_dim
    rho = np.empty((subsystem_dim, subsystem_dim), dtype=np.complex128)
    for pair in prange(subsystem_dim * subsystem_dim):
        a = pair // subsystem_dim
        b = pair - a * subsystem_dim
        value = 0.0 + 0.0j
        for environment in range(environment_dim):
            right = environment & right_mask
            left = environment >> right_bits
            common = left << (ell + right_bits)
            ia = common | (a << right_bits) | right
            ib = common | (b << right_bits) | right
            value += state[ia] * np.conjugate(state[ib])
        rho[a, b] = value
    return rho


def one_site_gate(tau, hx, hz, dtype):
    cx = np.cos(tau * hx)
    sx = np.sin(tau * hx)
    cz = np.cos(tau * hz)
    sz = np.sin(tau * hz)
    uz0 = cz + 1j * sz
    uz1 = cz - 1j * sz
    return np.asarray(
        [[cx * uz0, 1j * sx * uz1],
         [1j * sx * uz0, cx * uz1]],
        dtype=dtype,
    )


def zz_phases(L, tau, J, dtype):
    walls = np.arange(L + 1, dtype=np.float64)
    return np.exp(1j * tau * J * (L - 2 * walls)).astype(dtype)


def ghz_state(L, theta, dtype):
    state = np.zeros(1 << L, dtype=dtype)
    state[0] = np.cos(theta * np.pi / 2)
    state[-1] = np.sin(theta * np.pi / 2)
    return state


def bures_distance(state, L, ell, subsystem_start):
    rho = reduced_density(state, L, subsystem_start, ell)
    rho = 0.5 * (rho + rho.conjugate().T)
    rho /= np.trace(rho).real
    eigenvalues = np.clip(np.linalg.eigvalsh(rho), 0.0, None)
    eigenvalues /= eigenvalues.sum()
    root_fidelity = np.sqrt(eigenvalues).sum() / np.sqrt(1 << ell)
    return float(np.sqrt(max(0.0, 2.0 - 2.0 * root_fidelity)))


def evolve(state, L, gate, phases):
    apply_periodic_zz(state, L, phases)
    for site in range(L):
        apply_one_site(state, 1 << (L - 1 - site), gate)


def simulate(theta, L, ell, subsystem_start, t_max, tau, hx, hz, J, dtype):
    state = ghz_state(L, theta, dtype)
    gate = one_site_gate(tau, hx, hz, dtype)
    phases = zz_phases(L, tau, J, dtype)
    data = np.empty((t_max + 1, 2), dtype=np.float64)
    data[:, 0] = np.arange(t_max + 1)
    for t in range(t_max + 1):
        data[t, 1] = bures_distance(state, L, ell, subsystem_start)
        print(f"theta={theta:g}pi t={t} D={data[t, 1]:.9e}", flush=True)
        if t < t_max:
            evolve(state, L, gate, phases)
    return data
