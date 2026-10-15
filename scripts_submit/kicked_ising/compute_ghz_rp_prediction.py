"""Parameter-free leading-RP Bures curves for the Fig. 3 GHZ states."""

from __future__ import annotations


import numpy as np

if __package__:
    from .align_prethermal_rp_frame import rotate_x_packed
else:
    from align_prethermal_rp_frame import rotate_x_packed



def theta_values(text):
    return [float(item) for item in text.split(",")]


def zi_indices_and_parity(r):
    indices = np.asarray([2], dtype=np.int64)
    parity = np.asarray([-1.0])
    for _ in range(r - 1):
        indices = np.concatenate((4 * indices + 2, 4 * indices + 3))
        parity = np.concatenate((-parity, parity))
    return indices, parity


def ghz_local_overlap(right, r, theta):
    indices, parity = zi_indices_and_parity(r)
    c2 = np.cos(theta * np.pi / 2) ** 2
    s2 = np.sin(theta * np.pi / 2) ** 2
    expectation = c2 + s2 * parity
    return np.vdot(expectation, right[indices])


def physical_ghz_overlaps(right, r, thetas, tau, hx):
    """GHZ overlaps for U=Ux Uz, from archived backend U_alt=Uz Ux vectors.

    Accept full or packed storage. Never modify the archived eigenvectors:
    repeating a derived-data run must apply the frame transformation once.
    """
    active = 3 * 4 ** (r - 1)
    physical = np.array(right[:active], dtype=np.complex128, copy=True)
    rotate_x_packed(physical, r, tau * hx, inplace=True)
    return np.asarray([ghz_local_overlap(physical, r, theta) for theta in thetas])


def varrho_hs_norm(left, r, ell):
    norm_squared = 0.0
    for support in range(1, ell + 1):
        suffix_size = 4 ** (r - support)
        prefixes = np.arange(3 * 4 ** (support - 1), dtype=np.int64)
        indices = prefixes * suffix_size + suffix_size - 1
        values = left[indices]
        norm_squared += np.vdot(values, values).real
    return float(np.sqrt(norm_squared / (2 ** ell)))
