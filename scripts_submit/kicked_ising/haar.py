"""Orthonormal dihedral-orbit basis for complex sector-Haar states."""
import numpy as np

def orbit_map(L):
    n = 1 << L
    mask = n - 1
    x = np.arange(n, dtype=np.uint32)
    rep = x.copy()
    for reflected in (False, True):
        z = x.copy() if not reflected else np.zeros(n, dtype=np.uint32)
        if reflected:
            for k in range(L):
                z |= ((x >> k) & 1) << (L - 1 - k)
        for _ in range(L):
            np.minimum(rep, z, out=rep)
            z = ((z << 1) & mask) | (z >> (L - 1))
    _, inv, counts = np.unique(rep, return_inverse=True, return_counts=True)
    return inv.astype(np.uint32), counts
