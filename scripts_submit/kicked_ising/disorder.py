"""Recalculate the disordered kicked-Ising data used in Fig. SM-5."""

from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from numba import get_num_threads, njit, set_num_threads
from scipy.sparse.linalg import LinearOperator, eigs

if __package__:
    from . import rp_resonance_backend as pauli
    from .compute_ghz_rp_prediction import zi_indices_and_parity
    from .prethermal_fast_evolution import diagonal_and_low_rx, low_rx, transpose_tiled
else:
    import rp_resonance_backend as pauli
    from compute_ghz_rp_prediction import zi_indices_and_parity
    from prethermal_fast_evolution import diagonal_and_low_rx, low_rx, transpose_tiled


DATA_FILENAME = "kicked_ising_disorder.npz"
L, R, ELL = 20, 8, 4
J, TAU, HX = 1.0, 0.65, 0.9
THETA_OVER_PI = np.array([0.2, 0.5, 0.7, 0.9])
T_MAX = 50


def longitudinal_field():
    """Generate the fixed disorder realization in physical site order."""
    draws = np.random.default_rng(1297).uniform(-1, 1, L)
    # Draw the four subsystem sites first, then alternate right and left.
    ordered = np.concatenate((draws[:ELL], draws[ELL::2], draws[ELL + 1::2][::-1]))
    return 0.8 + 0.2 * ordered


@njit(cache=False)
def _diagonal_phases(field):
    """Phases for periodic ZZ interactions and site-dependent Z fields."""
    sites = len(field)
    phases = np.empty(1 << sites, dtype=np.complex128)
    for index in range(len(phases)):
        previous_z = 1 - 2 * ((index >> (sites - 1)) & 1)
        energy = 0.0
        for site in range(sites):
            z = 1 - 2 * ((index >> site) & 1)
            energy += (J * previous_z + field[site]) * z
            previous_z = z
        phases[index] = np.exp(1j * TAU * energy)
    return phases


def _direct_trajectory(field, theta_rad, time):
    # Evolve the two product-state branches and retain their coherence when
    # forming each GHZ state's reduced density matrix.
    branches = np.zeros((2, 1 << L), dtype=np.complex128)
    branches[0, 0] = branches[1, -1] = 1
    workspace = np.empty_like(branches[0])
    phases = _diagonal_phases(field)
    half = L // 2
    side = 1 << half
    cosine, sine = np.cos(TAU * HX), np.sin(TAU * HX)
    weights_c = np.cos(theta_rad[:, None, None] / 2)
    weights_s = np.sin(theta_rad[:, None, None] / 2)
    subsystem_dimension = 1 << ELL
    distances = np.empty((len(time), len(theta_rad)))

    for t in time:
        if t:
            for branch in branches:
                diagonal_and_low_rx(branch, phases, half, cosine, sine)
                transpose_tiled(branch, workspace, side)
                low_rx(workspace, half, cosine, sine)
                transpose_tiled(workspace, branch, side)

        up, down = branches.reshape(2, -1, subsystem_dimension)
        up_conj, down_conj = up.conj(), down.conj()
        rho_up = up.T @ up_conj
        rho_down = down.T @ down_conj
        cross = up.T @ down_conj
        rho = (weights_c**2 * rho_up + weights_s**2 * rho_down
               + weights_c * weights_s * (cross + cross.conj().T))
        rho_eigenvalues = np.linalg.eigvalsh(rho)
        if rho_eigenvalues.min() < -1e-11 or np.max(abs(rho_eigenvalues.sum(axis=1) - 1)) > 1e-10:
            raise ArithmeticError("Invalid reduced density matrix")
        rho_eigenvalues[rho_eigenvalues < 1e-15] = 0
        rho_eigenvalues /= rho_eigenvalues.sum(axis=1, keepdims=True)
        root_fidelity = np.sqrt(rho_eigenvalues).sum(axis=1) / np.sqrt(subsystem_dimension)
        distances[t] = np.sqrt(np.maximum(0, 2 - 2 * root_fidelity))
    return distances


class RealSpaceTransfer:
    """Support-length projection on Pauli strings anchored at each site.

    With the first Pauli nonidentity, each translated string belongs to
    precisely one anchor for the ring and cutoff used here. The matrix acts
    on Schrödinger-picture Pauli coefficients, and its transpose acts on
    observables in the Heisenberg picture.
    """

    def __init__(self, field):
        self.active = 3 * 4 ** (R - 1)
        self.dimension = L * self.active
        self.cz, self.sz = np.cos(2 * TAU * field), np.sin(2 * TAU * field)
        self.cx, self.sx = np.cos(2 * TAU * HX), np.sin(2 * TAU * HX)
        self.czz, self.szz = np.cos(2 * TAU * J), np.sin(2 * TAU * J)

    def _onsite(self, block, anchor, heisenberg):
        for offset in range(R):
            stride = 4 ** (R - offset - 1)
            site = (anchor + offset) % L
            if heisenberg:
                pauli._rotate_digit_pair(block, stride, 1, 2, self.cx, self.sx)
                pauli._rotate_digit_pair(block, stride, 0, 1, self.cz[site], self.sz[site])
            else:
                pauli._rotate_digit_pair(block, stride, 0, 1, self.cz[site], -self.sz[site])
                pauli._rotate_digit_pair(block, stride, 1, 2, self.cx, -self.sx)

    def step(self, vector, heisenberg=False):
        c, s = self.czz, self.szz if heisenberg else -self.szz
        work = np.zeros((L, 4**R))
        work[:, :self.active] = vector.reshape(L, self.active)
        result = np.zeros_like(work)
        tail = np.empty(4 ** (R - 1))
        for anchor, block in enumerate(work):
            if heisenberg:
                self._onsite(block, anchor, heisenberg=True)

            # A ZZ layer leaves the first nonidentity site in place or
            # moves it by one site. Accumulate the three contributions.
            stay = block.copy()
            pauli._scale_left_boundary(stay, c)
            for i in range(R - 1):
                pauli._apply_zz_bond(stay, 4**i, c, s)
            pauli._scale_right_boundary(stay, c)
            result[anchor, :self.active] += stay[:self.active]

            pauli._contract_plus_packed(block, tail, s)
            for i in range(R - 2):
                pauli._apply_zz_bond(tail, 4**i, c, s)
            pauli._add_expand_plus(result[(anchor + 1) % L], tail, 1., c, s)

            pauli._contract_minus_packed(block, tail, R, c, s)
            for i in range(R - 2):
                pauli._apply_zz_bond(tail, 4**i, c, s)
            pauli._add_expand_minus_masked(result[(anchor - 1) % L], tail, 1., s)

        if not heisenberg:
            for anchor, block in enumerate(result):
                self._onsite(block, anchor, heisenberg=False)
        return np.ascontiguousarray(result[:, :self.active]).reshape(-1)

    def dual_observable(self, vector):
        # Transpose in the Z basis after undoing the transverse rotation.
        # A real eigenvalue can be used for both this vector and its dual.
        work = np.zeros((L, 4**R))
        work[:, :self.active] = vector.reshape(L, self.active)
        for i in range(R):
            stride = 4**i
            for block in work:
                pauli._rotate_digit_pair(block, stride, 1, 2, self.cx, self.sx)
            work.reshape(-1, 4, stride)[:, 1, :] *= -1
        return np.ascontiguousarray(work[:, :self.active]).reshape(-1)


def _leading_mode(field):
    transfer = RealSpaceTransfer(field)
    shape = (transfer.dimension, transfer.dimension)
    operator = LinearOperator(shape, matvec=transfer.step, dtype=np.float64)
    initial = np.random.default_rng(41).standard_normal(transfer.dimension)
    values, vectors = eigs(operator, k=1, which="LM", v0=initial, tol=1e-9, ncv=22)
    value = values[0]
    if abs(value.imag) > 1e-8:
        raise ArithmeticError(f"Expected a real leading resonance, found {value}")
    eigenvalue = value.real
    response = vectors[:, 0].real
    response /= np.linalg.norm(response)
    observable = transfer.dual_observable(response)
    pairing = observable @ response
    if abs(pairing) < 1e-12:
        raise ArithmeticError("The leading left and right modes have zero pairing")
    observable /= pairing
    response_residual = np.linalg.norm(transfer.step(response) - eigenvalue * response)
    observable_residual = np.linalg.norm(
        transfer.step(observable, heisenberg=True) - eigenvalue * observable
    ) / np.linalg.norm(observable)
    if max(response_residual, observable_residual) > 1e-7:
        raise ArithmeticError("The leading mode does not satisfy the projected eigenproblem")

    # For the GHZ branches only Z/I strings contribute because R < L.
    indices, parity = zi_indices_and_parity(R)
    diag = observable.reshape(L, transfer.active)[:, indices].sum(axis=0)
    overlap_endpoints = np.array([diag.sum(), diag @ parity])

    # Gather every Pauli string contained in subsystem sites 0 through ELL-1.
    # The norm is that of its Pauli coefficients, before the 2**(-ELL)
    # factor in the reconstructed reduced density matrix.
    local = []
    for digits in product("0123", repeat=ELL):
        packed = "".join(digits)
        anchored = packed.lstrip("3")  # digit 3 is the identity
        if anchored:
            anchor = ELL - len(anchored)
            local.append(anchor * transfer.active + int(anchored.ljust(R, "3"), 4))
    local_pauli_norm = np.linalg.norm(response[local])
    return eigenvalue, overlap_endpoints, local_pauli_norm


def regenerate(data_dir):
    """Write the exact trajectory and leading resonance for Fig. SM-5."""
    destination = Path(data_dir) / DATA_FILENAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    field = longitudinal_field()
    theta_rad = np.pi * THETA_OVER_PI
    time = np.arange(T_MAX + 1)

    threads = get_num_threads()
    try:
        set_num_threads(min(2, threads))
        bures = _direct_trajectory(field, theta_rad, time)
        # Scheduling each small Pauli rotation across threads is slower here.
        set_num_threads(1)
        eigenvalue, overlap_endpoints, local_pauli_norm = _leading_mode(field)
    finally:
        set_num_threads(threads)

    with NamedTemporaryFile(dir=destination.parent, prefix=DATA_FILENAME, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(
                stream, time=time, theta_rad=theta_rad, theta_over_pi=THETA_OVER_PI,
                longitudinal_field=field, bures=bures, eigenvalue=eigenvalue,
                overlap_endpoints=overlap_endpoints, local_pauli_norm=local_pauli_norm,
            )
            stream.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination
