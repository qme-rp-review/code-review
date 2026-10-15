"""One-parameter Ising-entangled product states for the prethermal QME test.

All angles are in radians.  With a fixed polar angle ``alpha``, the family is

    |psi(beta)> = exp(+i beta sum_j Z_j Z_{j+1}) |n(alpha)>**L,
    |n(alpha)> = cos(alpha/2)|0> - sin(alpha/2)|1>.

It is invariant under one-site translations and has bond dimension two, unlike
the GHZ family in the main text.  Only beta is varied.  The default alpha=pi/3
has Bloch vector (-sqrt(3)/2, 0, 1/2).  The local reduced density matrix and RP
overlap below are exact for periodic chains with at least two sites outside the
operator support (L >= r+2); they are also the infinite-chain expressions.

The RP vector uses the existing packed basis: first Pauli digit X,Y,Z, and all
remaining digits X,Y,Z,I.  There is no extra factor of L or 2**r in rp_overlap;
it returns the per-translation overlap in the same convention as
compute_ghz_rp_prediction.ghz_local_overlap.  The leading Bures amplitude is
2**(ell/2-1) * abs(overlap) * varrho_HS_norm.
"""

from __future__ import annotations


import numpy as np

if __package__:
    from . import simulate_ghz_bures as exact
else:
    import simulate_ghz_bures as exact


DEFAULT_POLAR_ANGLE = np.pi / 3
PAULIS = np.asarray([
    [[0, 1], [1, 0]],
    [[0, -1j], [1j, 0]],
    [[1, 0], [0, -1]],
    [[1, 0], [0, 1]],
], dtype=np.complex128)


def base_spinor(polar_angle=DEFAULT_POLAR_ANGLE):
    """Return the fixed real spinor; polar_angle is in radians."""
    return np.array([np.cos(polar_angle/2), -np.sin(polar_angle/2)])


def prepare_state(L, beta, polar_angle=DEFAULT_POLAR_ANGLE,
                  dtype=np.complex128):
    """Prepare the normalized periodic state using the existing ZZ kernel."""
    dtype = np.dtype(dtype)
    spinor = base_spinor(polar_angle).astype(dtype)
    state = np.ones(1, dtype=dtype)
    for _ in range(L):
        state = np.kron(state, spinor)
    exact.apply_periodic_zz(state, L, exact.zz_phases(L, beta, 1, dtype))
    return state


def _transfer_data(beta, polar_angle):
    """Return pair-index Pauli factors, edge phases, and boundary factors.

    The pair index is u=2*s+t, with ket index s and bra index t.
    f[p,u]=a[s]*conj(a[t])*P[p,t,s]; T[u,v] is the internal ZZ phase.
    """
    spinor = base_spinor(polar_angle)
    s, t = np.divmod(np.arange(4), 2)
    zs, zt = 1-2*s, 1-2*t
    f = spinor[s][None, :] * spinor[t][None, :] * PAULIS[:, t, s]
    transfer = np.exp(1j*beta*(zs[:, None]*zs[None, :]
                             - zt[:, None]*zt[None, :]))
    difference = zs-zt
    z = np.cos(polar_angle)
    boundary = np.cos(beta*difference) + 1j*z*np.sin(beta*difference)
    return f, transfer, boundary


def pauli_expectation(digits, beta, polar_angle=DEFAULT_POLAR_ANGLE):
    """Expectation of one contiguous Pauli string, using X,Y,Z,I=0,1,2,3."""
    digits = tuple(digits)
    if not digits:
        return 1.0
    f, transfer, boundary = _transfer_data(beta, polar_angle)
    value = boundary * f[digits[0]]
    for p in digits[1:]:
        value = (value @ transfer) * f[p]
    result = value @ boundary
    return float(result.real)


def rp_overlap(right, r, beta, polar_angle=DEFAULT_POLAR_ANGLE):
    """Contract a packed RP right vector with the state's Pauli expectations.

    No dense r-qubit density matrix or expectation tensor is constructed.  The
    contraction carries a four-component ket/bra bond and eliminates one Pauli
    digit at each step.  Its largest intermediate has 4**r complex entries
    (256 MiB at r=12), and subsequent intermediates shrink by a factor of four.
    This also accepts a complex RP vector without conjugating its coefficients.
    """
    right = np.asarray(right)
    f, transfer, boundary = _transfer_data(beta, polar_angle)
    initial = (f[:3] * boundary[None, :]).T
    contracted = initial @ right.reshape(3, -1)
    # The input's two leading axes are (previous pair u, Pauli p); the
    # output's leading axis is the next pair v.
    core = (transfer.T[:, :, None] * f.T[:, None, :]).reshape(4, 16)
    for _ in range(1, r):
        contracted = core @ contracted.reshape(16, -1)
    return complex(boundary @ contracted[:, 0])


def local_density_matrix(ell, beta, polar_angle=DEFAULT_POLAR_ANGLE):
    """Exact local density matrix, useful for modest ell and validation.

    Its allocation is 4**ell complex numbers.  rp_overlap is the preferred
    method for r=12 because it avoids forming and transforming this matrix.
    """
    spinor = base_spinor(polar_angle).astype(np.complex128)
    state = np.ones(1, dtype=np.complex128)
    for _ in range(ell):
        state = np.kron(state, spinor)
    indices = np.arange(1 << ell, dtype=np.uint64)
    zz_sum = np.zeros(len(indices), dtype=np.int64)
    for shift in range(ell-1):
        opposite = ((indices >> shift) ^ (indices >> (shift+1))) & 1
        zz_sum += 1-2*opposite.astype(np.int64)
    state *= np.exp(1j*beta*zz_sum)
    rho = state[:, None] * state.conj()[None, :]
    _, _, boundary = _transfer_data(beta, polar_angle)
    boundary = boundary.reshape(2, 2)
    half = 1 << (ell-1)
    for s in range(2):
        for t in range(2):
            rho[s*half:(s+1)*half, t*half:(t+1)*half] *= boundary[s, t]
    rho.reshape(half, 2, half, 2)[:] *= boundary[None, :, None, :]
    return rho


def initial_bures_distance(ell, beta, polar_angle=DEFAULT_POLAR_ANGLE):
    """Analytic distance to I/2**ell; valid when L >= ell+2.

    For ell>=2 the two boundary Schmidt spectra factorize.  Each boundary has
    concurrence C=sin(alpha)**2*abs(sin(2*beta)), so Tr sqrt(rho)=1+C.
    """
    if ell == 1:
        eigenvalues = np.linalg.eigvalsh(local_density_matrix(1, beta, polar_angle))
        root_fidelity = np.sqrt(np.clip(eigenvalues, 0, None)).sum()/np.sqrt(2)
    else:
        concurrence = np.sin(polar_angle)**2 * abs(np.sin(2*beta))
        root_fidelity = (1+concurrence)/np.sqrt(2**ell)
    return float(np.sqrt(max(0.0, 2-2*root_fidelity)))


def bare_energy_density(beta, hx=.9, hz=.8, J=1,
                        polar_angle=DEFAULT_POLAR_ANGLE):
    """Expectation of J ZZ+hx X+hz Z, only a heuristic for state selection.

    This is not the dressed prethermal Hamiltonian or an RP prediction.
    """
    z = np.cos(polar_angle)
    x = -np.sin(polar_angle)
    transverse = x*(np.cos(2*beta)**2-z*z*np.sin(2*beta)**2)
    return float(J*z*z+hx*transverse+hz*z)


def reduced_mode_matrix(left, r, ell=4):
    """Physical traceless reduced mode from the packed left RP eigenvector.

    Each canonical coefficient is repeated at every location that fits in the
    subsystem.  In the existing ``varrho_hs_norm`` support loop this multiplicity
    is already implicit: prefixes may end in I.  Here support is the number of
    available sites after the first nonidentity Pauli, so the operator receives
    ell-support leading identities.  Division by 2**ell gives the physical
    density-matrix normalization; its Frobenius norm equals varrho_hs_norm.
    """
    left = np.asarray(left)
    mode = np.zeros((1 << ell, 1 << ell), dtype=np.complex128)
    for support in range(1, ell+1):
        suffix = 4**(r-support)
        leading_identity = np.eye(1 << (ell-support))
        for prefix in range(3*4**(support-1)):
            digits = np.unravel_index(prefix, (4,)*support)
            operator = leading_identity
            for digit in digits:
                operator = np.kron(operator, PAULIS[digit])
            mode += np.conjugate(left[prefix*suffix+suffix-1]) * operator
    return mode/(1 << ell)
