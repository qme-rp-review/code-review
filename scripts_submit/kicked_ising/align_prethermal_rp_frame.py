"""Align existing RP eigenvectors with the exact simulator's Floquet origin.

The backend represents Heisenberg evolution for U_alt=Uz Ux, whereas the
wavefunction simulator uses U=Ux Uz. Since U=Ux U_alt Ux^dagger, both left
and right eigenoperators must be conjugated by Ux. This is an orthogonal
onsite Y/Z coefficient rotation and leaves eigenvalues and HS norms unchanged.
"""

import numpy as np
from numba import njit, prange
if __package__:
    from .rp_resonance_backend import _rotate_digit_pair
else:
    from rp_resonance_backend import _rotate_digit_pair


@njit(parallel=True, cache=False)
def _rotate_first_yz_packed(vector, suffix_size, cosine, sine):
    # The first digit has only X,Y,Z, so the generic four-digit kernel's
    # vector.size//4 loop would omit the final quarter of these Y/Z pairs.
    for suffix in prange(suffix_size):
        iy = suffix_size + suffix
        iz = 2 * suffix_size + suffix
        y, z = vector[iy], vector[iz]
        vector[iy] = cosine * y + sine * z
        vector[iz] = -sine * y + cosine * z


def rotate_x_packed(vector, r, angle, *, inplace=False):
    """Apply Ux O Ux† to packed Pauli coefficients; angle=tau*hx.

    The first Pauli digit is X,Y,Z, and each other digit is X,Y,Z,I.
    Unlike an orthogonality-only check, a first-axis implementation must
    explicitly cover every one of the 4**(r-1) suffixes.
    """
    array = np.asarray(vector)
    result = array if inplace else array.copy()
    cosine, sine = np.cos(2 * angle), np.sin(2 * angle)
    _rotate_first_yz_packed(result, 4 ** (r - 1), cosine, sine)
    for axis in range(1, r):
        _rotate_digit_pair(result, 4 ** (r - axis - 1), 1, 2, cosine, -sine)
    return result
