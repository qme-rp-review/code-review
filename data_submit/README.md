# Figure data

NumPy arrays read by `../scripts_submit/plot_figures.py`.
Load with `numpy.load(path, allow_pickle=False)`.

`bures_time_average_rp_crossing_theta0p9pi_ell4_r12.npy` stores columns
`(L, t_star, D_bar)`, where `D_bar` is the mean Bures distance over integer
times 150 through 300 (inclusive), and
`t_star = log(A / D_bar) / (-log(abs(lambda)))`.
The amplitude is `A = 2 * HS * abs(c10_saved) / 24`, using the same mode
and normalization as the dotted curve in the finite-size figure.
The Haar-state averages are used only for comparison in panels a and b.

`kicked_ising_disorder.npz` contains the data for Fig. SM-5. The periodic
chain has 20 sites, and the subsystem is sites 0 through 3. The calculation
uses `(J, tau, h_x) = (1, 0.65, 0.9)` and support cutoff `r = 8`.

- `longitudinal_field` gives the 20 static fields in site order. They are
  drawn from the uniform distribution on `[0.6, 1.0]` with seed 1297, using
  the site ordering implemented in `kicked_ising/disorder.py`.
- `theta_rad` gives the angles in radians. `theta_over_pi` gives the
  horizontal coordinate in panels a and b.
- `time` counts Floquet periods from 0 through 50. `bures` has one row per
  period and one column per angle. It gives the solid curves in panel c.
- `eigenvalue` is the eigenvalue of largest magnitude. `overlap_endpoints`
  gives the two diagonal matrix elements of the corresponding right
  eigenoperator in the all-up and all-down states, in that order. Panel b
  plots the absolute value of their combination weighted by
  `cos(theta/2)^2` and `sin(theta/2)^2`.
- `local_pauli_norm` gives the Euclidean norm of the left eigenoperator's
  Pauli coefficients restricted to the subsystem. Its full vector of Pauli
  coefficients has unit norm, and the left and right eigenoperators are
  biorthonormally paired. The dotted curves in panel c use half the local
  norm times the overlap magnitude and `abs(eigenvalue)^time`.
