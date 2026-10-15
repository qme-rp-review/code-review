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
