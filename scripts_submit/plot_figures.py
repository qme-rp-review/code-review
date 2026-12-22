"""Plot the numerical manuscript figures from the supplied arrays."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullLocator
import numpy as np
from scipy.interpolate import make_interp_spline

color_ = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
marker_ = ["o", "^", "s", "v", "d", "<", ">"]
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 10, "pdf.fonttype": 42, "savefig.bbox": "tight",
}


def save_figure(path, **kwargs):
    plt.savefig(path, metadata={"CreationDate": None, "ModDate": None}, **kwargs)


def plot_kicked_ising_qme(data_dir, output_dir):
    L, ell, r = 24, 4, 12
    theta_ = [0.2, 0.5, 0.7, 0.9]
    angle_ = np.arange(11) / 10
    c10_ = [np.load(data_dir / f"c10_GHZ_theta={x:.1f}PI_r={r}_L={L}.npy")[0] / L
            for x in angle_]
    c10 = [np.load(data_dir / f"c10_GHZ_theta={x:.1f}PI_r={r}_L={L}.npy")[0] / L
           for x in theta_]
    lam = abs(np.load(data_dir / f"lam_k=0to0.01_r={r}.npy")[0, 1])
    vr = np.load(data_dir / f"varrho_HS_norm_r={r}_ell={ell}.npy")[0]
    dat_ = [np.load(data_dir / f"fidelity_GHZ_L={L}_theta={x:g}pi_ell={ell}_tau=0.65_hx=0.9_hz=0.8.npy")
            for x in theta_]

    D0 = np.sqrt(2 - 2 * (abs(np.cos(angle_ * np.pi / 2))
                          + abs(np.sin(angle_ * np.pi / 2))) / np.sqrt(2**ell))
    theta_fine = np.linspace(0, 1, 1000)
    plt.figure(figsize=(16, 6))

    plt.subplot(2, 2, 1)
    plt.plot(theta_fine, make_interp_spline(angle_, D0)(theta_fine), color="k", lw=2)
    for i, theta in enumerate(theta_):
        D0_theta = np.sqrt(2 - 2 * (abs(np.cos(theta * np.pi / 2))
                                   + abs(np.sin(theta * np.pi / 2))) / np.sqrt(2**ell))
        plt.scatter(theta, D0_theta, color=color_[i], s=90, zorder=3)
    plt.xlim(0, 1)
    plt.xticks(np.arange(0, 1.01, 0.2), [])
    plt.yticks(fontsize=15)
    plt.ylabel(r"$D(0)$", fontsize=20)
    plt.text(-0.15, 1.02, "a", transform=plt.gca().transAxes, fontsize=25, fontweight="bold")

    plt.subplot(2, 2, 3)
    plt.plot(theta_fine, make_interp_spline(angle_, c10_)(theta_fine), color="k", lw=2)
    for i, theta in enumerate(theta_):
        plt.scatter(theta, abs(c10[i]), color=color_[i], s=90, zorder=3)
    plt.xlim(0, 1)
    plt.xlabel(r"$\theta/\pi$", fontsize=20)
    plt.ylabel(r"$|c_{1,0}|$", fontsize=20)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.text(-0.15, 1.02, "b", transform=plt.gca().transAxes, fontsize=25, fontweight="bold")

    plt.subplot(2, 2, (2, 4))
    for i, theta in enumerate(theta_):
        plt.plot(np.sqrt(np.maximum(0, 2 - 2 * dat_[i])), color=color_[i], lw=2.6,
                 label=rf"$\theta={theta:g}\pi$")
    plt.xlim(0, 16)
    plt.ylim(bottom=0)
    plt.xlabel(r"$t$", fontsize=20)
    plt.ylabel(r"$D(t)$", fontsize=20)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.legend(frameon=False, loc="lower left", fontsize=15, bbox_to_anchor=(-0.01, -0.03))
    plt.text(-0.15, 1.02, "c", transform=plt.gca().transAxes, fontsize=25, fontweight="bold")
    plt.subplots_adjust(left=0.08, bottom=0.13, right=0.98, top=0.94, wspace=0.23, hspace=0.10)

    # インセットも plt. で描画。
    plt.axes((0.732, 0.471, 0.222, 0.445))
    t_ = np.arange(1, 101)
    for i, theta in enumerate(theta_):
        plt.plot(np.sqrt(np.maximum(0, 2 - 2 * dat_[i])), color=color_[i], lw=2)
        D_rp = 2**(ell / 2 - 1) * abs(c10[i]) * vr * lam**t_
        plt.plot(t_, D_rp, color=color_[i], lw=1.8, linestyle=":")
    plt.yscale("log")
    plt.xlim(0, 60)
    plt.ylim(bottom=0.01)
    plt.xlabel(r"$t$", fontsize=20)
    plt.ylabel(r"$D(t)$", fontsize=20)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    save_figure(output_dir / "fig_D_GHZ.pdf", bbox_inches="tight")


def plot_qca_strong_qme(data_dir, output_dir):
    """Strong QME in the QCA."""
    states = ["ti_diagonal_sub0_m0p8", "ti_diagonal_sub0_m0p6",
              "tsb_diagonal_defect0_1_2_m0p7", "tsb_diagonal_defect0_1_2_m0p85",
              "tsb_diagonal_defect0_1_2_m1"]
    labels = [r"TI: $m=0.8$", r"TI: $m=0.6$", r"defect: $m=0.7$",
              r"defect: $m=0.85$", r"defect: $m=1$"]
    colors = [color_[0], color_[1], color_[3], "#000000", "#56B4E9"]
    markers = ["o", "s", "o", "s", "^"]

    plt.figure(figsize=(6, 4.5))
    for i, state in enumerate(states):
        dat = np.load(data_dir / f"dhs_mc_{state}.npy")
        rp = np.load(data_dir / f"dhs_rp_{state}_r19.npy")
        selected = (dat[:, 0] >= 0) & (dat[:, 0] <= 15)
        plt.errorbar(dat[selected, 0], dat[selected, 1], yerr=dat[selected, 2],
                     color=colors[i], marker=markers[i], ms=6.2, linestyle="-", lw=1,
                     markerfacecolor="white" if i < 2 else colors[i],
                     capsize=1.2, elinewidth=0.65, label=labels[i])
        selected = (rp[:, 0] >= 5) & (rp[:, 0] <= 15) & np.isfinite(rp[:, 1]) & (rp[:, 1] > 0)
        plt.plot(rp[selected, 0], rp[selected, 1], color=colors[i], linestyle=":", lw=2)
    plt.yscale("log")
    plt.xlim(-0.3, 15.3)
    plt.ylim(2e-7, 0.8)
    plt.xlabel(r"$t$", fontsize=17)
    plt.ylabel(r"$D_{\mathrm{HS}}^2(t)$", fontsize=17)
    plt.xticks(np.arange(0, 16, 3), fontsize=13)
    plt.yticks(fontsize=13)
    plt.legend(loc="upper right", fontsize=10, frameon=False, handlelength=1.8)
    plt.tight_layout(pad=0.6)
    save_figure(output_dir / "fig_strong_QME.pdf", bbox_inches="tight")


def plot_kicked_ising_finite_size(data_dir, output_dir):
    """Finite-size effects in kicked-Ising relaxation."""
    L_ = [10,12,14,16,18,20,22,24]
    ell = 4

    dat_=[np.load(data_dir / f"bures_purity_ghz_theta0p9pi_L{L}_ell4_t300_tau0p65_hx0p9_hz0p8_J1.npy") for L in L_]

    lam = abs(np.load(data_dir / "lam_k=0_r=12_c64.npy")[0])
    HS = np.load(data_dir / "varrho_HS_norm_r=12_ell=4.npy")[0]
    c10 = abs(np.load(data_dir / "c10_GHZ_theta=0.9PI_r=12_L=24.npy")[0])
    t = np.arange(1, 301)
    D_RP = (2 * HS * c10 / 24) * lam**t

    haar = np.load(data_dir / "bures_plateau_haar_sector_ell4.npy")

    plt.figure(figsize=(18,5))

    plt.subplot(1,3,1)
    dat_av=[]
    for i,L in enumerate(L_):
        plt.plot(dat_[i][:,0], dat_[i][:,1], label=rf"$L={L}$")
        plt.hlines(haar[i,1],100,300,color="gray",linestyle="dashed")
        window = (dat_[i][:,0] >= 150) & (dat_[i][:,0] <= 300)
        dat_av.append(np.average(dat_[i][window,1]))
    plt.plot(t, D_RP, color="k", linestyle="dotted")

    plt.ylim(1e-3,)
    plt.xlim(0,300)
    plt.yscale("log")
    plt.legend(ncol=4,fontsize=10)
    plt.ylabel(r"$D(t)$",fontsize=20)
    plt.xlabel(r"$t$",fontsize=20)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.text(-0.18,0.97,r"$\mathbf{a}$",transform=plt.gca().transAxes,fontsize=20)


    plt.subplot(1,3,2)
    plt.errorbar(L_,haar[:,1],haar[:,2],fmt="s-",label=r"$D_{\rm Haar}$",color=color_[0],zorder=1)
    plt.scatter(L_,dat_av,color=color_[1],label=r"$\overline{D}$",zorder=2)
    plt.yscale("log")
    plt.xlabel(r"$L$",fontsize=20)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.legend(fontsize=15)
    plt.text(-0.1,0.97,r"$\mathbf{b}$",transform=plt.gca().transAxes,fontsize=20)

    plt.subplot(1,3,3)
    dat=np.load(data_dir / "bures_time_average_rp_crossing_theta0p9pi_ell4_r12.npy")
    nonnegative = dat[:,1] >= 0
    plt.plot(dat[nonnegative,0], dat[nonnegative,1], marker="o")
    plt.ylim(0,)
    plt.xlabel(r"$L$",fontsize=20)
    plt.ylabel(r"$t_*$",fontsize=20)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.text(-0.15,0.97,r"$\mathbf{c}$",transform=plt.gca().transAxes,fontsize=20)

    plt.tight_layout()

    save_figure(output_dir / "KIM_finite_size_effect.pdf",bbox_inches="tight")


def plot_kicked_ising_cutoff_convergence(data_dir, output_dir):
    """Cutoff convergence of kicked-Ising RP predictions."""
    r_ = [8, 9, 10, 11, 12]
    theta_ = [0.2, 0.5, 0.7, 0.9]
    # 有限サイズ効果のセルと同じ、k=0 の行の固有値を使う。
    lam_ = [abs(np.load(data_dir / f"lam_k=0to0.01_r={r}.npy")[0, 1]) for r in r_]
    vr_ = [np.load(data_dir / f"varrho_HS_norm_r={r}_ell=4.npy")[0] for r in r_]


    plt.figure(figsize=(22, 5))
    labels=[r"$\mathbf{a}$",r"$\mathbf{b}$",r"$\mathbf{c}$",r"$\mathbf{d}$"]
    for j, theta in enumerate(theta_):
        plt.subplot(1, 4, j + 1)
        dat = np.load(data_dir / f"fidelity_GHZ_L=24_theta={theta}pi_ell=4_tau=0.65_hx=0.9_hz=0.8.npy")
        t_ = np.arange(len(dat))
        plt.plot(t_, np.sqrt(2 - 2 * dat), color="k", linestyle="--", lw=2, zorder=3)

        for i, r in enumerate(r_):
            c10 = np.load(data_dir / f"c10_GHZ_theta={theta}PI_r={r}_L=24.npy")[0] / 24
            D_rp = 2 * abs(c10) * vr_[i] * lam_[i]**t_
            plt.plot(t_, D_rp, color=color_[i], label=rf"$r={r}$")

        plt.yscale("log")
        plt.xlabel("$t$", fontsize=20)
        plt.ylabel("$D(t)$", fontsize=20)
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        plt.legend(fontsize=15)
        plt.title(rf"$\theta={theta}\pi$", fontsize=20)
        plt.text(-0.18,0.97,labels[j],transform=plt.gca().transAxes,fontsize=20)

    #plt.subplots_adjust(hspace=0.4, wspace=0.4)
    plt.tight_layout()
    save_figure(output_dir / "D_kicked_Ising_several_r.pdf",bbox_inches="tight")


def plot_qca_cutoff_convergence(data_dir, output_dir):
    """Cutoff convergence of the QCA RP predictions in the main text."""
    states = ["ti_diagonal_sub0_m0p8", "ti_diagonal_sub0_m0p6",
              "tsb_diagonal_defect0_1_2_m0p7", "tsb_diagonal_defect0_1_2_m0p85",
              "tsb_diagonal_defect0_1_2_m1"]
    titles = [r"TI: $m=0.8$", r"TI: $m=0.6$", r"defect: $m=0.7$",
              r"defect: $m=0.85$", r"defect: $m=1$"]

    plt.figure(figsize=(26, 5))
    for j, state in enumerate(states):
        plt.subplot(1, 5, j + 1)
        mc = np.load(data_dir / f"dhs_mc_{state}.npy")
        selected = (mc[:, 0] >= 0) & (mc[:, 0] <= 15)
        plt.errorbar(mc[selected, 0], mc[selected, 1], yerr=mc[selected, 2],
                     color="k", linestyle="--", lw=2, capsize=2, zorder=3)
        for i, r in enumerate(range(15, 20)):
            rp = np.load(data_dir / f"dhs_rp_{state}_r{r}.npy")
            selected = (rp[:, 0] >= 1) & (rp[:, 0] <= 15)
            plt.plot(rp[selected, 0], rp[selected, 1], color=color_[i],
                     label=rf"$r={r}$")
        plt.yscale("log")
        plt.xlim(0, 15)
        plt.xlabel(r"$t$", fontsize=20)
        plt.ylabel(r"$D_{\mathrm{HS}}^2(t)$", fontsize=20)
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        plt.legend(fontsize=15)
        plt.title(titles[j], fontsize=20)
        plt.text(-0.18, 0.97, chr(ord("a") + j), transform=plt.gca().transAxes,
                 fontsize=20, fontweight="bold")
    plt.tight_layout()
    save_figure(output_dir / "D_QCA_several_r.pdf", bbox_inches="tight")


def plot_kicked_ising_parameter_dependence(data_dir, output_dir):
    """Kicked-Ising relaxation across model parameters."""
    hx_=[1.09, 1.18, 1.27]
    hz_=[0.4,0.5,0.6,0.7,0.8]
    labels=[r"$\mathbf{a}$",r"$\mathbf{b}$",r"$\mathbf{c}$",r"$\mathbf{d}$"]

    plt.figure(figsize=(18, 5))
    for i,hx in enumerate(hx_):
        plt.subplot(1,3,i+1)
        for j,hz in enumerate(hz_):
            dat = np.load(data_dir / f"fidelity_GHZ_L=24_theta=1.0pi_ell=4_tau=0.55_hx={hx}_hz={hz}.npy")
            dat_rp=np.load(data_dir / f"bures_rp_GHZ_theta=1.0pi_r=12_ell=4_tmax=100_tau=0.55_hx={hx}_hz={hz}_J=1.npy")
            plt.plot(np.arange(len(dat)), np.sqrt(np.maximum(0, 2-2*dat)), color=color_[j], label=rf"$h_z={hz}$")
            plt.plot(dat_rp[:,0], dat_rp[:,1], linestyle="dotted", color=color_[j])
        plt.yscale("log")
        plt.ylim(1e-3, 1.5)  # 全4パネルで同じ縦軸範囲
        plt.xlim(0,100)
        plt.xlabel(r"$t$",fontsize=20)
        plt.ylabel(r"$D(t)$",fontsize=20)
        plt.legend(title=rf"$h_x={hx}$")
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        plt.text(-0.2,0.95,labels[i],transform=plt.gca().transAxes,fontsize=25)
    plt.tight_layout()
    save_figure(output_dir / "KIM_several_params.pdf",bbox_inches="tight")


def plot_prethermal_relaxation(data_dir, output_dir):
    """Prethermal relaxation from weighted graph states."""
    beta_=[0,0.1,0.25]

    plt.figure(figsize=(14,6))

    plt.subplot(2,2,1)
    dat = np.load(data_dir / "bures_t0_weighted_graph_alpha=1.0471975512_ell=4_beta=0-pi2.npy")
    plt.plot(dat[:,0],dat[:,1],lw=3,color="k")
    for i,x in enumerate(beta_):
        y=np.interp(x,dat[:,0],dat[:,1])
        plt.scatter(x,y,color=color_[i],s=80,zorder=2)
    plt.xlim(0,0.3)
    plt.ylim(1.1,1.25)
    plt.xticks([0,0.05,0.1,0.15,0.2,0.25],[])
    plt.yticks([1.1,1.15,1.2,1.25],[1.1,1.15,1.2,1.25],fontsize=13)
    #plt.xlabel(r"$\beta$",fontsize=20)
    plt.ylabel(r"$D(0)$",fontsize=20)
    plt.text(-0.15,0.95,r"$\mathbf{a}$",transform=plt.gca().transAxes,fontsize=25)

    plt.subplot(2,2,3)
    dat=np.load(data_dir / "abs_c10_weighted_graph_alpha=1.0471975512_r=12_beta=0-pi2_tau=0.45_hx=0.9_hz=0.8_J=1.npy")
    plt.plot(dat[:,0],dat[:,1],lw=3,color="k")
    for i,x in enumerate(beta_):
        y=np.interp(x,dat[:,0],dat[:,1])
        plt.scatter(x,y,color=color_[i],s=80,zorder=2)
    plt.xlim(0,0.3)
    plt.ylim(0,)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    plt.xlabel(r"$\beta$",fontsize=20)
    plt.ylabel(r"$|c_{1,0}|$",fontsize=20)
    plt.text(-0.15,0.95,r"$\mathbf{b}$",transform=plt.gca().transAxes,fontsize=25)

    plt.subplot(1,2,2)
    t_max=11
    for i,beta in enumerate(beta_):
        dat = np.load(data_dir / f"bures_weighted_graph_L=24_beta={beta}_alpha=1.0471975512_ell=4_tau=0.45_hx=0.9_hz=0.8_J=1.npy")
        plt.plot(dat[:t_max,0],dat[:t_max,1],label=rf"$\beta={beta}$",color=color_[i],lw=3)
    plt.xlim(0,10)
    plt.ylim(0,)
    plt.xlabel(r"$t$",fontsize=20)
    plt.ylabel(r"$D(t)$",fontsize=20)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    plt.legend(loc="lower left",fontsize=15)
    plt.text(-0.15,0.95,r"$\mathbf{c}$",transform=plt.gca().transAxes,fontsize=25)

    plt.tight_layout()
    plt.axes((0.77, 0.58, 0.2, 0.35))

    for i, beta in enumerate(beta_):
        dat = np.load(data_dir / f"bures_weighted_graph_L=24_beta={beta}_alpha=1.0471975512_ell=4_tau=0.45_hx=0.9_hz=0.8_J=1.npy")
        plt.plot(dat[:,0],dat[:,1],color=color_[i],lw=3)
        dat=np.load(data_dir / f"bures_rp_weighted_graph_beta={beta}_alpha=1.0471975512_r=12_ell=4_tmax=200000_tau=0.45_hx=0.9_hz=0.8_J=1.npy")
        plt.plot(dat[:,0],dat[:,1],color=color_[i],linestyle="dotted",lw=3)

    plt.xscale("log")
    plt.yscale("log")
    plt.xlim(1,100000)
    plt.ylim(1e-2,)
    plt.xlabel(r"$t$", fontsize=20)
    plt.ylabel(r"$D(t)$", fontsize=20)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    save_figure(output_dir / "prethermal.pdf",bbox_inches="tight")


def plot_kicked_ising_disorder(data_dir, output_dir):
    """Plot the initial distances, overlaps, and relaxation for Fig. SM-5."""
    with np.load(data_dir / "kicked_ising_disorder.npz") as data:
        theta_rad = data["theta_rad"]
        theta_over_pi = data["theta_over_pi"]
        time = data["time"]
        bures = data["bures"]
        eigenvalue = abs(data["eigenvalue"].item())
        overlap_up, overlap_down = data["overlap_endpoints"]
        local_pauli_norm = data["local_pauli_norm"].item()

    def initial_distance(theta):
        # The four-site initial state has eigenvalues cos²(theta/2), sin²(theta/2), and zeros.
        return np.sqrt(2 - (np.cos(theta / 2) + np.sin(theta / 2)) / 2)

    def overlap(theta):
        # The truncated Pauli strings have zero matrix elements between the two GHZ branches.
        return np.abs(overlap_up * np.cos(theta / 2)**2 + overlap_down * np.sin(theta / 2)**2)

    fig = plt.figure(figsize=(10.9, 4.2), facecolor="white")
    grid = fig.add_gridspec(2, 2, left=.092, right=.982, bottom=.14, top=.93,
                           wspace=.29, hspace=.17)
    initial_ax = fig.add_subplot(grid[0, 0])
    overlap_ax = fig.add_subplot(grid[1, 0], sharex=initial_ax)
    time_ax = fig.add_subplot(grid[:, 1])
    inset = time_ax.inset_axes([.43, .50, .52, .45])

    angle_grid = np.linspace(0, 1, 501)
    for ax, observable, ylabel, ticks in (
        (initial_ax, initial_distance, r"$D(0)$", [1.14, 1.16, 1.18, 1.20, 1.22]),
        (overlap_ax, overlap, r"$\left|\mathrm{Tr}[\rho(0)V_1^{\mathrm{R}}]\right|$",
         [1.0, 1.3, 1.6, 1.9, 2.2]),
    ):
        ax.plot(angle_grid, observable(np.pi * angle_grid), color="black", lw=1.4)
        ax.scatter(theta_over_pi, observable(theta_rad), color=color_[:len(theta_rad)],
                   s=32, zorder=3)
        ax.set(xlim=(0, 1), ylabel=ylabel, yticks=ticks)
    initial_ax.set_ylim(1.133, 1.229)
    initial_ax.tick_params(labelbottom=False)
    overlap_ax.set_ylim(.94, 2.25)
    overlap_ax.set(xlabel=r"$\theta/\pi$", xticks=np.linspace(0, 1, 6))
    overlap_ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    early = (time >= 0) & (time <= 16)
    late = (time >= 30) & (time <= 50)
    # For ell=4, the Bures prefactor is half the Pauli coefficient norm times the overlap.
    prefactors = .5 * local_pauli_norm * overlap(theta_rad)
    for i, angle in enumerate(theta_over_pi):
        color = color_[i]
        time_ax.plot(time[early], bures[early, i], color=color, lw=1.8,
                     label=rf"$\theta={angle:g}\pi$")
        inset.plot(time[late], bures[late, i], color=color, lw=1.4)
        inset.plot(time[late], prefactors[i] * eigenvalue**time[late],
                   color=color, ls=":", lw=1.4)
    time_ax.set(xlabel=r"$t$", ylabel=r"$D(t)$", xlim=(0, 16), ylim=(0, 1.26),
                xticks=np.arange(0, 17, 2))
    time_ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, .012), fontsize=9)
    inset.set(xlabel=r"$t$", ylabel=r"$D(t)$", yscale="log", xlim=(30, 50),
              ylim=(.015, .093), xticks=[30, 35, 40, 45, 50], yticks=[.02, .03, .05, .08])
    inset.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    inset.yaxis.set_minor_locator(NullLocator())
    inset.tick_params(labelsize=8)
    inset.xaxis.label.set_size(9)
    inset.yaxis.label.set_size(9)
    inset.xaxis.labelpad = 1
    inset.yaxis.labelpad = 2
    for label, ax in zip("abc", (initial_ax, overlap_ax, time_ax)):
        ax.text(-.16, 1.015, label, transform=ax.transAxes, fontweight="bold",
                fontsize=15, va="bottom")
    save_figure(output_dir / "fig_KI_disorder_leading.pdf", bbox_inches="tight", pad_inches=.15)


def plot_free_fermion_relaxation(data_dir, output_dir):
    """Free-fermion relaxation and the analytical prediction."""
    plt.figure()
    h_fn=["-0p5","1p5","-1p2","1p5"]
    h_=[-0.5,1.5,-1.2,1.5]
    g_=[10,-3,-1,1]
    ell=128

    for i,h in enumerate(h_):
        dat=np.load(data_dir / f"KIM_free_fermion_QME_gamma{g_[i]}_h{h_fn[i]}.npy")
        plt.scatter(dat[::3,0]/ell,dat[::3,1]/ell,color=color_[i],label=rf"$(\gamma,h)=({g_[i]},{h_[i]})$",marker=marker_[i])
        plt.plot(dat[:,0]/ell,dat[:,3]/ell,color=color_[i])

    plt.xlim(0,1)
    plt.ylim(0,)
    plt.xlabel(r"$t/\ell$",fontsize=20)
    plt.ylabel(r"$S(\rho_{\rm s}(t)|\!|\rho_{\rm s}(\infty))/\ell$",fontsize=20)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.legend(fontsize=15)

    save_figure(output_dir / "free_fermion.pdf",bbox_inches="tight")


def plot_qca_periodic_crossover(data_dir, output_dir):
    """QCA relaxation crossover for periodic initial states."""
    periods = range(2, 13)
    colors = plt.colormaps['viridis'](np.linspace(0.03, 0.94, len(periods)))
    c10 = np.load(data_dir / 'c10_rp_point_periodic_c0_r13.npy')
    rp = np.load(data_dir / 'dhs2_rp_point_Linf_c0_r13.npy')
    c_inf = np.load(data_dir / 'qca/rp_z_k0_vectors_r13.npy')[0, 0]
    D = float(np.load(data_dir / 'rp_diffusion_r13.npy').squeeze())

    plt.figure()
    for i, period in enumerate(periods):
        mc = np.load(data_dir / f'dhs2_mc_point_L{period}_c0.npy')
        mc = mc[(mc[:, 0] >= 12) & (mc[:, 0] <= 20)]
        t = mc[:, 0].astype(int)
        # Replace the isolated-defect overlap by l*c_{1,0} for each period.
        reference = rp[t, 1] * abs(period * c10[i, 1] / c_inf)**2
        x = 4 * np.pi**2 * D * t / period**2
        plt.errorbar(x, mc[:, 1] / reference, yerr=mc[:, 2] / reference,
                     fmt="o", color=colors[i], ms=5, mew=0.35, mec='white',
                     elinewidth=1, capsize=2, label=rf'$l={period}$')
    x = np.logspace(0.4, 1.6, 300)
    plt.plot(x, x / np.pi, color='0.42', ls='-.', lw=1)
    plt.hlines(1, 0.5, 40, color='0.15', ls='--', lw=1)
    plt.xscale('log')
    plt.yscale('log')
    plt.xlim(0.5, 40)
    plt.ylim(0.8, None)
    plt.xlabel(r"$t/t_{\rm c}$", fontsize=20)
    plt.ylabel(r'$D_{\rm HS}^2(t)/D_{\rm ref}^2(t)$', fontsize=20)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.legend(ncol=2, frameon=False, fontsize=15, columnspacing=0.9, handlelength=1.5)
    save_figure(output_dir / 'fig_qca_crossover.pdf', bbox_inches='tight')


def plot_qca_random_product_relaxation(data_dir, output_dir):
    """QCA relaxation from random product states."""
    m_ = [0.4, 0.5, 0.6]
    markers = ['o', '^', 's']

    plt.figure(figsize=(6.4, 4.8), layout='constrained')
    for i, m in enumerate(m_):
        tag = str(m).replace('.', 'p')
        mc = np.load(data_dir / f'dhs_rms_mc_tsb_iid_randomsign_diagonal_m{tag}.npy')
        rp = np.load(data_dir / f'd_rms_rp_iid_diagonal_randomsign_m{tag}_r13.npy')
        mc = mc[(mc[:, 0] >= 0) & (mc[:, 0] <= 20)]
        rp = rp[(rp[:, 0] >= 1) & (rp[:, 0] <= 20)]
        # Stored R=sqrt(mean(D_HS^2)): mean=R^2 and SE=2 R SE_R.
        plt.errorbar(mc[:, 0], mc[:, 1]**2, yerr=2 * mc[:, 1] * mc[:, 2],
                     fmt=markers[i], ms=6, color=color_[i], label=rf'$m={m}$')
        plt.plot(rp[:, 0], rp[:, 1]**2, color=color_[i], ls='dotted',lw=2)
    plt.yscale('log')
    plt.xlabel(r'$t$', fontsize=20)
    plt.ylabel(r'$\mathbb{E}[D_{\rm HS}^2(t)]$', fontsize=20)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.xlim(0,20)
    plt.legend()
    save_figure(output_dir / 'dhs_qca_random.pdf', bbox_inches='tight')


def plot_figures(data_dir, output_dir):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for plot in (
        plot_kicked_ising_qme,
        plot_qca_strong_qme,
        plot_kicked_ising_finite_size,
        plot_kicked_ising_cutoff_convergence,
        plot_qca_cutoff_convergence,
        plot_kicked_ising_parameter_dependence,
        plot_prethermal_relaxation,
        plot_kicked_ising_disorder,
        plot_free_fermion_relaxation,
        plot_qca_periodic_crossover,
        plot_qca_random_product_relaxation,
    ):
        plt.close("all")
        plt.rcdefaults()
        plt.rcParams.update(STYLE)
        plot(data_dir, output_dir)
        plt.close("all")
