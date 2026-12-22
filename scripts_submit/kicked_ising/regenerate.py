"""Recompute all kicked-Ising arrays used in the submitted numerical figures.

This module reads no precomputed physics data. Production runs are expensive:
r=12 Arnoldi solves require several GB of RAM, and the longest exact L=24
prethermal trajectory contains 200000 periods. Checkpoints in work_dir make
interrupted jobs resumable. Output names and units match the plotting notebook.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs

if __package__:
    from . import disorder
    from .rp_resonance_backend import RPTransferOperator, biorthonormalize
    from .align_prethermal_rp_frame import rotate_x_packed
    from .compute_ghz_rp_prediction import ghz_local_overlap, varrho_hs_norm
    from .prethermal_fast_evolution import FloquetEvolution
    from .prethermal_initial_states import (prepare_state, rp_overlap,
        initial_bures_distance)
    from .simulate_ghz_bures import ghz_state
    from .haar import orbit_map
else:
    import disorder
    from rp_resonance_backend import RPTransferOperator, biorthonormalize
    from align_prethermal_rp_frame import rotate_x_packed
    from compute_ghz_rp_prediction import ghz_local_overlap, varrho_hs_norm
    from prethermal_fast_evolution import FloquetEvolution
    from prethermal_initial_states import (prepare_state, rp_overlap,
        initial_bures_distance)
    from simulate_ghz_bures import ghz_state
    from haar import orbit_map

GROUPS = ('main', 'finite_size', 'cutoff', 'parameters', 'prethermal', 'disorder')
THETAS = (.2, .5, .7, .9)
SIZES = tuple(range(10, 25, 2))
BETAS = (0, .1, .25)
ALPHA = np.pi / 3
PRETHERMAL_TAG = 'alpha=1.0471975512_ell=4_tau=0.45_hx=0.9_hz=0.8_J=1'
SCHEMA_VERSION = 1


def required_files(groups=None):
    """Relative filenames read by published KI plotting cells (not diagnostics)."""
    groups = set(GROUPS if groups is None else groups)
    names = set()
    def mode_names(r, thetas):
        names.update((f'lam_k=0to0.01_r={r}.npy',
                      f'varrho_HS_norm_r={r}_ell=4.npy'))
        if r == 12 and 'finite_size' in groups:
            names.add('lam_k=0_r=12_c64.npy')
        names.update(f'c10_GHZ_theta={theta:.1f}PI_r={r}_L=24.npy' for theta in thetas)
    if groups & {'main', 'finite_size', 'cutoff'}:
        mode_names(12, np.arange(11)/10 if 'main' in groups else THETAS)
    if groups & {'main', 'cutoff'}:
        names.update(f'fidelity_GHZ_L=24_theta={theta:g}pi_ell=4_tau=0.65_hx=0.9_hz=0.8.npy'
                     for theta in THETAS)
    if 'finite_size' in groups:
        names.update(f'bures_purity_ghz_theta0p9pi_L{L}_ell4_t300_tau0p65_hx0p9_hz0p8_J1.npy' for L in SIZES)
        names.update(('bures_plateau_haar_sector_ell4.npy',
                      'bures_time_average_rp_crossing_theta0p9pi_ell4_r12.npy'))
    if 'cutoff' in groups:
        for r in range(8, 13): mode_names(r, THETAS)
    if 'parameters' in groups:
        for hx in (1.09, 1.18, 1.27):
            for hz in (.4, .5, .6, .7, .8):
                names.add(f'fidelity_GHZ_L=24_theta=1.0pi_ell=4_tau=0.55_hx={hx}_hz={hz}.npy')
                names.add(f'bures_rp_GHZ_theta=1.0pi_r=12_ell=4_tmax=100_tau=0.55_hx={hx}_hz={hz}_J=1.npy')
    if 'prethermal' in groups:
        names.update(('bures_t0_weighted_graph_alpha=1.0471975512_ell=4_beta=0-pi2.npy',
                      'abs_c10_weighted_graph_alpha=1.0471975512_r=12_beta=0-pi2_tau=0.45_hx=0.9_hz=0.8_J=1.npy'))
        for beta in BETAS:
            names.add(f'bures_weighted_graph_L=24_beta={beta}_{PRETHERMAL_TAG}.npy')
            names.add(f'bures_rp_weighted_graph_beta={beta}_alpha=1.0471975512_r=12_ell=4_tmax=200000_tau=0.45_hx=0.9_hz=0.8_J=1.npy')
    if 'disorder' in groups:
        names.add(disorder.DATA_FILENAME)
    return sorted(names)


def _save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream: np.save(stream, data)
    temporary.replace(path)


def _save_json(path, data):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def _rho_statistics(state, ell=4):
    matrix = state.reshape(1 << ell, -1)
    rho = matrix @ matrix.conj().T
    rho = (rho + rho.conj().T)/2
    rho /= np.trace(rho).real
    values = np.maximum(np.linalg.eigvalsh(rho), 0.)
    values /= values.sum()
    fidelity = float(np.sqrt(values).sum()/np.sqrt(1 << ell))
    return float(np.sqrt(max(0., 2-2*fidelity))), float(values @ values)


def _mode(r, tau, hx, hz, work, seed, *, tolerance=1e-10, ncv=16):
    """Compute a normalized k=0 mode in the physical U=Ux Uz convention.

    Cache raw eigenvectors only, then apply the frame rotation exactly once.
    Equal Euclidean norms and <left,right>=1 fix the amplitude normalization.
    """
    stem = f'r{r}_tau{tau:g}_hx{hx:g}_hz{hz:g}_seed{seed}_tol{tolerance:g}'
    cache = work / 'modes' / stem
    cache.mkdir(parents=True, exist_ok=True)
    metadata = cache / 'complete.json'
    if metadata.exists():
        record = json.loads(metadata.read_text())
        lam = record['eigenvalue']
        left = np.load(cache/'left.npy')
        right = np.load(cache/'right.npy')
    else:
        print(f'RP solve: r={r}, tau={tau}, hx={hx}, hz={hz}', flush=True)
        backend = RPTransferOperator(r, tau=tau, hx=hx, hz=hz, J=1, k=0, dtype=np.float64)
        n = backend.active_dimension
        rng = np.random.default_rng(seed)
        start = rng.standard_normal(n)
        # The prethermal slow mode has large overlap with the bare energy.
        if tau == .45:
            start.fill(0.)
            start[4**(r-1)-1] = hx
            start[3*4**(r-1)-1] = hz
            start[11*4**(r-2)-1] = 1.
        start /= np.linalg.norm(start)
        calls = [0, 0]
        def action(x):
            calls[0] += 1
            if calls[0] % 100 == 0: print(f'  right matvec {calls[0]}', flush=True)
            return backend.matvec(x)
        vals, vecs = eigs(LinearOperator((n, n), matvec=action, dtype=np.float64),
                          k=2, which='LM', ncv=min(ncv,n-1), tol=tolerance,
                          maxiter=10000, v0=start)
        order = np.argsort(-abs(vals)); vals, vecs = vals[order], vecs[:,order]
        lam = float(vals[0].real)
        right = np.ascontiguousarray(vecs[:,0].real); del vecs, start
        right /= np.linalg.norm(right)
        def adjoint(x):
            calls[1] += 1
            if calls[1] % 100 == 0: print(f'  left matvec {calls[1]}', flush=True)
            return backend.rmatvec(x)
        lv, ls = eigs(LinearOperator((n,n), matvec=adjoint, dtype=np.float64),
                       k=1, which='LM', ncv=min(ncv,n-1), tol=tolerance,
                       maxiter=10000, v0=right)
        left = np.ascontiguousarray(ls[:,0].real); del ls
        left /= np.linalg.norm(left)
        left, right = biorthonormalize(left, right)
        residuals = [float(np.linalg.norm(backend.matvec(right)-lam*right)/np.linalg.norm(right)),
                     float(np.linalg.norm(backend.rmatvec(left)-lam*left)/np.linalg.norm(left))]
        _save(cache/'left.npy', left); _save(cache/'right.npy', right)
        record = dict(schema_version=SCHEMA_VERSION, eigenvalue=lam, residuals=residuals,
                      seed=seed, tau=tau,hx=hx,hz=hz,J=1,r=r,
                      frame='backend U_alt=Uz Ux', matvec_calls=calls)
        _save_json(metadata, record)
    rotate_x_packed(left, r, tau*hx, inplace=True)
    rotate_x_packed(right, r, tau*hx, inplace=True)
    return lam, left, right


def _trajectory(initial, L, times, cache, *, tau, hx, hz, ell=4,
                checkpoint_every=5000):
    """Exact unitary dynamics at integer times; checkpoint states use canonical basis."""
    times = np.asarray(times, dtype=int)
    cache.mkdir(parents=True, exist_ok=True)
    meta_path = cache/'checkpoint.json'
    spec = dict(schema_version=SCHEMA_VERSION,L=L,ell=ell,tau=tau,hx=hx,hz=hz,J=1,
                times=times.tolist())
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        rows = old['rows']; step = old['step']
        if step == int(times[-1]): return np.asarray(rows)
        state = np.load(cache/old['state_file'])
    else:
        state = initial(); step = 0
        distance, purity = _rho_statistics(state, ell)
        rows = [[0., distance, purity]]
    engine = FloquetEvolution(state, L, tau=tau,hx=hx,hz=hz,J=1,rotating_frame=False)
    requested = set(map(int, times))
    next_slot = 0 if not meta_path.exists() else 1-old.get('slot', 1)
    started = time.monotonic()
    for t in range(step+1, int(times[-1])+1):
        engine.step()
        if t in requested:
            distance, purity = _rho_statistics(engine.state, ell)
            rows.append([float(t),distance,purity])
        if t % checkpoint_every == 0 or t == int(times[-1]):
            # Two slots keep the previous checkpoint valid if interrupted mid-write.
            state_name = f'state_{next_slot}.npy'
            _save(cache/state_name, engine.state)
            _save_json(meta_path,dict(spec=spec,step=t,rows=rows,state_file=state_name,slot=next_slot))
            next_slot = 1-next_slot
            print(f'Exact L={L} tau={tau} t={t}/{times[-1]} '
                  f'elapsed={time.monotonic()-started:.1f}s',flush=True)
    return np.asarray(rows)


def _haar(L, work, seed=20260924, samples=None, ell=4):
    samples = (5000 if L <= 20 else 2000) if samples is None else int(samples)
    path = work/f'haar_L{L}_ell{ell}_n{samples}_seed{seed}.npy'
    inv, counts = orbit_map(L)
    rng = np.random.default_rng(np.random.SeedSequence([seed,L]))
    q = len(counts); weights = 1/np.sqrt(counts); d = 1 << ell
    previous = np.load(path) if path.exists() else np.empty((0,2))
    output = np.empty((samples,2))
    output[:len(previous)] = previous
    for i in range(samples):
        coeff = rng.normal(size=q)+1j*rng.normal(size=q)
        if i < len(previous): continue  # Advance precisely the original RNG sequence.
        coeff *= weights/np.linalg.norm(coeff)
        distance,purity = _rho_statistics(coeff[inv],ell)
        output[i] = (distance,purity)
        if (i+1) % 100 == 0 or i+1 == samples:
            _save(path,output[:i+1])
            print(f'Sector Haar L={L}: {i+1}/{samples} samples',flush=True)
    distances = output[:,0]
    return [L,float(distances.mean()),float(distances.std(ddof=1)/np.sqrt(samples)),
            float(.5*np.sqrt((d*d-1)/((1 << L)+1)))]


def regenerate(data_dir, *, groups=None, seed=20260924, work_dir=None):
    """Generate the published arrays, using resumable independent computations.

    groups selects any of main, finite_size, cutoff, parameters, prethermal, disorder.
    There are no input-array dependencies. work_dir defaults to
    data_dir/.work/kicked_ising and must have room for eigenvectors/checkpoints.
    """
    selected = set(GROUPS if groups is None else groups)
    data = Path(data_dir).expanduser().resolve(); data.mkdir(parents=True,exist_ok=True)
    work = Path(work_dir).expanduser().resolve() if work_dir else data/'.work'/'kicked_ising'
    work.mkdir(parents=True,exist_ok=True)
    if 'disorder' in selected:
        disorder.regenerate(data)
    if selected & {'main','finite_size','cutoff'}:
        cutoffs = range(8,13) if 'cutoff' in selected else [12]
        for r in cutoffs:
            lam,left,right = _mode(r,.65,.9,.8,work,seed)
            hs = varrho_hs_norm(left,r,4)
            # Legacy names are retained, but only k=0 is used by these figures.
            _save(data/f'lam_k=0to0.01_r={r}.npy',np.array([[0.,lam]],dtype=complex))
            if r == 12 and 'finite_size' in selected:
                _save(data/f'lam_k=0_r={r}_c64.npy',np.array([lam],dtype=complex))
            _save(data/f'varrho_HS_norm_r={r}_ell=4.npy',np.array([hs]))
            for theta in np.arange(11)/10 if r == 12 else THETAS:
                overlap = abs(ghz_local_overlap(right,r,theta))
                _save(data/f'c10_GHZ_theta={theta:.1f}PI_r={r}_L=24.npy',np.array([24*overlap]))
            if r == 12: main_lambda,main_hs,main_c = lam,hs,abs(ghz_local_overlap(right,r,.9))
            del left,right
    if selected & {'main','cutoff'}:
        for theta in THETAS:
            curve = _trajectory(lambda: ghz_state(24,theta,np.complex128),24,np.arange(101),
                                work/f'ghz_main_theta{theta}',tau=.65,hx=.9,hz=.8)
            _save(data/f'fidelity_GHZ_L=24_theta={theta:g}pi_ell=4_tau=0.65_hx=0.9_hz=0.8.npy',
                  1-curve[:,1]**2/2)
    if 'finite_size' in selected:
        haar = []
        time_averages = []
        for L in SIZES:
            curve = _trajectory(lambda: ghz_state(L,.9,np.complex128),L,np.arange(301),
                                work/f'finite_size_L{L}',tau=.65,hx=.9,hz=.8)
            _save(data/f'bures_purity_ghz_theta0p9pi_L{L}_ell4_t300_tau0p65_hx0p9_hz0p8_J1.npy',curve)
            window = (curve[:,0] >= 150) & (curve[:,0] <= 300)
            time_averages.append(np.mean(curve[window,1]))
            haar.append(_haar(L,work,seed))
        haar = np.asarray(haar); _save(data/'bures_plateau_haar_sector_ell4.npy',haar)
        gamma = -np.log(abs(main_lambda)); amplitude = 2*main_hs*main_c
        time_averages = np.asarray(time_averages)
        # Columns: L, t_star, mean D(t) over integer times 150 through 300.
        crossing = np.column_stack((haar[:,0],np.log(amplitude/time_averages)/gamma,
                                    time_averages))
        _save(data/'bures_time_average_rp_crossing_theta0p9pi_ell4_r12.npy',crossing)
    if 'parameters' in selected:
        for hx in (1.09,1.18,1.27):
            for hz in (.4,.5,.6,.7,.8):
                curve = _trajectory(lambda: ghz_state(24,1.,np.complex128),24,np.arange(101),
                                    work/f'parameters_hx{hx}_hz{hz}',tau=.55,hx=hx,hz=hz)
                _save(data/f'fidelity_GHZ_L=24_theta=1.0pi_ell=4_tau=0.55_hx={hx}_hz={hz}.npy',
                      1-curve[:,1]**2/2)
                lam,left,right = _mode(12,.55,hx,hz,work,seed)
                amplitude = 2*varrho_hs_norm(left,12,4)*abs(ghz_local_overlap(right,12,1.))
                t = np.arange(1,101)
                _save(data/f'bures_rp_GHZ_theta=1.0pi_r=12_ell=4_tmax=100_tau=0.55_hx={hx}_hz={hz}_J=1.npy',
                      np.column_stack((t,amplitude*abs(lam)**t)))
                del left,right
    if 'prethermal' in selected:
        lam,left,right = _mode(12,.45,.9,.8,work,seed,tolerance=1e-11)
        hs = varrho_hs_norm(left,12,4); del left
        beta_grid = np.unique(np.r_[np.linspace(0,np.pi/2,801),BETAS])
        initial = np.array([initial_bures_distance(4,beta,ALPHA) for beta in beta_grid])
        overlaps = np.empty(len(beta_grid))
        for i,beta in enumerate(beta_grid):
            overlaps[i] = abs(rp_overlap(right,12,beta,ALPHA))
            if i % 100 == 0: print(f'Prethermal overlap grid: {i}/{len(beta_grid)}',flush=True)
        del right
        _save(data/'bures_t0_weighted_graph_alpha=1.0471975512_ell=4_beta=0-pi2.npy',
              np.column_stack((beta_grid,initial)))
        _save(data/'abs_c10_weighted_graph_alpha=1.0471975512_r=12_beta=0-pi2_tau=0.45_hx=0.9_hz=0.8_J=1.npy',
              np.column_stack((beta_grid,overlaps)))
        t = np.arange(1,200001)
        for beta, t_max in zip(BETAS, (200000, 142577, 100000)):
            times = np.unique(np.r_[
                np.arange(101), np.arange(200, 10001, 100),
                np.arange(10500, t_max+1, 500),
                np.rint(10.0**(np.arange(101, int(50*np.log10(t_max))+1)/50)),
                [7173] if beta == 0 else [], t_max,
            ]).astype(int)
            amplitude = 2*hs*overlaps[np.flatnonzero(beta_grid == beta)[0]]
            _save(data/f'bures_rp_weighted_graph_beta={beta}_alpha=1.0471975512_r=12_ell=4_tmax=200000_tau=0.45_hx=0.9_hz=0.8_J=1.npy',
                  np.column_stack((t,amplitude*abs(lam)**t)))
            curve = _trajectory(lambda: prepare_state(24,beta,ALPHA),24,times,
                                work/f'prethermal_beta{beta}',tau=.45,hx=.9,hz=.8)
            _save(data/f'bures_weighted_graph_L=24_beta={beta}_{PRETHERMAL_TAG}.npy',curve[:,:2])
    files = [data/name for name in required_files(selected)]
    _save_json(work/'last_run.json',dict(groups=sorted(selected),seed=seed,
               frame='physical U=Ux Uz',outputs=[path.name for path in files]))
    return files
