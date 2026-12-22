# Code and data for Quantum Many-Body Mpemba Effect through Ruelle–Pollicott Resonances

Shion Yamashika and Ryusuke Hamazaki  
[arXiv:2603.11788](https://arxiv.org/abs/2603.11788)

This repository contains the current manuscript's numerical scripts, supplied
data, and numerical figures. It supports plotting the supplied data and
recalculating all data from scratch before plotting.

## Download and install

Use Python 3.11–3.13 and Git LFS. Install Git LFS before cloning, or run
`git lfs pull` after installing it to download the NumPy arrays.

```sh
git lfs install
git clone https://github.com/qme-rp-review/code-review.git
cd code-review
git lfs pull
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS/Linux or
`.venv\Scripts\activate` on Windows, then install the dependencies:

```sh
python -m pip install -r requirements.txt
```

Run the following commands from the repository root.

## Plot the supplied data

```sh
python scripts_submit/main.py
```

This reads `data_submit/` and writes all eleven numerical figure PDFs to
`figures_submit/`, including `fig_KI_disorder_leading.pdf` for Fig. SM-5.

## Recalculate all data and plot

```sh
python scripts_submit/main.py --recompute
```

This calculates the kicked-Ising, quantum automaton circuit, and free-fermion
data in sequence, saves the results to `data_submit/recomputed/`, and plots
only those recalculated results into `figures_submit/`. It does not use the
supplied arrays as inputs to the physics calculations.

Calculation caches are not included in this repository. The first run after
cloning starts from scratch. Kicked-Ising checkpoints created during a run
allow later runs on that machine to resume interrupted calculations.
Recalculated data and caches are excluded from Git.

Full recalculation can take days and requires several GB of RAM and about
10 GB for checkpoints. Recalculation overwrites the figure PDFs; the supplied
data in `data_submit/` is retained. Monte Carlo results have statistical
uncertainty, and exact agreement with every supplied data point is not
expected without matching the original random sampling settings.

## Repository contents

- `scripts_submit/main.py`: entry point for both workflows.
- `scripts_submit/plot_figures.py`: figure generation.
- `scripts_submit/kicked_ising/`: resonances, exact state evolution, and initial-state calculations.
- `scripts_submit/qca/`: quantum automaton circuit resonances and Monte Carlo calculations.
- `scripts_submit/free_fermion/`: calculations in the thermodynamic limit.
- `data_submit/`: supplied numerical arrays, stored with Git LFS.
- `figures_submit/`: eleven numerical figure PDFs.
- `requirements.txt`: pinned dependencies, also provided in `scripts_submit/`.

Keep the three submission folders together: paths are resolved relative to
`scripts_submit/main.py`, so no machine-specific paths are needed.

## License

The code in `scripts_submit/` is licensed under the [MIT License](LICENSE).
The license applies only to the code in that directory.

## Contact

Shion Yamashika  
shion.yamashika@uec.ac.jp
