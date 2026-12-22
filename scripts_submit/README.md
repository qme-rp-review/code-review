# Reproduce the figures

Use Python 3.11–3.13. Keep `scripts_submit/`, `data_submit/`, and
`figures_submit/` together. From their parent directory, run:

```sh
python -m pip install -r scripts_submit/requirements.txt
python scripts_submit/main.py
```

The eleven numerical figures are saved in `figures_submit/`. They include
`fig_strong_QME.pdf` for the numerical panel of Fig. 4 and
`fig_KI_disorder_leading.pdf` for Fig. SM-5.

To recalculate the data:

```sh
python scripts_submit/main.py --recompute
```

Recalculated data is saved in `data_submit/recomputed/` and used for plotting.
This command can reuse checkpoints from an earlier run in that directory.

Calculation caches are not distributed. On a fresh clone, `--recompute`
starts from scratch; it does not use the supplied figure data as calculation
inputs. Later runs can resume from checkpoints created on the same machine.

The included `.gitignore` files exclude recalculation directories, checkpoints,
and Python/Numba caches from Git. Include these hidden files when copying the
submission folders to the repository. They do not untrack files already in Git;
check the staged file list before publishing. The supplied figure data remains
available for plotting without recalculation.

Full recalculation can take days and requires several GB of RAM and about
10 GB for checkpoints.
