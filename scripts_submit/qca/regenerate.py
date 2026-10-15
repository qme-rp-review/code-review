#!/usr/bin/env python3
"""Recalculate the QCA data used by the active manuscript and SM figures.

Run from any directory. The ``all`` stage performs the RP eigensolves,
constructs RP curves, and runs Monte Carlo for every plotted initial state.
The Monte Carlo calculations are computationally expensive. Original producer
scripts specify the default seeds retained here. Their exact historical
command-line arguments have not been confirmed for the supplied arrays;
point-for-point reproduction requires matching all sampling settings too.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parents[1] / "data_submit"
STAGES = ("spectra", "rp", "monte-carlo")
SOURCE_DEFAULT_SEEDS = {
    "spectra": 2026080102, "ti": 2026080309, "defect": 2026080502,
    "random": 2026081002, "periodic": 2026081202,
}


def jobs(data_dir: Path, *, stage: str, workers: int, seed: int | None):
    """Yield independent command-line programs in dependency order."""
    data_dir = data_dir.resolve()
    auxiliary = data_dir / "qca"
    output = ["--output-dir", str(data_dir)]

    def run_seed(family: str, offset: int = 0) -> str:
        return str(SOURCE_DEFAULT_SEEDS[family] if seed is None else seed + offset)
    if stage == "all":
        for part in STAGES:
            yield from jobs(data_dir, stage=part, workers=workers, seed=seed)
    elif stage == "spectra":
        # Four small momenta determine D; r=15,...,19 check cutoff convergence.
        for support in (13, 15, 16, 17, 18, 19):
            argv = ["--r", str(support), "--dk-pi", "1", "--small-dk", "0.04",
                    "--save-mode", "--seed", run_seed("spectra"), "--output-dir", str(auxiliary)]
            if support >= 15:
                argv.append("--small-k-only")
            yield "compute_dominant_rp_matrix_free.py", argv
    elif stage == "rp":
        for support in (13, 15, 16, 17, 18, 19):
            yield "compute_diffusion.py", ["--spectrum", str(auxiliary / f"rp_z_r{support}.npy"), *output]

        def inputs(support: int, diffusion: bool = False):
            argv = ["--spectrum", str(auxiliary / f"rp_z_r{support}.npy"),
                    "--mode", str(auxiliary / f"rp_z_k0_vectors_r{support}.npy")]
            if diffusion:
                argv += ["--diffusion-data", str(data_dir / f"rp_diffusion_r{support}.npy")]
            return argv

        for support in range(15, 20):
            for magnetization in (0.8, 0.6):
                yield "compute_ti_diagonal_rp.py", ["--m", str(magnetization), "--t-max", "15", *inputs(support), *output]
            for magnetization in (0.7, 0.85, 1):
                yield "compute_tsb_diagonal_rp.py", ["--m", str(magnetization), "--defect-sites", "0", "1", "2",
                                                    "--t-max", "20", *inputs(support, True), *output]
        for magnetization in (0.4, 0.5, 0.6):
            yield "compute_iid_diagonal_random_sign_rp.py", ["--m", str(magnetization), "--t-max", "20",
                                                           *inputs(13, True), *output]
        yield "compute_point_defect_linf_saddle.py", ["--center", "0", "--t-max", "200", *inputs(13),
                                                     "--diffusion", str(data_dir / "rp_diffusion_r13.npy"), *output]
        yield "compute_periodic_point_overlap.py", ["--mode", str(auxiliary / "rp_z_k0_vectors_r13.npy"), *output]
    elif stage == "monte-carlo":
        common = ["--replicates", str(16), "--samples", str(2**24),
                  "--workers", str(workers), *output]
        ti_common = common.copy()
        # Both archived TI states match the original 16 x 2**23 sampling.
        ti_common[ti_common.index("--samples") + 1] = str(2**23)
        for index, magnetization in enumerate((0.8, 0.6)):
            yield "simulate_ti_diagonal_dhs.py", ["--m", str(magnetization), "--t-max", str(15),
                                                "--seed", run_seed("ti", 1000 + index), *ti_common]
        defect_common = common.copy()
        # All three archived defect states match 32 x 2**28 sampling at t=0.
        defect_common[defect_common.index("--replicates") + 1] = str(32)
        defect_common[defect_common.index("--samples") + 1] = str(2**28)
        for index, magnetization in enumerate((0.7, 0.85, 1)):
            yield "simulate_tsb_diagonal_dhs.py", ["--m", str(magnetization), "--defect-sites", "0", "1", "2",
                                                 "--t-max", str(20), "--seed", run_seed("defect", 2000 + index), *defect_common]
        for index, magnetization in enumerate((0.4, 0.5, 0.6)):
            yield "simulate_iid_random_sign_diagonal_dhs.py", ["--m", str(magnetization),
                "--t-max", str(20), "--realizations", str(2**10),
                "--samples-per-group", str(2**23), "--workers", str(workers),
                "--seed", run_seed("random", 3000 + index), *output]
        for period in range(2, 13):
            yield "simulate_periodic_point_defect_diagonal_dhs.py", ["--period-cells", str(period), "--center", "0",
                "--t-max", str(20), "--replicates", str(16),
                "--samples", str(2**28), "--workers", str(workers),
                "--seed", run_seed("periodic", 4000 + period), *output]


def regenerate(data_dir: str | Path = DEFAULT_DATA, *, stage: str = "all",
               workers: int = 1, seed: int | None = None, dry_run: bool = False) -> dict:
    """Recalculate arrays in data_dir; return commands and timing metadata.

    Monte Carlo calculations always use the full sampling settings below.
    """
    data_dir = Path(data_dir).resolve()
    commands = [[sys.executable, str(HERE / script), *argv]
                for script, argv in jobs(data_dir, stage=stage, workers=workers, seed=seed)]
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "stage": stage,
        "seed_override": seed, "source_default_seeds": SOURCE_DEFAULT_SEEDS,
        "python": sys.version, "historical_MC_command_lines_confirmed": False,
        "commands": commands, "completed": [],
    }
    if dry_run:
        return metadata
    data_dir.mkdir(parents=True, exist_ok=True)
    log_dir = data_dir / "qca"
    log_dir.mkdir(exist_ok=True)
    log = log_dir / f"run_{stage}.json"
    for index, command in enumerate(commands):
        log.write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"QCA {stage}: calculation {index + 1}/{len(commands)} ({Path(command[1]).name})", flush=True)
        started = time.monotonic()
        subprocess.run(command, check=True)
        metadata["completed"].append({"index": index, "elapsed_seconds": time.monotonic() - started})
    log.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata
