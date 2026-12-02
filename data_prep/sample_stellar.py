"""Draw the labelled train/test sample for the APOGEE and GALAH stellar-parameter probes.

Reads the survey's HDF5 files and keeps spectra with finite `teff`, `logg` and `fe_h`
(GALAH also needs `flag_sp == 0` and `flag_fe_h == 0`). It draws `--limit` of them at
random, splits the draw into train and test files, and writes `TEFF`, `LOGG`, `FEH`
plus the spectrum arrays, so `downstream.embed` reads the files directly. GALAH
`spectrum_lsf_sigma` is converted from velocity (m/s) to Angstrom, as in the
pretraining reader. The same `--seed` always gives the same sample and split; the APOGEE
results average five runs, `--seed 43` to `--seed 47`.

Usage:
    python -m data_prep.sample_stellar --survey apogee --root $DATA/apogee_sdss_ii \
        --save-dir $DATA/apogee_probe_s43 --seed 43
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

SPEED_OF_LIGHT_M_S = 3e8
LABELS = {"TEFF": "teff", "LOGG": "logg", "FEH": "fe_h"}
SURVEYS = {
    "apogee": dict(spectrum=["spectrum_flux", "spectrum_lambda", "spectrum_ivar", "spectrum_lsf_sigma", "spectrum_mask"],
                   flags=[]),
    "galah": dict(spectrum=["spectrum_flux", "spectrum_lambda", "spectrum_ivar", "spectrum_lsf_sigma"],
                  flags=["flag_sp", "flag_fe_h"]),
}


def _dtype(key):
    return bool if key == "spectrum_mask" else np.float32


def sample(survey, root, save_dir, limit=12500, test_fraction=0.2, seed=43):
    spec = SURVEYS[survey]
    files = sorted(str(p) for pat in ("*.hdf5", "*.h5") for p in Path(root).rglob(pat))
    if not files:
        raise FileNotFoundError(f"no HDF5 files under {root}")

    file_idx, row_idx, labels = [], [], {k: [] for k in LABELS}
    for i, path in enumerate(files):
        with h5py.File(path, "r") as f:
            cols = {k: f[v][:].astype(np.float32) for k, v in LABELS.items()}
            ok = np.isfinite(np.stack(list(cols.values()), 1)).all(1)
            for flag in spec["flags"]:
                ok &= f[flag][:] == 0
        rows = np.where(ok)[0]
        file_idx.append(np.full(len(rows), i))
        row_idx.append(rows)
        for k in LABELS:
            labels[k].append(cols[k][rows])
    file_idx, row_idx = np.concatenate(file_idx), np.concatenate(row_idx)
    labels = {k: np.concatenate(v) for k, v in labels.items()}
    print(f"{len(row_idx)} {survey} spectra with usable labels")

    chosen = np.random.default_rng(seed).permutation(len(row_idx))[:limit]
    n_test = int(len(chosen) * test_fraction)
    splits = {"test": np.sort(chosen[:n_test]), "train": np.sort(chosen[n_test:])}

    with h5py.File(files[0], "r") as f:
        length = f["spectrum_flux"].shape[1]
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    for name, sel in splits.items():
        out_path = Path(save_dir) / f"{survey}_{name}.hdf5"
        with h5py.File(out_path, "w") as out:
            dsets = {k: out.create_dataset(k, (len(sel), length), dtype=_dtype(k)) for k in spec["spectrum"]}
            for k in LABELS:
                out[k] = labels[k][sel]
            for i in np.unique(file_idx[sel]):
                out_rows = np.where(file_idx[sel] == i)[0]
                local = row_idx[sel][out_rows]
                order = np.argsort(local)
                with h5py.File(files[i], "r") as f:
                    data = {k: f[k][local[order].tolist()][:, :length] for k in spec["spectrum"] if k in f}
                if survey == "galah":
                    sigma_v = np.clip(data["spectrum_lsf_sigma"], 0.0, None)
                    data["spectrum_lsf_sigma"] = sigma_v / SPEED_OF_LIGHT_M_S * data["spectrum_lambda"]
                for k, v in data.items():
                    dsets[k][out_rows[order].tolist()] = v
        print(f"wrote {out_path} ({len(sel)} spectra)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--survey", required=True, choices=sorted(SURVEYS))
    p.add_argument("--root", required=True)
    p.add_argument("--save-dir", required=True)
    p.add_argument("--limit", type=int, default=12500)
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=43)
    a = p.parse_args()
    sample(a.survey, a.root, a.save_dir, a.limit, a.test_fraction, a.seed)
