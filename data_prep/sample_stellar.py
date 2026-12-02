"""Draw the labelled APOGEE train/test sample used by the stellar-parameter probe.

Reads the APOGEE (SDSS-II) HDF5 files, keeps spectra with finite ASPCAP `teff`,
`logg` and `fe_h`, draws `--limit` of them at random, and splits that sample into
train and test files. The files carry `TEFF`, `LOGG`, `FEH` plus the spectrum arrays,
so `downstream.embed` reads them directly. The reported results average five runs
that use `--seed 43` to `--seed 47`.

Usage:
    python -m data_prep.sample_apogee --root $DATA/apogee_sdss_ii --save-dir $DATA/apogee_probe_s43 --seed 43
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

SPECTRUM_KEYS = ["spectrum_flux", "spectrum_lambda", "spectrum_ivar", "spectrum_lsf_sigma", "spectrum_mask"]
LABELS = {"TEFF": "teff", "LOGG": "logg", "FEH": "fe_h"}


def sample(root, save_dir, limit=12500, test_fraction=0.2, seed=43):
    files = sorted(str(p) for p in Path(root).rglob("*.hdf5")) + sorted(str(p) for p in Path(root).rglob("*.h5"))
    if not files:
        raise FileNotFoundError(f"no HDF5 files under {root}")

    file_idx, row_idx, labels = [], [], {k: [] for k in LABELS}
    for i, path in enumerate(files):
        with h5py.File(path, "r") as f:
            cols = {k: f[v][:].astype(np.float32) for k, v in LABELS.items()}
        ok = np.isfinite(np.stack(list(cols.values()), 1)).all(1)
        rows = np.where(ok)[0]
        file_idx.append(np.full(len(rows), i))
        row_idx.append(rows)
        for k in LABELS:
            labels[k].append(cols[k][rows])
    file_idx, row_idx = np.concatenate(file_idx), np.concatenate(row_idx)
    labels = {k: np.concatenate(v) for k, v in labels.items()}
    print(f"{len(row_idx)} APOGEE spectra with finite labels")

    rng = np.random.default_rng(seed)
    chosen = rng.permutation(len(row_idx))[:limit]
    n_test = int(len(chosen) * test_fraction)
    splits = {"test": np.sort(chosen[:n_test]), "train": np.sort(chosen[n_test:])}

    with h5py.File(files[0], "r") as f:
        length = f["spectrum_flux"].shape[1]
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    for name, sel in splits.items():
        out_path = Path(save_dir) / f"apogee_{name}.hdf5"
        with h5py.File(out_path, "w") as out:
            dsets = {k: out.create_dataset(k, (len(sel), length), dtype=bool if k == "spectrum_mask" else np.float32)
                     for k in SPECTRUM_KEYS}
            for k in LABELS:
                out[k] = labels[k][sel]
            for i in np.unique(file_idx[sel]):
                out_rows = np.where(file_idx[sel] == i)[0]
                local = row_idx[sel][out_rows]
                order = np.argsort(local)
                with h5py.File(files[i], "r") as f:
                    for k in SPECTRUM_KEYS:
                        if k in f:
                            dsets[k][out_rows[order].tolist()] = f[k][local[order].tolist()][:, :length]
        print(f"wrote {out_path} ({len(sel)} spectra)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--save-dir", required=True)
    p.add_argument("--limit", type=int, default=12500)
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=43)
    a = p.parse_args()
    sample(a.root, a.save_dir, a.limit, a.test_fraction, a.seed)
