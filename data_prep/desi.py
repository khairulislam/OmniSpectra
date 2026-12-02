"""Helpers shared by the DESI cross-match scripts."""

from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

SPECTRUM_KEYS = ["spectrum_flux", "spectrum_lambda", "spectrum_ivar", "spectrum_lsf_sigma", "spectrum_mask"]


def scan_targetids(desi_root):
    """Return (files, file_idx, row_idx, targetid), one entry per DESI spectrum."""
    files = sorted(str(p) for p in Path(desi_root).rglob("*.hdf5"))
    if not files:
        raise FileNotFoundError(f"no HDF5 files under {desi_root}")
    ids, file_idx, row_idx = [], [], []
    for i, path in enumerate(tqdm(files, desc="scan DESI")):
        with h5py.File(path, "r") as f:
            t = f["TARGETID"][:]
        ids.append(t)
        file_idx.append(np.full(len(t), i))
        row_idx.append(np.arange(len(t)))
    return files, np.concatenate(file_idx), np.concatenate(row_idx), np.concatenate(ids).astype(np.int64)


def write_spectra(out, files, file_idx, row_idx, length, desc="write"):
    """Create the spectrum datasets in `out` and fill row `r` from (files[file_idx[r]], row_idx[r])."""
    n = len(file_idx)
    dsets = {k: out.create_dataset(k, (n, length), dtype=bool if k == "spectrum_mask" else np.float32)
             for k in SPECTRUM_KEYS}
    for i in tqdm(np.unique(file_idx), desc=desc):
        out_rows = np.where(file_idx == i)[0]
        local = row_idx[out_rows]
        order = np.argsort(local)
        with h5py.File(files[i], "r") as f:
            for k in SPECTRUM_KEYS:
                if k in f:
                    dsets[k][out_rows[order].tolist()] = f[k][local[order].tolist()][:, :length]


def spectrum_length(path):
    with h5py.File(path, "r") as f:
        return f["spectrum_flux"].shape[1]


def read_rows(files, file_idx, row_idx, key):
    """Read dataset `key` at (files[file_idx[r]], row_idx[r]) for every r, in that order."""
    out = None
    for i in np.unique(file_idx):
        rows = np.where(file_idx == i)[0]
        local = row_idx[rows]
        order = np.argsort(local)
        with h5py.File(files[i], "r") as f:
            data = f[key][local[order].tolist()]
        if out is None:
            out = np.empty((len(file_idx),) + data.shape[1:], dtype=data.dtype)
        out[rows[order]] = data
    return out
