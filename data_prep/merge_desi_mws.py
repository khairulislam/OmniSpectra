"""Cross-match DESI EDR spectra with the MWS SP-pipeline stellar catalog.

Labels come from `mwsall-pix-fuji.fits` (DESI EDR MWS value-added catalog,
https://data.desi.lbl.gov/public/edr/vac/edr/mws/fuji/v1.0/mwsall-pix-fuji.fits):
FERRE-derived `TEFF`, `LOGG`, `FEH`. Rows are kept when `RVS_WARN == 0` and the
labels are physical (`TEFF > 2000`, `LOGG > -1`, `FEH > -5`; FERRE writes 0 for
failed fits). Matching is on `TARGETID`, and the first catalog row wins for
duplicates. The matched spectra are split at random into train and test files.

Usage:
    python -m data_prep.merge_desi_mws --desi-root $DATA/desi --mws-fits mwsall-pix-fuji.fits \
        --save-dir $DATA/merged_desi_mws
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from astropy.table import Table

from data_prep.desi import scan_targetids, spectrum_length, write_spectra

LABELS = ["TEFF", "LOGG", "FEH"]


def load_labels(mws_fits):
    t = Table.read(mws_fits)
    t = t[np.asarray(t["RVS_WARN"]) == 0]
    ids = np.asarray(t["TARGETID"], dtype=np.int64)
    labels = {k: np.asarray(t[k], dtype=np.float32) for k in LABELS}
    physical = (np.isfinite(labels["TEFF"]) & (labels["TEFF"] > 2000)
                & np.isfinite(labels["LOGG"]) & (labels["LOGG"] > -1.0)
                & np.isfinite(labels["FEH"]) & (labels["FEH"] > -5.0))
    return ids[physical], {k: v[physical] for k, v in labels.items()}


def merge(desi_root, mws_fits, save_dir, test_fraction=0.2, seed=42):
    files, file_idx, row_idx, desi_ids = scan_targetids(desi_root)
    mws_ids, labels = load_labels(mws_fits)

    mws_ids, first = np.unique(mws_ids, return_index=True)       # first catalog row per TARGETID
    labels = {k: v[first] for k, v in labels.items()}
    keep_desi = np.where(np.isin(desi_ids, mws_ids))[0]
    keep_desi = keep_desi[np.unique(desi_ids[keep_desi], return_index=True)[1]]
    tid = desi_ids[keep_desi]
    lab_row = np.searchsorted(mws_ids, tid)
    print(f"{len(tid)} DESI spectra with a good MWS label")

    order = np.random.default_rng(seed).permutation(len(tid))
    n_test = int(len(tid) * test_fraction)
    splits = {"test": np.sort(order[:n_test]), "train": np.sort(order[n_test:])}

    length = spectrum_length(files[0])
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        out_path = Path(save_dir) / f"desi_mws_{name}.hdf5"
        with h5py.File(out_path, "w") as out:
            out["TARGETID"] = tid[rows]
            for k in LABELS:
                out[k] = labels[k][lab_row[rows]]
            write_spectra(out, files, file_idx[keep_desi][rows], row_idx[keep_desi][rows], length, f"write {name}")
        print(f"wrote {out_path} ({len(rows)} spectra)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--desi-root", required=True)
    p.add_argument("--mws-fits", required=True)
    p.add_argument("--save-dir", required=True)
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    merge(a.desi_root, a.mws_fits, a.save_dir, a.test_fraction, a.seed)
