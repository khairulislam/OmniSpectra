"""Cross-match DESI EDR spectra with the PROVABGS catalog and derive galaxy labels.

Matching is on `TARGETID`. The labels come from the PROVABGS best-fit SED model
(`provabgs.models.NMF`, needs `pip install provabgs`):

    Z_HP       spectroscopic redshift from the catalog
    LOG_MSTAR  PROVABGS_LOGMSTAR_BF, log10 surviving stellar mass [M_sun]
    TAGE_MW    mass-weighted stellar age [Gyr]
    Z_MW       ln of the mass-weighted metallicity
    sSFR       log10(SFR / M_*) [1/yr]

The catalog needs `TARGETID`, `Z_HP`, `MAG_G`, `MAG_R`, `MAG_Z`, `PROVABGS_LOGMSTAR_BF`
and `PROVABGS_THETA_BF`. Rows with a non-positive mass or magnitude are dropped. The
matched spectra are split at random into `provabgs_{train,test}_merged_desi.hdf5`; the
same `--seed` gives the same split.

Usage:
    python -m data_prep.merge_provabgs_desi --desi-root $DATA/desi \
        --provabgs-path provabgs.hdf5 --save-dir $DATA/provabgs_desi_merged
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from astropy.table import Table
from tqdm import tqdm

from data_prep.desi import read_rows, scan_targetids, spectrum_length, write_spectra

META_KEYS = ["SPECTYPE", "OBJTYPE"]


def derive_labels(avg_sfr, z_mw, log_mstar):
    """Regression labels from the best fit.

    avg_sfr:   NMF.avgSFR, absolute SFR averaged over the last 1 Gyr [M_sun/yr].
    z_mw:      NMF.Z_MW, mass-weighted metallicity (linear).
    log_mstar: PROVABGS_LOGMSTAR_BF. The sSFR denominator must be this surviving mass,
               not the total mass formed in PROVABGS_THETA_BF[:, 0], which is larger.
    """
    return {
        "LOG_MSTAR": np.asarray(log_mstar),
        "sSFR": np.log10(avg_sfr) - np.asarray(log_mstar),
        "Z_MW": np.log(z_mw),
    }


def best_fit_properties(thetas, zreds, disable_progress=False):
    """Z_MW, TAGE_MW and avgSFR of the PROVABGS NMF model at each galaxy's best-fit theta."""
    from provabgs import models as Models

    model = Models.NMF(burst=True, emulator=True)
    z_mw, tage_mw, avg_sfr = [], [], []
    for theta, z in tqdm(list(zip(thetas, zreds)), disable=disable_progress, desc="best fit"):
        z_mw.append(model.Z_MW(theta, zred=z))
        tage_mw.append(model.tage_MW(theta, zred=z))
        avg_sfr.append(model.avgSFR(theta, zred=z))
    return np.array(z_mw), np.array(tage_mw), np.array(avg_sfr)


def merge(desi_root, provabgs_path, save_dir, test_fraction=0.2, seed=42,
          best_fit=best_fit_properties, disable_progress=False):
    files, file_idx, row_idx, desi_ids = scan_targetids(desi_root)

    cat = Table.read(provabgs_path)
    tid = np.asarray(cat["TARGETID"], dtype=np.int64)
    keep = (np.isin(tid, desi_ids) & (np.asarray(cat["PROVABGS_LOGMSTAR_BF"]) > 0)
            & (np.asarray(cat["MAG_G"]) > 0) & (np.asarray(cat["MAG_R"]) > 0) & (np.asarray(cat["MAG_Z"]) > 0))
    cat = cat[keep]
    tid = tid[keep]
    _, first = np.unique(tid, return_index=True)                    # one catalog row per TARGETID
    cat, tid = cat[first], tid[first]
    print(f"{len(cat)} PROVABGS galaxies matched to DESI")

    z_mw, tage_mw, avg_sfr = best_fit(np.asarray(cat["PROVABGS_THETA_BF"])[:, :12],
                                      np.asarray(cat["Z_HP"]), disable_progress)
    labels = derive_labels(avg_sfr, z_mw, cat["PROVABGS_LOGMSTAR_BF"])
    labels["TAGE_MW"] = tage_mw
    labels["Z_HP"] = np.asarray(cat["Z_HP"])

    order = np.argsort(desi_ids, kind="stable")
    where = order[np.searchsorted(desi_ids[order], tid)]            # DESI row of each catalog galaxy
    f_idx, r_idx = file_idx[where], row_idx[where]

    perm = np.random.default_rng(seed).permutation(len(tid))
    n_test = int(len(tid) * test_fraction)
    splits = {"test": np.sort(perm[:n_test]), "train": np.sort(perm[n_test:])}

    length = spectrum_length(files[0])
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        out_path = Path(save_dir) / f"provabgs_{name}_merged_desi.hdf5"
        with h5py.File(out_path, "w") as out:
            out["TARGETID"] = tid[rows]
            for k, v in labels.items():
                out[k] = np.asarray(v)[rows]
            for k in META_KEYS:
                out[k] = read_rows(files, f_idx[rows], r_idx[rows], k)
            write_spectra(out, files, f_idx[rows], r_idx[rows], length, f"write {name}")
        print(f"wrote {out_path} ({len(rows)} galaxies)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--desi-root", required=True)
    p.add_argument("--provabgs-path", required=True)
    p.add_argument("--save-dir", required=True)
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--disable-progress", action="store_true")
    a = p.parse_args()
    merge(a.desi_root, a.provabgs_path, a.save_dir, a.test_fraction, a.seed, disable_progress=a.disable_progress)
