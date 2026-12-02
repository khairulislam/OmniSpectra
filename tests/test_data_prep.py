import h5py
import numpy as np
from astropy.table import Table

from data_prep.merge_desi_mws import merge


def test_merge_desi_mws_pairs_each_spectrum_with_its_own_label(tmp_path):
    L = 16
    desi = tmp_path / "desi"
    desi.mkdir()
    for n, (start, count) in enumerate([(100, 6), (200, 5)]):
        ids = np.arange(start, start + count)
        with h5py.File(desi / f"part{n}.hdf5", "w") as f:
            f["TARGETID"] = ids
            f["spectrum_flux"] = np.tile(ids[:, None].astype("float32"), (1, L))   # flux encodes the id
            f["spectrum_lambda"] = np.zeros((count, L), "float32")
            f["spectrum_ivar"] = np.ones((count, L), "float32")
            f["spectrum_lsf_sigma"] = np.ones((count, L), "float32")
            f["spectrum_mask"] = np.zeros((count, L), bool)

    ids = np.array([100, 101, 102, 103, 200, 201, 202, 999, 100])      # 999 not in DESI, 100 duplicated
    catalog = Table({
        "TARGETID": ids,
        "RVS_WARN": [0, 0, 0, 1, 0, 0, 0, 0, 0],                      # 103 fails quality
        "TEFF": ids.astype("float32") + 5000, "LOGG": np.full(9, 4.0, "float32"),
        "FEH": np.full(9, -0.5, "float32"),
    })
    catalog["TEFF"][2] = 0.0                                          # 102: failed FERRE fit
    catalog["TEFF"][8] = 1.0                                          # duplicate row must lose
    catalog.write(tmp_path / "mws.fits")

    merge(str(desi), str(tmp_path / "mws.fits"), str(tmp_path / "out"), test_fraction=0.25, seed=0)

    seen = []
    for split in ("train", "test"):
        with h5py.File(tmp_path / "out" / f"desi_mws_{split}.hdf5") as f:
            tid, flux, teff = f["TARGETID"][:], f["spectrum_flux"][:], f["TEFF"][:]
            assert (flux[:, 0] == tid).all()
            assert (teff == tid + 5000).all()
            seen += tid.tolist()
    assert sorted(seen) == [100, 101, 200, 201, 202]


def test_sample_apogee_labels_follow_their_spectra(tmp_path):
    from data_prep.sample_apogee import sample

    root = tmp_path / "apogee"
    root.mkdir()
    L = 8
    for n in range(2):
        N = 30
        ids = np.arange(n * 1000, n * 1000 + N)
        teff = ids.astype("float32") + 4000
        teff[3] = np.nan                                              # unusable label
        with h5py.File(root / f"p{n}.hdf5", "w") as f:
            f["teff"], f["logg"], f["fe_h"] = teff, np.full(N, 2.0, "float32"), np.full(N, -0.1, "float32")
            f["spectrum_flux"] = np.tile(ids[:, None].astype("float32"), (1, L))
            f["spectrum_lambda"] = np.zeros((N, L), "float32")
            f["spectrum_ivar"] = np.ones((N, L), "float32")
            f["spectrum_lsf_sigma"] = np.ones((N, L), "float32")
            f["spectrum_mask"] = np.zeros((N, L), bool)

    sample(str(root), str(tmp_path / "out"), limit=40, test_fraction=0.25, seed=1)
    total = 0
    for split, size in (("train", 30), ("test", 10)):
        with h5py.File(tmp_path / "out" / f"apogee_{split}.hdf5") as f:
            assert len(f["TEFF"]) == size
            assert (f["TEFF"][:] == f["spectrum_flux"][:, 0] + 4000).all()
            assert np.isfinite(f["TEFF"][:]).all()
            total += size
    assert total == 40
