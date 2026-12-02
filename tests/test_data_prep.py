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
    from data_prep.sample_stellar import sample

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

    sample("apogee", str(root), str(tmp_path / "out"), limit=40, test_fraction=0.25, seed=1)
    total = 0
    for split, size in (("train", 30), ("test", 10)):
        with h5py.File(tmp_path / "out" / f"apogee_{split}.hdf5") as f:
            assert len(f["TEFF"]) == size
            assert (f["TEFF"][:] == f["spectrum_flux"][:, 0] + 4000).all()
            assert np.isfinite(f["TEFF"][:]).all()
            total += size
    assert total == 40


def test_ssfr_label_is_log10_ssfr_over_surviving_mass():
    from data_prep.merge_provabgs_desi import derive_labels

    rng = np.random.default_rng(0)
    log_mstar = rng.uniform(8.5, 12.0, 50)
    ssfr = rng.uniform(-13.0, -8.5, 50)
    z_mw = 10 ** rng.uniform(-3.5, -1.5, 50)
    labels = derive_labels(10 ** (ssfr + log_mstar), z_mw, log_mstar)
    np.testing.assert_allclose(labels["sSFR"], ssfr, atol=1e-10)
    np.testing.assert_allclose(labels["Z_MW"], np.log(z_mw))


def test_merge_provabgs_desi_aligns_labels_spectra_and_split(tmp_path):
    from data_prep.merge_provabgs_desi import merge

    L = 8
    desi = tmp_path / "desi"
    desi.mkdir()
    for n, start in enumerate([100, 300]):
        ids = np.arange(start, start + 10)
        with h5py.File(desi / f"p{n}.hdf5", "w") as f:
            f["TARGETID"] = ids
            f["spectrum_flux"] = np.tile(ids[:, None].astype("float32"), (1, L))
            for k in ("spectrum_lambda", "spectrum_ivar", "spectrum_lsf_sigma"):
                f[k] = np.ones((10, L), "float32")
            f["spectrum_mask"] = np.zeros((10, L), bool)
            f["SPECTYPE"] = np.array([b"GALAXY"] * 10)
            f["OBJTYPE"] = np.array([b"TGT"] * 10)

    ids = np.array([105, 100, 307, 999, 301, 102])                   # 999 has no spectrum
    Table({"TARGETID": ids, "Z_HP": ids / 1000.0, "MAG_G": np.ones(6), "MAG_R": np.ones(6), "MAG_Z": np.ones(6),
           "PROVABGS_LOGMSTAR_BF": np.where(ids == 102, -1.0, 10.0),  # 102 has an invalid mass
           "PROVABGS_THETA_BF": np.zeros((6, 12))}).write(tmp_path / "cat.fits")

    def fake_best_fit(thetas, zreds, disable_progress=False):
        return np.full(len(zreds), 0.02), zreds * 10, np.full(len(zreds), 10.0 ** 1.0)

    kw = dict(test_fraction=0.4, seed=3, best_fit=fake_best_fit)
    merge(str(desi), str(tmp_path / "cat.fits"), str(tmp_path / "a"), **kw)
    merge(str(desi), str(tmp_path / "cat.fits"), str(tmp_path / "b"), **kw)

    seen = []
    for split in ("train", "test"):
        with h5py.File(tmp_path / "a" / f"provabgs_{split}_merged_desi.hdf5") as f:
            tid = f["TARGETID"][:]
            assert (f["spectrum_flux"][:, 0] == tid).all()           # spectrum belongs to its label row
            assert np.allclose(f["Z_HP"][:], tid / 1000.0)
            assert np.allclose(f["sSFR"][:], 1.0 - 10.0)             # log10(10) - LOG_MSTAR(10)
            seen += tid.tolist()
        with h5py.File(tmp_path / "a" / f"provabgs_{split}_merged_desi.hdf5") as fa, \
                h5py.File(tmp_path / "b" / f"provabgs_{split}_merged_desi.hdf5") as fb:
            assert (fa["TARGETID"][:] == fb["TARGETID"][:]).all()    # same seed, same split
    assert sorted(seen) == [100, 105, 301, 307]


def _write_galah(root, n=40, L=8):
    root.mkdir()
    ids = np.arange(n)
    teff = ids.astype("float32") + 4000
    with h5py.File(root / "g.hdf5", "w") as f:
        f["teff"], f["logg"], f["fe_h"] = teff, np.full(n, 4.0, "float32"), np.full(n, 0.0, "float32")
        f["flag_sp"] = (ids % 10 == 3).astype("int32")              # flagged rows must be dropped
        f["flag_fe_h"] = np.zeros(n, "int32")
        f["spectrum_flux"] = np.tile(ids[:, None].astype("float32"), (1, L))
        f["spectrum_lambda"] = np.full((n, L), 6000.0, "float32")
        f["spectrum_ivar"] = np.ones((n, L), "float32")
        f["spectrum_lsf_sigma"] = np.full((n, L), 3e5, "float32")   # velocity sigma [m/s]
        f["spectrum_lsf_sigma"][0, 0] = -1.0                        # failed fit is clamped to 0


def test_sample_galah_filters_flags_and_converts_lsf(tmp_path):
    from data_prep.sample_stellar import sample

    _write_galah(tmp_path / "galah")
    sample("galah", str(tmp_path / "galah"), str(tmp_path / "out"), limit=100, test_fraction=0.25, seed=0)
    seen = []
    for split in ("train", "test"):
        with h5py.File(tmp_path / "out" / f"galah_{split}.hdf5") as f:
            flux0 = f["spectrum_flux"][:, 0]
            seen += flux0.astype(int).tolist()
            assert (f["TEFF"][:] == flux0 + 4000).all()
            assert "spectrum_mask" not in f
            lsf = f["spectrum_lsf_sigma"][:]
            assert np.allclose(lsf[lsf > 0], 3e5 / 3e8 * 6000.0)   # 6 Angstrom
    assert sorted(seen) == [i for i in range(40) if i % 10 != 3]


def test_sample_is_reproducible_given_seed(tmp_path):
    from data_prep.sample_stellar import sample

    _write_galah(tmp_path / "galah")
    for name, seed in (("a", 5), ("b", 5), ("c", 6)):
        sample("galah", str(tmp_path / "galah"), str(tmp_path / name), limit=20, test_fraction=0.25, seed=seed)

    def tids(name):
        with h5py.File(tmp_path / name / "galah_train.hdf5") as f:
            return f["TEFF"][:].tolist()

    assert tids("a") == tids("b")
    assert tids("a") != tids("c")
