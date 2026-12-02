import h5py
import numpy as np
import pytest
import torch

from downstream import embed, probe
from downstream.metrics import outlier_rate, regression_metrics, sigma_mad
from models.omnispectra import OmniSpectra

TINY = dict(
    encoder_embed_dim=24, encoder_num_heads=3, num_encoder_layers=1,
    decoder_embed_dim=16, decoder_num_heads=4, num_decoder_layers=1,
)


def write_spectra(path, n, seed):
    rng = np.random.default_rng(seed)
    L = 640
    z = rng.uniform(0.05, 0.5, n).astype("float32")
    with h5py.File(path, "w") as f:
        f["spectrum_flux"] = rng.normal(1.0, 0.1, (n, L)).astype("float32")
        f["spectrum_lambda"] = np.tile(np.linspace(3600, 9800, L), (n, 1)).astype("float32")
        f["spectrum_ivar"] = np.full((n, L), 4.0, "float32")
        f["spectrum_mask"] = np.zeros((n, L), bool)
        f["spectrum_lsf_sigma"] = np.full((n, L), 1.5, "float32")
        f["Z_HP"] = z


def test_metrics_perfect_and_outliers():
    z = np.linspace(0.1, 1.0, 200)
    assert regression_metrics(z, z, relative=True)["sigma_mad"] == 0.0
    pred = z.copy()
    pred[:10] += 1.0
    assert outlier_rate(z, pred) == pytest.approx(5.0)
    assert sigma_mad(z, pred, relative=True) == 0.0


def test_embed_then_probe_end_to_end(tmp_path):
    ckpt = tmp_path / "tiny.ckpt"
    trainer_model = OmniSpectra(**TINY)
    torch.save({"state_dict": trainer_model.state_dict(), "hyper_parameters": dict(trainer_model.hparams),
                "pytorch-lightning_version": "2.0.0"}, ckpt)

    for name, n, seed in [("train", 40, 0), ("test", 16, 1)]:
        write_spectra(tmp_path / f"{name}.hdf5", n, seed)
    model = embed.load_encoder(str(ckpt), "cpu")
    for name in ("train", "test"):
        embed.embed_file(model, tmp_path / f"{name}.hdf5", tmp_path / f"{name}_emb.hdf5", ["Z_HP"],
                         batch_size=8, num_workers=0, max_seq_len=30, device="cpu", progress=False)

    with h5py.File(tmp_path / "train_emb.hdf5") as f:
        assert f["embeddings"].shape == (40, 30, 24)
        n_tok = f["n_tokens"][:]
        assert (n_tok == 20).all()                      # 640 pixels / P=32
        assert np.abs(f["embeddings"][0, 20:]).max() == 0.0

    results, pred, true = probe.run(
        tmp_path / "train_emb.hdf5", tmp_path / "test_emb.hdf5", ["Z_HP"], relative=True,
        epochs=2, batch_size=8, num_workers=0, device="cpu",
    )
    assert pred.shape == (16, 1) and np.isfinite(pred).all()
    assert {"r2", "sigma_mad", "outlier_pct"} <= set(results["Z_HP"])


def test_probe_ignores_padding():
    torch.manual_seed(0)
    m = probe.Probe(embed_dim=16, n_targets=1).eval()
    tokens = torch.randn(2, 10, 16)
    n = torch.tensor([6, 6])
    noisy = tokens.clone()
    noisy[:, 6:] = torch.randn(2, 4, 16) * 100
    assert torch.allclose(m(tokens, n), m(noisy, n), atol=1e-5)


def test_probe_log_target_reports_physical_units(tmp_path):
    rng = np.random.default_rng(0)

    def make(path, n):
        teff = rng.uniform(3500, 6500, n)
        with h5py.File(path, "w") as f:
            f["embeddings"] = np.zeros((n, 6, 8), "float16") + (teff[:, None, None] / 6500).astype("float16")
            f["n_tokens"] = np.full(n, 6, "int32")
            f["TEFF"] = teff

    make(tmp_path / "tr.hdf5", 64)
    make(tmp_path / "te.hdf5", 16)
    results, pred, true = probe.run(tmp_path / "tr.hdf5", tmp_path / "te.hdf5", ["TEFF"], log_targets=["TEFF"],
                                    epochs=1, batch_size=16, num_workers=0, device="cpu")
    assert (pred > 100).all()                                        # K, not log10(K)
    assert results["TEFF"]["sigma_mad"] > 1                          # physical-unit residuals


def test_probe_is_reproducible_given_seed(tmp_path):
    rng = np.random.default_rng(0)

    def make(path, n):
        z = rng.uniform(0.1, 1.0, n)
        with h5py.File(path, "w") as f:
            f["embeddings"] = (rng.normal(size=(n, 6, 8)) + z[:, None, None]).astype("float16")
            f["n_tokens"] = np.full(n, 6, "int32")
            f["Z_HP"] = z

    make(tmp_path / "tr.hdf5", 64)
    make(tmp_path / "te.hdf5", 16)
    kw = dict(epochs=2, batch_size=16, num_workers=0, device="cpu")
    _, a, _ = probe.run(tmp_path / "tr.hdf5", tmp_path / "te.hdf5", ["Z_HP"], seed=7, **kw)
    _, b, _ = probe.run(tmp_path / "tr.hdf5", tmp_path / "te.hdf5", ["Z_HP"], seed=7, **kw)
    _, c, _ = probe.run(tmp_path / "tr.hdf5", tmp_path / "te.hdf5", ["Z_HP"], seed=8, **kw)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
