import math

import pytest
import torch

from models.omnispectra import OmniSpectra, PositionalEncoding

TINY = dict(
    encoder_embed_dim=24, encoder_num_heads=3, num_encoder_layers=1,
    decoder_embed_dim=16, decoder_num_heads=4, num_decoder_layers=1,
)


def make_batch(B=2, T=6, P=8):
    g = torch.Generator().manual_seed(0)
    lam = torch.linspace(3600, 9800, T * P).view(1, T, P).expand(B, T, P).contiguous()
    return dict(
        patches=torch.randn(B, T, P, 1, generator=g),
        pixel_valid=torch.ones(B, T, P, dtype=torch.bool),
        patch_valid=torch.ones(B, T, dtype=torch.bool),
        spectrum_lambda=lam,
        spectrum_lsf_sigma=torch.full((B, T, P), 1.5),
        target_ivar=torch.rand(B, T, P, generator=g) + 0.1,
    )


def test_log_lambda_coordinate_is_log_ratio_to_anchor():
    encoding = PositionalEncoding(embed_dim=8, mode="log_lambda", anchor_angstrom=5500.0)
    coord = encoding.coord(torch.log(torch.tensor([2750.0, 5500.0, 11000.0])))
    assert torch.allclose(coord, torch.tensor([-math.log(2), 0.0, math.log(2)]), atol=1e-6)


def test_log_lambda_code_is_grid_invariant():
    """The same wavelength maps to the same code regardless of pixel density."""
    encoding = PositionalEncoding(embed_dim=8, mode="log_lambda")
    coarse = torch.full((1, 1, 4), 6563.0)
    fine = torch.full((1, 1, 32), 6563.0)
    assert torch.allclose(encoding(coarse), encoding(fine))


def test_hybrid_uses_rope_and_index_does_not():
    assert OmniSpectra(**TINY, pos_encoding="log_lambda_hybrid").use_rope_pos
    index_model = OmniSpectra(**TINY, pos_encoding="index")
    assert not index_model.use_rope_pos
    assert index_model.encoder_pos_enc.mode == "index"


@pytest.mark.parametrize("kwargs", [
    {},
    dict(patcher_mode="linear"),
    dict(pos_encoding="index"),
    dict(use_implicit_decoder=False),
    dict(use_lsf_bandlimited_decoder=False),
])
def test_forward_and_training_step(kwargs):
    model = OmniSpectra(**TINY, **kwargs)
    model.log = lambda *a, **k: None
    batch = make_batch()
    out = model(batch, return_recon=True)
    assert out["embedding"].shape == (2, 24)
    assert out["reconstructions"].shape == (2, 6, 8, 1)
    loss = model.shared_step(batch, "train")
    assert torch.isfinite(loss)
    loss.backward()


def test_invalid_choices_raise():
    with pytest.raises(ValueError):
        OmniSpectra(**TINY, pos_encoding="none")
    with pytest.raises(ValueError):
        OmniSpectra(**TINY, patcher_mode="flatten")
