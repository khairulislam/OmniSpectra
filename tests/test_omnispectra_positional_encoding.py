import math

import torch

from models.omnispectra import OmniSpectra, PositionalEncoding


def test_linear_lambda_coordinate_is_fractional_offset():
    encoding = PositionalEncoding(embed_dim=8, mode="linear_lambda", anchor_angstrom=5500.0)
    log_lambda = torch.log(torch.tensor([2750.0, 5500.0, 11000.0]))

    assert torch.allclose(
        encoding.coord(log_lambda),
        torch.tensor([-0.5, 0.0, 1.0]),
        atol=1e-6,
    )
    assert math.isclose(encoding.anchor_log, math.log(5500.0))


def test_linear_lambda_model_has_no_rope_and_keeps_log_decoder():
    model = OmniSpectra(
        encoder_embed_dim=24,
        encoder_num_heads=3,
        num_encoder_layers=1,
        decoder_embed_dim=16,
        decoder_num_heads=4,
        num_decoder_layers=0,
        pos_encoding="linear_lambda",
        patcher_pool_mode="dotproduct",
    )

    assert model.encoder_pos_enc.mode == "linear_lambda"
    assert model.encoder_pos_enc.linear_coord
    assert not model.use_rope_pos
    assert model.decoder_pos_enc.mode == "log_lambda"
    assert not model.decoder_pos_enc.linear_coord
