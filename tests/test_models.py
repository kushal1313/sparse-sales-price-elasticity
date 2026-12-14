import numpy as np
import torch

from elasticity.config import TrainConfig
from elasticity.features import SEQ_FEATURES
from elasticity.train import build_model


def _batch(B=4, L=10, pad_from=6):
    x = torch.randn(B, L, len(SEQ_FEATURES))
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[:, pad_from:] = False
    return x, mask, torch.zeros(B, dtype=torch.long), torch.randn(B, 3), torch.rand(B, L, 1)


def test_forward_shapes():
    for kind in ("transformer", "lstm", "gru"):
        m = build_model(kind, 8, TrainConfig()).eval()
        eps, logits = m(*_batch())
        assert eps.shape == (4,) and logits.shape == (4, 3) and (eps >= 0).all()


def test_padding_is_ignored():
    m = build_model("transformer", 8, TrainConfig()).eval()
    x, mask, c, s, t = _batch()
    e1, _ = m(x, mask, c, s, t)
    x2 = x.clone(); x2[:, 6:] = 999.0  # garbage in padded positions
    e2, _ = m(x2, mask, c, s, t)
    assert torch.allclose(e1, e2, atol=1e-5)
