import torch

from orion.models.cosmo.line import fit, predict


def test_the_line_recovers_a_known_slope_at_a_large_price():
    base = 60_000.0
    features = torch.tensor([[base], [base + 1], [base + 2], [base + 3], [base + 4]])
    target = 3.0 * (features.squeeze(1) - base) + 1.0
    got = predict(fit(features, target), features)
    assert torch.allclose(got, target, atol=0.2)
    features = torch.tensor([[0.0], [1.0], [2.0], [3.0], [4.0]])
    target = 3.0 * features.squeeze(1) + 1.0
    weight = fit(features, target)
    got = predict(weight, features)
    assert torch.allclose(got, target, atol=0.2)
