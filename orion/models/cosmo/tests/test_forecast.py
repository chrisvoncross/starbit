import torch

from orion.models.cosmo.forecast import Forecast


def test_the_last_moment_names_three_ordered_prices():
    net = Forecast()
    net.eval()
    prices = net(torch.zeros(2, 5))
    assert prices.shape == (2, 5, 3)
    assert torch.le(prices[..., 0], prices[..., 1]).all()
    assert torch.le(prices[..., 1], prices[..., 2]).all()
    assert sum(item.numel() for item in net.parameters()) < 20_000


def test_a_later_moment_does_not_change_an_earlier_price():
    net = Forecast()
    net.eval()
    values = torch.arange(8, dtype=torch.float32).view(1, 8)
    full = net(values)
    earlier = net(values[:, :5])
    assert torch.allclose(full[:, :5], earlier, atol=1e-5)
