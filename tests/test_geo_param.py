"""Aspect-ratio parametrisation and sample weights."""
import numpy as np
import torch

from sphp_inverse.data import fit_geo_scaler
from sphp_inverse.geo_param import GeoScaler, ar_weights, elongation
from sphp_inverse.models.cvae import reference_loss

RNG = np.random.default_rng(0)
GEO = np.column_stack([RNG.uniform(0.5, 1, 500), RNG.uniform(0.5, 2, 500), RNG.uniform(0.5, 2, 500),
                       RNG.uniform(0.25, 2, 500), RNG.uniform(0.25, 2, 500), RNG.uniform(0, np.pi / 4, 500)])


def test_raw_matches_reference_scaler():
    ref = fit_geo_scaler(GEO)
    g = GeoScaler("raw").fit(GEO)
    assert np.allclose(g.transform(GEO), ref.transform(GEO))
    assert np.allclose(g.inverse_transform(g.transform(GEO)), GEO)


def test_ar_round_trip_numpy_and_torch():
    g = GeoScaler("ar").fit(GEO)
    u = g.transform(GEO)
    assert np.allclose(u.mean(0), 0, atol=1e-9) and np.allclose(u.std(0), 1)
    assert np.allclose(g.inverse_transform(u), GEO)
    phys_t = g.torch_inverse(torch.tensor(u, dtype=torch.float64))
    assert np.allclose(phys_t.numpy(), GEO)


def test_ar_axis_is_aspect_ratio():
    g = GeoScaler("ar").fit(GEO)
    u = g.transform(GEO) * g.scale_ + g.mean_
    assert np.allclose(np.exp(u[:, 1]), GEO[:, 1] / GEO[:, 2])
    assert np.allclose(elongation(GEO), np.exp(np.abs(u[:, 1])))


def test_ar_weights_flatten_and_clip():
    w = ar_weights(GEO, max_ratio=10)
    assert np.isclose(w.mean(), 1) and w.max() / w.min() <= 10 + 1e-6
    x = np.log(GEO[:, 1] / GEO[:, 2])
    # extreme aspect ratios are rarer, so they get larger weights
    assert w[np.abs(x) > 1].mean() > w[np.abs(x) < 0.3].mean()


def test_weighted_loss_with_unit_weights_is_reference():
    torch.manual_seed(0)
    x, p, mu, lv = (torch.randn(32, 6), torch.randn(32, 6), torch.randn(32, 8), torch.randn(32, 8))
    a = reference_loss(x, p, mu, lv, 0.01)
    b = reference_loss(x, p, mu, lv, 0.01, torch.ones(32))
    assert all(torch.allclose(u, v) for u, v in zip(a, b))
