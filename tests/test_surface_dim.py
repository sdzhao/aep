"""surface_dim = 1: one-dimensional surface in R^2."""
import numpy as np
import pytest
import torch
from torch.func import functional_call, jacrev, vmap

from aep import fit_aep
from aep.cotangent import jacobian_terms
from aep.knn import knn
from aep.losses import term_iso, term_rank
from aep.model import AEPModel, SurfaceMLP
from aep.tangents import tangent_bases


def test_term_iso_one_direction():
    m = np.random.default_rng(0).standard_normal((20, 2, 1))
    s = np.linalg.norm(m[..., 0], axis=1)
    np.testing.assert_allclose(term_iso(torch.as_tensor(m)).numpy(), 0.5 * (s - 1) ** 2, atol=1e-9)
    z = torch.zeros(1, 2, 1, dtype=torch.float64, requires_grad=True)
    g, = torch.autograd.grad(term_iso(z).sum(), z)
    assert torch.isfinite(g).all()


def test_term_rank_targets_rank_one():
    rng = np.random.default_rng(1)
    J = rng.standard_normal((20, 2, 7))
    C = torch.as_tensor(J @ np.swapaxes(J, 1, 2))
    np.testing.assert_allclose(term_rank(C, 1).numpy(), np.linalg.svd(J, compute_uv=False)[:, 1] ** 2)
    J1 = rng.standard_normal((20, 2, 1)) * rng.standard_normal((20, 1, 7))      # rank 1
    C1 = torch.as_tensor(J1 @ np.swapaxes(J1, 1, 2))
    np.testing.assert_allclose(term_rank(C1, 1).numpy(), 0, atol=1e-12)


@pytest.mark.parametrize("d, k", [(30, 10), (5, 20)])
def test_tangent_direction_routes(d, k):
    X = np.random.default_rng(0).standard_normal((400, d)) * np.linspace(4, 0.5, d)
    idx, _ = knn(X, k)
    T = {route: tangent_bases(X, idx, route=route, r=1) for route in ("gram", "cov")}
    assert T["gram"].shape == (400, d, 1)
    P = {route: t @ np.swapaxes(t, 1, 2) for route, t in T.items()}
    np.testing.assert_allclose(P["gram"], P["cov"], atol=1e-4)
    T2 = tangent_bases(X, idx, route="cov")
    np.testing.assert_array_equal(T["cov"], T2[:, :, :1])


@pytest.mark.parametrize("route", ["explicit", "factorized"])
@pytest.mark.parametrize("d", [5, 80])
def test_terms_and_gradients_match_jacrev(d, route):
    torch.manual_seed(0)
    net = SurfaceMLP(d, out=2).double()
    x = torch.randn(8, d, dtype=torch.float64)
    T = torch.linalg.qr(torch.randn(8, d, 1, dtype=torch.float64)).Q
    params = dict(net.named_parameters())
    J = vmap(jacrev(lambda xi: functional_call(net, params, (xi[None],))[0]))(x)
    Y, m, C = jacobian_terms(net, x, T, route)
    torch.testing.assert_close(Y, net(x))
    torch.testing.assert_close(m, J @ T)
    torch.testing.assert_close(C, J @ J.transpose(1, 2))
    ps = list(net.parameters())
    g1 = torch.autograd.grad(term_iso(m).mean() + term_rank(C, 1).mean(), ps, allow_unused=True)
    g2 = torch.autograd.grad(term_iso(J @ T).mean() + term_rank(J @ J.transpose(1, 2), 1).mean(),
                             ps, allow_unused=True)
    for p, a, b in zip(ps, g1, g2):
        torch.testing.assert_close(torch.zeros_like(p) if a is None else a,
                                   torch.zeros_like(p) if b is None else b)


def test_fit_and_reload(tmp_path):
    X = np.random.default_rng(0).standard_normal((150, 6))
    Y, _, info = fit_aep(X, steps=10, batch_size=32, run_name="r", out_dir=tmp_path, surface_dim=1)
    assert Y.shape == (150, 2) and np.isfinite(Y).all()
    assert info["settings"]["surface_dim"] == 1
    np.testing.assert_allclose(AEPModel.load(tmp_path / "embeddings" / "r.pt")(X), Y, atol=1e-6)
    with pytest.raises(ValueError):
        fit_aep(X, surface_dim=3)
