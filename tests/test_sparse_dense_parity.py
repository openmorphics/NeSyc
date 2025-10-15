import math
import pytest

torch = pytest.importorskip("torch")

from neurosym.kernels import compose_binary_select


TOL = 1e-6
EPS = 1e-7


def _to_coo(d: "torch.Tensor") -> "torch.Tensor":
    idx = (d != 0).nonzero(as_tuple=False).T
    if idx.numel() == 0:
        return torch.sparse_coo_tensor(
            indices=torch.empty(2, 0, dtype=torch.long, device=d.device),
            values=torch.empty(0, dtype=d.dtype, device=d.device),
            size=d.shape,
            device=d.device,
            dtype=d.dtype,
        ).coalesce()
    vals = d[idx[0], idx[1]]
    return torch.sparse_coo_tensor(idx, vals, size=d.shape, device=d.device, dtype=d.dtype).coalesce()


def _rand_dense(shape, p: float, device, dtype) -> "torch.Tensor":
    # Bernoulli mask for sparsity pattern
    mask = (torch.rand(*shape, device=device) < p)
    vals = torch.rand(*shape, device=device, dtype=dtype)
    return vals * mask.to(dtype)


def _extreme_dense(shape, p: float, device, dtype) -> "torch.Tensor":
    # Mix near-0 and near-1 values at masked entries
    mask = (torch.rand(*shape, device=device) < p)
    near0 = torch.full(shape, 1e-8, device=device, dtype=dtype)
    near1 = torch.full(shape, 1.0 - 1e-8, device=device, dtype=dtype)
    vals = torch.where(torch.rand(*shape, device=device) < 0.5, near0, near1)
    return vals * mask.to(dtype)


def _allclose(a: "torch.Tensor", b: "torch.Tensor", tol=TOL) -> bool:
    return torch.allclose(a, b, rtol=tol, atol=tol)


def _devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("p", [0.02, 0.10, 0.30])
def test_sparse_dense_parity_random(device, p):
    X, Z, Y = 13, 17, 11
    dtype = torch.float32

    left_d = _rand_dense((X, Z), p, device, dtype)
    right_d = _rand_dense((Z, Y), p, device, dtype)
    left_s = _to_coo(left_d)
    right_s = _to_coo(right_d)

    out_dense = compose_binary_select(left_d, right_d, selection="dense", eps=EPS)
    out_sparse = compose_binary_select(left_s, right_s, selection="sparse", eps=EPS)

    assert out_dense.shape == (X, Y)
    assert out_sparse.shape == (X, Y)
    assert _allclose(out_dense, out_sparse, tol=TOL)


@pytest.mark.parametrize("device", _devices())
def test_sparse_dense_parity_empty_left(device):
    X, Z, Y = 7, 9, 5
    dtype = torch.float32

    left_d = torch.zeros(X, Z, device=device, dtype=dtype)
    right_d = torch.rand(Z, Y, device=device, dtype=dtype)
    left_s = _to_coo(left_d)
    right_s = _to_coo(right_d)

    out_dense = compose_binary_select(left_d, right_d, selection="dense", eps=EPS)
    out_sparse = compose_binary_select(left_s, right_s, selection="sparse", eps=EPS)

    assert torch.count_nonzero(out_dense) == 0
    assert torch.count_nonzero(out_sparse) == 0
    assert _allclose(out_dense, out_sparse, tol=TOL)


@pytest.mark.parametrize("device", _devices())
def test_sparse_dense_parity_empty_right(device):
    X, Z, Y = 7, 9, 5
    dtype = torch.float32

    left_d = torch.rand(X, Z, device=device, dtype=dtype)
    right_d = torch.zeros(Z, Y, device=device, dtype=dtype)
    left_s = _to_coo(left_d)
    right_s = _to_coo(right_d)

    out_dense = compose_binary_select(left_d, right_d, selection="dense", eps=EPS)
    out_sparse = compose_binary_select(left_s, right_s, selection="sparse", eps=EPS)

    assert torch.count_nonzero(out_dense) == 0
    assert torch.count_nonzero(out_sparse) == 0
    assert _allclose(out_dense, out_sparse, tol=TOL)


@pytest.mark.parametrize("device", _devices())
def test_sparse_dense_parity_full_ones(device):
    X, Z, Y = 6, 8, 5
    dtype = torch.float32

    left_d = torch.ones(X, Z, device=device, dtype=dtype)
    right_d = torch.ones(Z, Y, device=device, dtype=dtype)
    left_s = _to_coo(left_d)
    right_s = _to_coo(right_d)

    out_dense = compose_binary_select(left_d, right_d, selection="dense", eps=EPS)
    out_sparse = compose_binary_select(left_s, right_s, selection="sparse", eps=EPS)

    assert _allclose(out_dense, torch.ones(X, Y, device=device, dtype=dtype), tol=1e-6)
    assert _allclose(out_sparse, torch.ones(X, Y, device=device, dtype=dtype), tol=1e-6)
    assert _allclose(out_dense, out_sparse, tol=TOL)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("p", [0.05, 0.25])
def test_sparse_dense_parity_extremes(device, p):
    X, Z, Y = 10, 12, 9
    dtype = torch.float32

    left_d = _extreme_dense((X, Z), p, device, dtype)
    right_d = _extreme_dense((Z, Y), p, device, dtype)
    left_s = _to_coo(left_d)
    right_s = _to_coo(right_d)

    out_dense = compose_binary_select(left_d, right_d, selection="dense", eps=EPS)
    out_sparse = compose_binary_select(left_s, right_s, selection="sparse", eps=EPS)

    assert _allclose(out_dense, out_sparse, tol=TOL)