import pytest

torch = pytest.importorskip("torch")

# Skip entire module if Rust extension is unavailable
try:
    import neurosym_rust as _rs  # noqa: F401
    _RUST_AVAILABLE = True
except Exception:
    _RUST_AVAILABLE = False

if not _RUST_AVAILABLE:
    pytest.skip("neurosym_rust extension not available; skipping Rust parity tests", allow_module_level=True)

from neurosym.kernels.dense import compose_binary_dense
from neurosym.kernels.sparse import compose_binary_sparse
from neurosym.kernels.rust_accel import (
    compose_binary_dense_rust,
    compose_binary_sparse_rust,
)

TOL = 1e-6
EPS = 1e-7


def _allclose(a: "torch.Tensor", b: "torch.Tensor", tol=TOL) -> bool:
    return torch.allclose(a, b, rtol=tol, atol=tol)


def _rand_dense(shape, device, dtype) -> "torch.Tensor":
    return torch.rand(*shape, device=device, dtype=dtype)


def _rand_sparse_dense(shape, p: float, device, dtype) -> "torch.Tensor":
    # Bernoulli mask to control sparsity of non-zeros
    mask = (torch.rand(*shape, device=device) < p)
    vals = torch.rand(*shape, device=device, dtype=dtype)
    return vals * mask.to(dtype)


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


def _finite_and_bounded01(t: "torch.Tensor") -> bool:
    return torch.isfinite(t).all() and (t.min() >= -1e-8) and (t.max() <= 1.0 + 1e-8)


def test_dense_parity_random_cpu():
    torch.manual_seed(0)
    device = torch.device("cpu")
    dtype = torch.float32
    X, Z, Y = 8, 7, 6

    a = _rand_dense((X, Z), device, dtype)
    b = _rand_dense((Z, Y), device, dtype)

    out_py = compose_binary_dense(a, b, eps=EPS)
    out_rs = compose_binary_dense_rust(a, b)

    assert out_py.shape == (X, Y)
    assert out_rs.shape == (X, Y)
    assert _allclose(out_py, out_rs, tol=TOL)
    assert _finite_and_bounded01(out_py)
    assert _finite_and_bounded01(out_rs)


@pytest.mark.parametrize("p", [0.02, 0.10, 0.30])
def test_sparse_parity_random_cpu(p: float):
    torch.manual_seed(1)
    device = torch.device("cpu")
    dtype = torch.float32
    X, Z, Y = 12, 9, 11

    left_d = _rand_sparse_dense((X, Z), p, device, dtype)
    right_d = _rand_sparse_dense((Z, Y), p, device, dtype)
    left_s = _to_coo(left_d)
    right_s = _to_coo(right_d)

    out_py = compose_binary_sparse(left_s, right_s, eps=EPS, return_dense=True)
    out_rs = compose_binary_sparse_rust(left_s, right_s, X, Z, Y)

    assert out_py.shape == (X, Y)
    assert out_rs.shape == (X, Y)
    assert _allclose(out_py, out_rs, tol=TOL)
    assert _finite_and_bounded01(out_py)
    assert _finite_and_bounded01(out_rs)


def test_sparse_empty_left():
    device = torch.device("cpu")
    dtype = torch.float32
    X, Z, Y = 7, 9, 5

    left_s = torch.sparse_coo_tensor(
        indices=torch.empty(2, 0, dtype=torch.long, device=device),
        values=torch.empty(0, dtype=dtype, device=device),
        size=(X, Z),
        device=device,
        dtype=dtype,
    ).coalesce()
    right_s = _to_coo(torch.rand(Z, Y, device=device, dtype=dtype))

    out_py = compose_binary_sparse(left_s, right_s, eps=EPS, return_dense=True)
    out_rs = compose_binary_sparse_rust(left_s, right_s, X, Z, Y)

    assert torch.count_nonzero(out_py) == 0
    assert torch.count_nonzero(out_rs) == 0
    assert _allclose(out_py, out_rs, tol=TOL)


def test_sparse_empty_right():
    device = torch.device("cpu")
    dtype = torch.float32
    X, Z, Y = 7, 9, 5

    left_s = _to_coo(torch.rand(X, Z, device=device, dtype=dtype))
    right_s = torch.sparse_coo_tensor(
        indices=torch.empty(2, 0, dtype=torch.long, device=device),
        values=torch.empty(0, dtype=dtype, device=device),
        size=(Z, Y),
        device=device,
        dtype=dtype,
    ).coalesce()

    out_py = compose_binary_sparse(left_s, right_s, eps=EPS, return_dense=True)
    out_rs = compose_binary_sparse_rust(left_s, right_s, X, Z, Y)

    assert torch.count_nonzero(out_py) == 0
    assert torch.count_nonzero(out_rs) == 0
    assert _allclose(out_py, out_rs, tol=TOL)


def test_dense_extremes_near_bounds():
    device = torch.device("cpu")
    dtype = torch.float32
    X, Z, Y = 6, 5, 7

    near0 = 1e-8
    near1 = 1.0 - 1e-8

    a = torch.where(torch.rand(X, Z, device=device) < 0.5, torch.full((X, Z), near0, device=device, dtype=dtype), torch.full((X, Z), near1, device=device, dtype=dtype))
    b = torch.where(torch.rand(Z, Y, device=device) < 0.5, torch.full((Z, Y), near0, device=device, dtype=dtype), torch.full((Z, Y), near1, device=device, dtype=dtype))

    out_py = compose_binary_dense(a, b, eps=EPS)
    out_rs = compose_binary_dense_rust(a, b)

    assert _finite_and_bounded01(out_py)
    assert _finite_and_bounded01(out_rs)
    assert _allclose(out_py, out_rs, tol=TOL)


def _monotonicity_check_dense(dense_fn):
    device = torch.device("cpu")
    dtype = torch.float32
    X, Z, Y = 3, 2, 4

    a = torch.rand(X, Z, device=device, dtype=dtype)
    b = torch.rand(Z, Y, device=device, dtype=dtype)

    base = dense_fn(a, b)

    # Increase a single entry of a and ensure T does not decrease anywhere
    i, k = 1, 1
    a2 = a.clone()
    a2[i, k] = torch.clamp(a2[i, k] + 0.1, 0.0, 1.0 - 1e-7)
    inc_a = dense_fn(a2, b)
    diff_a = inc_a - base
    assert (diff_a.min() >= -1e-7), f"Monotonicity violated for increasing a[{i},{k}]"

    # Increase a single entry of b and ensure T does not decrease anywhere
    k2, j = 0, 2
    b2 = b.clone()
    b2[k2, j] = torch.clamp(b2[k2, j] + 0.1, 0.0, 1.0 - 1e-7)
    inc_b = dense_fn(a, b2)
    diff_b = inc_b - base
    assert (diff_b.min() >= -1e-7), f"Monotonicity violated for increasing b[{k2},{j}]"


def test_monotonicity_dense_python():
    _monotonicity_check_dense(lambda A, B: compose_binary_dense(A, B, eps=EPS))


def test_monotonicity_dense_rust():
    _monotonicity_check_dense(compose_binary_dense_rust)
def _monotonicity_check_sparse(sparse_fn):
    device = torch.device("cpu")
    dtype = torch.float32
    X, Z, Y = 3, 3, 4

    def _ensure_nnz(d: "torch.Tensor") -> "torch.Tensor":
        if torch.count_nonzero(d) == 0:
            d = d.clone()
            d[0, 0] = 0.3
        return d

    torch.manual_seed(2)
    r_d = _ensure_nnz(_rand_sparse_dense((X, Z), 0.3, device, dtype))
    s_d = _ensure_nnz(_rand_sparse_dense((Z, Y), 0.3, device, dtype))

    r = _to_coo(r_d)
    s = _to_coo(s_d)

    base = sparse_fn(r, s, X, Z, Y)

    # Increase a single entry in R
    r_idx = r.indices()
    r_vals = r.values()
    assert r_vals.numel() > 0
    r_vals2 = r_vals.clone()
    r_vals2[0] = torch.clamp(r_vals2[0] + 0.1, 0.0, 1.0 - 1e-7)
    r2 = torch.sparse_coo_tensor(r_idx, r_vals2, size=(X, Z), device=device, dtype=dtype).coalesce()
    inc_r = sparse_fn(r2, s, X, Z, Y)
    diff_r = inc_r - base
    assert (diff_r.min() >= -1e-7), "Monotonicity violated when increasing an element of R"

    # Increase a single entry in S
    s_idx = s.indices()
    s_vals = s.values()
    assert s_vals.numel() > 0
    s_vals2 = s_vals.clone()
    s_vals2[0] = torch.clamp(s_vals2[0] + 0.1, 0.0, 1.0 - 1e-7)
    s2 = torch.sparse_coo_tensor(s_idx, s_vals2, size=(Z, Y), device=device, dtype=dtype).coalesce()
    inc_s = sparse_fn(r, s2, X, Z, Y)
    diff_s = inc_s - base
    assert (diff_s.min() >= -1e-7), "Monotonicity violated when increasing an element of S"


def test_monotonicity_sparse_python():
    def py_sparse(R, S, X, Z, Y):
        return compose_binary_sparse(R, S, eps=EPS, return_dense=True)
    _monotonicity_check_sparse(py_sparse)


def test_monotonicity_sparse_rust():
    _monotonicity_check_sparse(compose_binary_sparse_rust)