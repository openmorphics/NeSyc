import numpy as np
import neurosym_rust  # built via maturin develop

def stable_lse_tau(x: np.ndarray, tau: float) -> float:
    assert tau > 0
    m = float(np.max(x))
    return float(m + tau * np.log(np.sum(np.exp((x - m) / tau))))

def test_lse_matches_numpy():
    x = np.array([0.1, -2.0, 3.0, 1.2], dtype=np.float32)
    tau = 0.7
    got = neurosym_rust.lse(x, tau)
    expect = stable_lse_tau(x, tau)
    assert abs(got - expect) < 1e-6
