from .unrolled import UnrolledEngine  # noqa: F401
from .implicit import ImplicitEngine  # noqa: F401

__all__ = ["UnrolledEngine", "ImplicitEngine"]


def make_engine(config=None):
    """
    Minimal engine factory reading the same shape as configs/mvp.yaml.
    Keeps default behavior as unrolled unless config["engine"] == "implicit".
    """
    engine_kind = "unrolled"
    if isinstance(config, dict):
        engine_kind = str(config.get("engine", engine_kind)).lower()

    if engine_kind == "implicit":
        imp_cfg = config.get("implicit", {}) if isinstance(config, dict) else {}
        return ImplicitEngine(
            solver=str(imp_cfg.get("solver", "anderson")),
            max_iters=int(imp_cfg.get("max_iters", 200)),
            tol=float(imp_cfg.get("tol", 1e-6)),
            anderson_m=int(imp_cfg.get("anderson_m", 5)),
            anderson_damping=float(imp_cfg.get("anderson_damping", 1.0)),
            lin_solve=str(imp_cfg.get("lin_solve", "neumann")),
            max_lin_iters=int(imp_cfg.get("max_lin_iters", 64)),
            lin_tol=float(imp_cfg.get("lin_tol", 1e-6)),
            lin_damping=float(imp_cfg.get("lin_damping", 1.0)),
        )

    # Default to UnrolledEngine with optional kernel config
    kcfg = config.get("kernels", {}) if isinstance(config, dict) else {}
    return UnrolledEngine(
        max_steps=int(config.get("max_steps", 32)) if isinstance(config, dict) else 32,
        tol=float(config.get("tol", 1e-6)) if isinstance(config, dict) else 1e-6,
        kernel_selection=str(kcfg.get("selection", "auto")),
        sparse_threshold=float(kcfg.get("sparse_threshold", 0.05)),
    )
