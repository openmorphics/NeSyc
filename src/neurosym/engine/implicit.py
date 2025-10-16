from __future__ import annotations

from typing import Dict, List, Tuple, Optional, Any

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from neurosym.logic.program import Program, CopyRule, ComposeRule
from neurosym.logic import semiring
from neurosym.kernels import compose_binary_select, _EPS_DEFAULT as KERNEL_EPS
from neurosym.logic.causal import InterventionSet, apply_interventions


def _ensure_torch() -> None:
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for neurosym.engine.implicit")


def _prod_shape(shape: Tuple[int, ...]) -> int:
    p = 1
    for s in shape:
        p *= int(s)
    return int(p)


def _collect_derived_names(program: Program) -> List[str]:
    """
    Any predicate appearing as a rule head is considered 'derived' and part of the
    fixed-point state vector X.
    """
    seen = set()
    order: List[str] = []
    for r in program.rules:
        if isinstance(r, (CopyRule, ComposeRule)):
            h = r.head
            if h not in seen:
                seen.add(h)
                order.append(h)
        else:  # pragma: no cover
            raise TypeError(f"Unknown rule type: {type(r)}")
    return order


class _PackSpec:
    """
    Packs/unpacks a dict-of-predicates store into a single 1D vector (over derived names).
    """
    def __init__(self, names: List[str], shape_map: Dict[str, Tuple[int, ...]]) -> None:
        self.names = list(names)
        self.shape_map = dict(shape_map)
        self.sizes: List[int] = [_prod_shape(self.shape_map[n]) for n in self.names]
        offs: List[int] = []
        cur = 0
        for sz in self.sizes:
            offs.append(cur)
            cur += sz
        self.offsets: List[int] = offs
        self.total = cur

    def pack(self, store: Dict[str, "torch.Tensor"]) -> "torch.Tensor":
        if not self.names:
            # Empty state
            # Choose device/dtype from any tensor in store if available
            if store:
                t0 = next(iter(store.values()))
                return torch.zeros(0, device=t0.device, dtype=t0.dtype)
            return torch.zeros(0)
        parts: List["torch.Tensor"] = []
        for n in self.names:
            t = store[n]
            parts.append(t.reshape(-1))
        return torch.cat(parts, dim=0)

    def unpack_into(self, vec: "torch.Tensor", store: Dict[str, "torch.Tensor"]) -> Dict[str, "torch.Tensor"]:
        # Returns a new dict with same keys as store but derived names replaced by slices from vec (reshaped)
        out: Dict[str, "torch.Tensor"] = {k: v for k, v in store.items()}
        for n, off, sz in zip(self.names, self.offsets, self.sizes):
            if sz == 0:
                out[n] = store[n]
                continue
            sl = vec[off: off + sz]
            out[n] = sl.reshape(self.shape_map[n])
        return out


class ImplicitFixedPoint(torch.autograd.Function):
    """
    Custom autograd wrapper that applies the implicit backward pass.
    Forward: identity on the fixed-point vector (x_star) computed by the engine.
    Backward: uses Implicit Function Theorem to compute v solving (I - J_f^T) v = g,
              then dL/dθ = (∂f/∂θ)^T v obtained by a single VJP through f at x_star.
    """

    @staticmethod
    def forward(ctx, x_star: "torch.Tensor", *params_and_meta: Any) -> "torch.Tensor":
        """
        Inputs:
          - x_star: 1D tensor for the equilibrium of derived predicates (detached)
          - params_and_meta: sequence of parameter tensors followed by a trailing Python dict 'meta'
        Output:
          - x_star (as-is), but with custom backward
        """
        # Split params and meta (last element must be meta dict)
        if len(params_and_meta) == 0:
            raise RuntimeError("ImplicitFixedPoint.forward expects params and a trailing meta dict")

        meta = params_and_meta[-1]
        if not isinstance(meta, dict):
            raise RuntimeError("ImplicitFixedPoint.forward missing meta dict as the last argument")
        params: List["torch.Tensor"] = [a for a in params_and_meta[:-1] if torch.is_tensor(a)]

        # Save tensors and meta for backward
        ctx.save_for_backward(x_star, *params)
        ctx.meta = meta
        return x_star

    @staticmethod
    def backward(ctx, grad_out: "torch.Tensor"):
        """
        grad_out is g = ∂L/∂x_star
        Compute v s.t. (I - J^T) v = g, then propagate to parameters via a single VJP through f.
        """
        x_star_and_params = ctx.saved_tensors
        if len(x_star_and_params) == 0:
            raise RuntimeError("No saved tensors in backward")
        x_star = x_star_and_params[0]
        params: List["torch.Tensor"] = list(x_star_and_params[1:])
        meta: Dict[str, Any] = ctx.meta  # type: ignore[assignment]

        device = x_star.device
        dtype = x_star.dtype

        # Rebuild helpers
        program: Program = meta["program"]
        derived_names: List[str] = meta["derived_names"]
        shape_map: Dict[str, Tuple[int, ...]] = meta["shape_map"]
        pack = _PackSpec(derived_names, shape_map)
        param_names: List[str] = meta["param_names"]
        kernel_selection: str = meta["kernel_selection"]
        sparse_threshold: float = meta["sparse_threshold"]
        # Linear solve cfg
        lin_solve: str = meta["lin_solve"]
        max_lin_iters: int = meta["max_lin_iters"]
        lin_tol: float = meta["lin_tol"]
        lin_damping: float = meta["lin_damping"]

        # Map params back to names
        facts_map: Dict[str, "torch.Tensor"] = {}
        for name, p in zip(param_names, params):
            facts_map[name] = p

        # Define f(x) on vectorized derived-state at x_star; keep graph for vjps/jvps
        def build_store_from_x(xvec: "torch.Tensor") -> Dict[str, "torch.Tensor"]:
            base = program.empty_store(device=device, dtype=dtype)
            # Override facts with the parameter tensors (they may carry requires_grad flags)
            for k, v in facts_map.items():
                base[k] = v.to(device=device, dtype=dtype)
            store = pack.unpack_into(xvec, base)
            return store

        def f_vec(xvec: "torch.Tensor") -> "torch.Tensor":
            store = build_store_from_x(xvec)
            new_store = ImplicitEngine._apply_once_static(
                program,
                store,
                kernel_selection=kernel_selection,
                sparse_threshold=sparse_threshold,
                masks=meta.get("intervention_masks"),
                values=meta.get("intervention_values"),
            )
            return pack.pack(new_store)

        # Prepare x_star requiring grad for VJPs
        x_req = x_star.detach().clone().requires_grad_(True)

        # Pre-evaluate y = f(x*) to build a graph that can serve many VJPs during linear solve
        with torch.enable_grad():
            y_vec = f_vec(x_req)

        # Define closures for VJP (J^T v) and JVP (J v)
        def vjp_f(v: "torch.Tensor") -> "torch.Tensor":
            # J_f(x*)^T v
            (grad_x,) = torch.autograd.grad(
                y_vec, x_req, v, retain_graph=True, create_graph=False, allow_unused=False
            )
            return grad_x

        def jvp_f(v: "torch.Tensor") -> "torch.Tensor":
            # J_f(x*) v via functional jvp
            _, jvp = torch.autograd.functional.jvp(
                lambda s: f_vec(s), x_req, v, create_graph=False, strict=True
            )
            return jvp

        g = grad_out
        if g is None:
            g = torch.zeros_like(x_star)

        # Solve (I - J^T) v = g
        def solve_neumann(gv: "torch.Tensor") -> "torch.Tensor":
            # v_{k+1} = g + gamma * J^T v_k solves (I - gamma J^T) v = g
            # Default gamma=1.0 recovers the desired system.
            gamma = float(lin_damping)
            v = torch.zeros_like(gv)
            last_res = float("inf")
            for _ in range(int(max_lin_iters)):
                jt_v = vjp_f(v)
                v_new = gv + (gamma * jt_v)
                # Residual r = g - (I - gamma J^T) v_new
                r = gv - (v_new - (gamma * vjp_f(v_new)))
                res = torch.max(torch.abs(r)).item()
                v = v_new
                if res <= lin_tol:
                    break
                if not torch.isfinite(torch.tensor(res, device=gv.device)):
                    break
                if res > last_res * 1.5:
                    # Diverging; bail out
                    break
                last_res = res
            return v

        def cg_normal_equations(gv: "torch.Tensor") -> "torch.Tensor":
            # Solve (I - J^T)(I - J) u = g, then v = (I - J) u
            gamma = float(lin_damping)

            def M(u: "torch.Tensor") -> "torch.Tensor":
                return u - gamma * jvp_f(u)

            def MT(u: "torch.Tensor") -> "torch.Tensor":
                return u - gamma * vjp_f(u)

            def A(u: "torch.Tensor") -> "torch.Tensor":
                # (I - J^T)(I - J) u = MT(M(u))
                return MT(M(u))

            b = gv
            x = torch.zeros_like(b)
            r = b - A(x)
            p = r.clone()
            rs_old = torch.dot(r, r)
            if float(torch.sqrt(rs_old)) <= lin_tol:
                u = x
            else:
                for _ in range(int(max_lin_iters)):
                    Ap = A(p)
                    denom = torch.dot(p, Ap)
                    if float(denom) == 0.0:
                        break
                    alpha = rs_old / denom
                    x = x + alpha * p
                    r = r - alpha * Ap
                    rs_new = torch.dot(r, r)
                    if float(torch.sqrt(rs_new)) <= lin_tol:
                        break
                    p = r + (rs_new / rs_old) * p
                    rs_old = rs_new
                u = x
            v = M(u)
            return v

        lin_mode = str(lin_solve).lower()
        if lin_mode == "neumann":
            v = solve_neumann(g)
        elif lin_mode == "cg_normal":
            v = cg_normal_equations(g)
        else:  # pragma: no cover
            # Unknown lin solver; fallback to neumann
            v = solve_neumann(g)

        # Single VJP through f at x* to params with v as grad-output
        grads_params: List[Optional["torch.Tensor"]] = []
        if params:
            with torch.enable_grad():
                # y_vec already computed; reuse to avoid re-doing f
                grads = torch.autograd.grad(
                    y_vec, params, grad_outputs=v, retain_graph=False, allow_unused=True
                )
            grads_params = list(grads)
        # First arg (x_star) has no gradient path; return None
        grad_first = None

        # Build full return list: grad for x_star, then for params..., then None for meta
        rets: List[Optional["torch.Tensor"]] = [grad_first]
        rets.extend(grads_params)
        rets.append(None)  # meta
        return tuple(rets)


class ImplicitEngine:
    """
    Implicit fixed-point engine computing X* = f(X*; θ) with optional Anderson acceleration
    and backward via the Implicit Function Theorem.

    API mirrors UnrolledEngine where feasible:
      - forward(program: Program, device=None, dtype=None) -> Dict[str, torch.Tensor]
    """
    def __init__(
        self,
        max_iters: int = 1000,
        tol: float = 1e-6,
        solver: str = "anderson",
        anderson_m: int = 5,
        anderson_damping: float = 1.0,
        lin_solve: str = "neumann",
        max_lin_iters: int = 50,
        lin_tol: float = 1e-6,
        lin_damping: float = 1.0,
        kernel_selection: str = "auto",
        sparse_threshold: float = 0.05,
        interventions: "InterventionSet | None" = None,
    ) -> None:
        _ensure_torch()
        self.max_iters = int(max_iters)
        self.tol = float(tol)
        self.solver = str(solver).lower()
        self.anderson_m = int(anderson_m)
        self.anderson_damping = float(anderson_damping)
        self.lin_solve = str(lin_solve).lower()
        self.max_lin_iters = int(max_lin_iters)
        self.lin_tol = float(lin_tol)
        self.lin_damping = float(lin_damping)
        self.kernel_selection = str(kernel_selection)
        self.sparse_threshold = float(sparse_threshold)
        self.interventions = interventions
 
        # Diagnostics from last forward run
        self.last_iters: int = 0
        self.last_residual: float = float("inf")
        self.last_solver: str = self.solver
        # Lightweight run statistics for external consumption (non-breaking)
        self.last_stats = {}

    @staticmethod
    def _apply_once_static(
        program: Program,
        store: Dict[str, "torch.Tensor"],
        *,
        kernel_selection: str = "auto",
        sparse_threshold: float = 0.05,
        masks: Optional[Dict[str, "torch.Tensor"]] = None,
        values: Optional[Dict[str, "torch.Tensor"]] = None,
    ) -> Dict[str, "torch.Tensor"]:
        # Apply one forward-chaining step under MVP semantics, reusing kernels
        new_store: Dict[str, "torch.Tensor"] = {k: v for k, v in store.items()}
        for rule in program.rules:
            if isinstance(rule, CopyRule):
                src = store[rule.source]
                new_store[rule.head] = semiring.prob_sum_or(new_store[rule.head], src)
            elif isinstance(rule, ComposeRule):
                a = store[rule.left]
                b = store[rule.right]
                if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[0]:
                    raise ValueError(
                        f"Compose shape mismatch: {rule.left}:{tuple(a.shape)} {rule.right}:{tuple(b.shape)}"
                    )
                comp = compose_binary_select(
                    a,
                    b,
                    selection=kernel_selection,
                    sparse_threshold=sparse_threshold,
                    eps=KERNEL_EPS,
                )
                new_store[rule.head] = semiring.prob_sum_or(new_store[rule.head], comp)
            else:  # pragma: no cover
                raise TypeError(f"Unknown rule type: {type(rule)}")
        if masks is not None and values is not None:
            new_store = apply_interventions(new_store, masks, values)
        return new_store

    def apply_once(self, program: Program, store: Dict[str, "torch.Tensor"]) -> Dict[str, "torch.Tensor"]:
        return self._apply_once_static(
            program, store, kernel_selection=self.kernel_selection, sparse_threshold=self.sparse_threshold
        )

    def _build_state_pack(
        self,
        program: Program,
        device: Optional["torch.device"],
        dtype: Optional["torch.dtype"],
    ) -> Tuple[_PackSpec, Dict[str, Tuple[int, ...]]]:
        shape_map = dict(program.predicate_shapes)
        derived_names = _collect_derived_names(program)
        pack = _PackSpec(derived_names, shape_map)
        return pack, shape_map

    def _f_from_params(
        self,
        program: Program,
        pack: _PackSpec,
        facts_map: Dict[str, "torch.Tensor"],
        device: "torch.device",
        dtype: "torch.dtype",
        masks: Optional[Dict[str, "torch.Tensor"]] = None,
        values: Optional[Dict[str, "torch.Tensor"]] = None,
    ):
        def build_store_from_x(xvec: "torch.Tensor") -> Dict[str, "torch.Tensor"]:
            base = program.empty_store(device=device, dtype=dtype)
            for k, v in facts_map.items():
                base[k] = v.to(device=device, dtype=dtype)
            store = pack.unpack_into(xvec, base)
            return store

        def f_vec(xvec: "torch.Tensor") -> "torch.Tensor":
            store = build_store_from_x(xvec)
            new_store = self._apply_once_static(
                program,
                store,
                kernel_selection=self.kernel_selection,
                sparse_threshold=self.sparse_threshold,
                masks=masks,
                values=values,
            )
            return pack.pack(new_store)

        return f_vec

    def _solve_equilibrium(
        self,
        program: Program,
        pack: _PackSpec,
        facts_map: Dict[str, "torch.Tensor"],
        device: "torch.device",
        dtype: "torch.dtype",
        masks: Optional[Dict[str, "torch.Tensor"]] = None,
        values: Optional[Dict[str, "torch.Tensor"]] = None,
    ) -> Tuple["torch.Tensor", int, float]:
        """
        Returns:
          - x_star vector (1D)
          - iters used
          - residual sup-norm at convergence
        """
        f_vec = self._f_from_params(program, pack, facts_map, device, dtype, masks=masks, values=values)
        # Initialize with program.empty_store-derived values (base facts preserved)
        base_store = program.empty_store(device=device, dtype=dtype)
        for k, v in facts_map.items():
            base_store[k] = v.to(device=device, dtype=dtype)
        x = pack.pack(base_store)

        def sup_norm(t: "torch.Tensor") -> float:
            return float(torch.max(torch.abs(t))) if t.numel() > 0 else 0.0

        # Clamp x to [0,1] for stability
        if x.numel() > 0:
            x = torch.clamp(x, 0.0, 1.0)

        last_delta = float("inf")
        last_res = float("inf")

        if self.solver == "anderson" and self.anderson_m > 0:
            m = int(self.anderson_m)
            damping = float(self.anderson_damping)
            dx_cols: List["torch.Tensor"] = []
            df_cols: List["torch.Tensor"] = []
            anderson_disabled = False
            worse_streak = 0
            # Initialize previous iterate/residual to satisfy static analyzers and avoid unbound usage
            x_prev = x
            r_prev = torch.zeros_like(x)
            it = 0
            while it < self.max_iters:
                y = f_vec(x)
                r = y - x
                res = sup_norm(r)
                # Track worsening residual to disable Anderson if it stalls/diverges
                if it > 0:
                    if res > last_res * 1.05:
                        worse_streak += 1
                    else:
                        worse_streak = 0
                    if worse_streak >= m:
                        anderson_disabled = True
                        dx_cols.clear()
                        df_cols.clear()
                if res <= self.tol:
                    self.last_iters = it + 1
                    self.last_residual = res
                    return y, self.last_iters, self.last_residual

                if it == 0 or anderson_disabled:
                    x_next = y
                else:
                    # Update history with last delta
                    dx = (x - x_prev).detach()
                    df = (r - r_prev).detach()
                    # Maintain rolling window of length m
                    dx_cols.append(dx)
                    df_cols.append(df)
                    if len(dx_cols) > m:
                        dx_cols = dx_cols[-m:]
                        df_cols = df_cols[-m:]
                    # Build G and Y matrices: [n, k]
                    G = torch.stack(df_cols, dim=1) if len(df_cols) > 0 else None
                    Y = torch.stack(dx_cols, dim=1) if len(dx_cols) > 0 else None
                    if G is None or Y is None:
                        x_next = y
                    else:
                        # Solve min ||G γ - r||_2
                        try:
                            # Resolve least-squares solver in a version-tolerant way
                            lstsq_fn = getattr(torch.linalg, "lstsq", None)
                            if callable(lstsq_fn):
                                sol = lstsq_fn(G, r)
                                gamma = sol.solution
                            else:
                                # Fallback to pseudo-inverse if lstsq is unavailable
                                gamma = torch.linalg.pinv(G) @ r
                            # x_{k+1} = x_k - α (r_k - Y γ)
                            x_next = x - damping * (r - (Y @ gamma))
                        except Exception:
                            # Robust fallback to vanilla update if least-squares fails
                            x_next = y
                            dx_cols.clear()
                            df_cols.clear()

                # Detect divergence or NaNs
                if not torch.isfinite(x_next).all():
                    # fallback to vanilla update
                    x_next = y
                # Ensure Anderson step is never worse than vanilla: enforce monotone progress
                x_next = torch.maximum(x_next, y)

                delta = sup_norm(x_next - x)
                if delta > last_delta * 5.0 and it > m:
                    # diverging; permanently disable Anderson and fallback to vanilla
                    x_next = y
                    anderson_disabled = True
                    dx_cols.clear()
                    df_cols.clear()
                    worse_streak = 0

                # Prepare for next iter
                x_prev = x
                r_prev = r
                last_delta = delta
                last_res = res
                x = torch.clamp(x_next, 0.0, 1.0)
                it += 1

            # Max iters reached
            y = f_vec(x)
            self.last_iters = it
            self.last_residual = sup_norm(y - x)
            return y, self.last_iters, self.last_residual

        # Vanilla fixed-point iteration
        it = 0
        while it < self.max_iters:
            y = f_vec(x)
            r = y - x
            res = sup_norm(r)
            delta = sup_norm(y - x)
            if res <= self.tol or delta <= self.tol:
                self.last_iters = it + 1
                self.last_residual = min(res, delta)
                return y, self.last_iters, self.last_residual
            if not torch.isfinite(y).all():
                break
            if delta > last_delta * 5.0:
                # Divergence detected; bail
                break
            last_delta = delta
            last_res = res
            x = torch.clamp(y, 0.0, 1.0)
            it += 1

        # Max iters reached
        y = f_vec(x)
        self.last_iters = it
        self.last_residual = sup_norm(y - x)
        return y, self.last_iters, self.last_residual

    def forward(
        self,
        program: Program,
        device: "torch.device | None" = None,
        dtype: "torch.dtype | None" = None,
    ) -> Dict[str, "torch.Tensor"]:
        """
        Solve for the equilibrium store (dict of predicate tensors).
        """
        # Determine device/dtype defaults from facts if not provided
        if device is None or dtype is None:
            if program.facts:
                any_fact = next(iter(program.facts.values()))
                if device is None:
                    device = any_fact.device
                if dtype is None:
                    dtype = any_fact.dtype
            else:
                device = device or torch.device("cpu")
                dtype = dtype or torch.float32
        assert device is not None and dtype is not None

        pack, shape_map = self._build_state_pack(program, device, dtype)
        derived_names = list(pack.names)

        # Collect parameter tensors (facts), filtering those that require grad (θ)
        facts_map: Dict[str, "torch.Tensor"] = dict(program.facts)
        param_names: List[str] = [k for k, v in facts_map.items() if isinstance(v, torch.Tensor) and v.requires_grad]
        params: List["torch.Tensor"] = [facts_map[k] for k in param_names]
        # Materialize interventions (masks/values) once on the correct device/dtype
        intervention_masks: Optional[Dict[str, "torch.Tensor"]] = None
        intervention_values: Optional[Dict[str, "torch.Tensor"]] = None
        overridden_count: int = 0
        do_params: List["torch.Tensor"] = []
        if self.interventions is not None:
            base_template = program.empty_store(device=device, dtype=dtype)
            for k, v in facts_map.items():
                base_template[k] = v.to(device=device, dtype=dtype)
            intervention_masks = self.interventions.masks_for(base_template)
            intervention_values = self.interventions.values_for(base_template)
            overridden_count = int(sum(int(m.sum().item()) for m in intervention_masks.values()))
            # Collect any learnable do-values to enable gradient flow to them
            for spec in self.interventions.specs:
                if getattr(spec, "requires_grad", False) and torch.is_tensor(spec.value) and spec.value.requires_grad:
                    do_params.append(spec.value)

        # Solve equilibrium in vectorized space
        x_star, iters, res = self._solve_equilibrium(
            program, pack, facts_map, device, dtype, masks=intervention_masks, values=intervention_values
        )
        self.last_iters = iters
        self.last_residual = res

        # Wrap with implicit autograd for backward
        meta = {
            "program": program,
            "derived_names": derived_names,
            "shape_map": shape_map,
            "param_names": param_names,
            "kernel_selection": self.kernel_selection,
            "sparse_threshold": self.sparse_threshold,
            "lin_solve": self.lin_solve,
            "max_lin_iters": self.max_lin_iters,
            "lin_tol": self.lin_tol,
            "lin_damping": self.lin_damping,
            "intervention_masks": intervention_masks,
            "intervention_values": intervention_values,
        }

        # If no state variables (nothing derived), return store directly
        base = program.empty_store(device=device, dtype=dtype)
        for k, v in facts_map.items():
            base[k] = v.to(device=device, dtype=dtype)

        # Populate lightweight run diagnostics
        self.last_stats = {
            "iterations": int(self.last_iters),
            "converged": bool(self.last_residual <= self.tol),
            "residual": float(self.last_residual),
            "tol": float(self.tol),
            "solver": str(self.solver),
            "anderson_m": int(self.anderson_m),
            "anderson_damping": float(self.anderson_damping),
            "lin_solve": str(self.lin_solve),
            "max_lin_iters": int(self.max_lin_iters),
            "lin_tol": float(self.lin_tol),
            "lin_damping": float(self.lin_damping),
            "kernel_selection": str(self.kernel_selection),
            "sparse_threshold": float(self.sparse_threshold),
            "interventions": int(overridden_count),
        }

        if pack.total == 0:
            return base

        params_all: List["torch.Tensor"] = list(params) + list(do_params)
        x_leaf = ImplicitFixedPoint.apply(x_star.detach(), *params_all, meta)  # type: ignore[arg-type]
        out_store = pack.unpack_into(x_leaf, base)
        # Numerical guards
        for k in out_store.keys():
            t = out_store[k]
            if torch.is_floating_point(t):
                out_store[k] = torch.clamp(t, 0.0, 1.0)
        return out_store

    # Alias for API parity if desired
    def run(self, program: Program, device: "torch.device | None" = None, dtype: "torch.dtype | None" = None) -> Dict[str, "torch.Tensor"]:
        return self.forward(program, device=device, dtype=dtype)