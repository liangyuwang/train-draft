"""Compare local full-sequence Gated DeltaNet attention from a fresh zero state."""
from __future__ import annotations

from ._component import activation_shape, local_module_case, operation_candidates
from tierweave.benchmarking import BenchmarkCase, BenchmarkNotApplicable, BenchmarkUnavailable
from tierweave.modeling.gpt import GPTConfig
from tierweave.modeling.gpt.components.attention.gated_delta import GATED_DELTA_OPERATION


def gated_delta_candidates() -> tuple[str, ...]:
    """Discover implementations of the same recurrence and projection family."""
    return operation_candidates("attention", GATED_DELTA_OPERATION)


def gated_delta_case(*, shape: tuple[int, int, int] = (2, 8, 64), num_heads: int = 4,
                     bias: bool = True, mode: str = "training", dtype: str = "float32",
                     device: str = "cpu", seed: int = 2026, rtol: float | None = None,
                     atol: float | None = None) -> BenchmarkCase:
    """Measure all projections, gates, recurrence and per-head output normalization."""
    if mode not in ("training", "prefill"):
        raise ValueError("Gated DeltaNet mode must be training or prefill")
    shape = activation_shape(shape)
    batch, length, width = shape
    config = GPTConfig(vocab_size=1, max_seq_len=length, num_layers=1, hidden_size=width,
                       num_heads=num_heads, bias=bias)
    head_dim = width // num_heads
    scale = head_dim ** -0.5
    qk_norm_eps = 1e-6
    shapes = {"A_log": (num_heads,), "dt_bias": (num_heads,), "o_norm.weight": (head_dim,)}
    for projection in ("q", "k", "v", "a", "b", "g", "o"):
        outputs = num_heads if projection in ("a", "b") else width
        shapes[f"{projection}_proj.weight"] = (outputs, width)
        if bias:
            shapes[f"{projection}_proj.bias"] = (outputs,)

    def build_module(builder):
        if builder.components.attention == "fla_gated_delta":
            import torch

            if head_dim not in (16, 32, 64, 128):
                raise BenchmarkNotApplicable("fla_gated_delta requires head_dim in {16,32,64,128}")
            if torch.version.hip is not None or torch.cuda.get_device_capability()[0] < 8:
                raise BenchmarkUnavailable("fla_gated_delta requires NVIDIA CUDA with compute capability >= 8")
        module = builder.component("attention")
        return module, module

    def functional(torch, hidden, weights):
        F = torch.nn.functional
        wide = torch.float64 if hidden.dtype == torch.float64 else torch.float32

        def project(name, value=hidden):
            return F.linear(value, weights[f"{name}_proj.weight"], weights.get(f"{name}_proj.bias"))

        def normalized(name):
            value = F.silu(project(name)).unflatten(-1, (num_heads, head_dim)).to(wide)
            unit = value * torch.rsqrt(value.square().sum(-1, keepdim=True) + qk_norm_eps)
            # The recurrence consumes Q and K rounded to the activation dtype.
            return unit.to(hidden.dtype).to(wide)

        q, k = normalized("q"), normalized("k")
        v = F.silu(project("v")).unflatten(-1, (num_heads, head_dim)).to(wide)
        rate = F.softplus(project("a").to(wide) + weights["dt_bias"].to(wide))
        decay = (-weights["A_log"].to(wide).exp() * rate).exp()
        beta = project("b").to(wide).sigmoid()
        state = q.new_zeros(batch, num_heads, head_dim, head_dim)
        outputs = []
        for t in range(length):
            state = decay[:, t, :, None, None] * state
            key = k[:, t, :, :, None]
            error = v[:, t] - (key * state).sum(-2)
            state = state + key * (beta[:, t, :, None] * error).unsqueeze(-2)
            outputs.append(((q[:, t] * scale).unsqueeze(-1) * state).sum(-2))
        attended = torch.stack(outputs, dim=1).to(hidden.dtype).to(wide)
        norm = attended * torch.rsqrt(attended.square().mean(-1, keepdim=True) + config.norm_eps)
        gate = F.silu(project("g").to(wide).unflatten(-1, (num_heads, head_dim)))
        gated = norm * weights["o_norm.weight"].to(wide) * gate
        return project("o", gated.flatten(2).to(hidden.dtype))

    def formula(hidden, weights):
        """Check the baseline on CPU with explicit affine maps and transposed state matrices."""
        import torch

        wide = torch.float64 if hidden.dtype == torch.float64 else torch.float32

        def affine(name, value=hidden):
            matrix = weights[f"{name}_proj.weight"].T
            if not bias:
                return value @ matrix
            projected = torch.addmm(weights[f"{name}_proj.bias"], value.flatten(0, 1), matrix)
            return projected.unflatten(0, (batch, length))

        def vector(name):
            x = affine(name).reshape(batch, length, num_heads, head_dim)
            value = torch.nn.functional.silu(x).to(wide)
            if name == "v":
                return value
            inverse_norm = (value.square().sum(-1, keepdim=True) + qk_norm_eps).rsqrt()
            return (value * inverse_norm).to(hidden.dtype).to(wide)

        query, key, value = (vector(name) for name in ("q", "k", "v"))
        step = affine("a").to(wide) + weights["dt_bias"].to(wide)
        decay = (-step.logaddexp(step.new_zeros(())) * weights["A_log"].to(wide).exp()).exp()
        strength = affine("b").to(wide).sigmoid()
        memory = value.new_zeros(batch, num_heads, head_dim, head_dim)
        outputs = []
        for t in range(length):
            previous = memory * decay[:, t, :, None, None]
            k = key[:, t].unsqueeze(-1)
            residual = value[:, t].unsqueeze(-1) - previous @ k
            memory = previous + (strength[:, t, :, None, None] * residual) @ k.transpose(-1, -2)
            outputs.append((memory @ (query[:, t] * scale).unsqueeze(-1)).squeeze(-1))
        output = torch.stack(outputs, dim=1).to(hidden.dtype).to(wide)
        inverse_rms = (output.square().mean(-1, keepdim=True) + config.norm_eps).rsqrt()
        gate = affine("g").to(wide)
        gated = (output * inverse_rms * weights["o_norm.weight"].to(wide)).flatten(2) * (gate * gate.sigmoid())
        return affine("o", gated.to(hidden.dtype))

    return local_module_case(
        kind="attention", operation=GATED_DELTA_OPERATION, reference="functional", functional=functional,
        formula=formula, build_module=build_module, config=config, shape=shape, dtype=dtype,
        device=device, mode=mode, seed=seed, rtol=rtol, atol=atol,
        parameter_schema="gated_delta.qkv_decay_beta_gated_rms_projection.v1",
        parameter_layout_recipe="attention.gated_delta.direct.v1", state_shapes=shapes,
        weight_scale=lambda name: 1.0 if name == "o_norm.weight" else width ** -0.5,
        conditions={"num_heads": num_heads, "head_dim": head_dim, "value_head_dim": head_dim,
                    "bias": bias, "qk_norm_eps": qk_norm_eps, "norm_eps": config.norm_eps,
                    "scale": scale, "initial_state": "zero", "dropout": config.dropout, "cache": False},
        timing_scope="completed local Gated DeltaNet " + ("forward and backward" if mode == "training" else "forward"),
    )


__all__ = ("gated_delta_case", "gated_delta_candidates")
