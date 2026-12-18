"""Zero-sync bucketed attention and SageAttention dispatch for SeedVR2."""
from dataclasses import dataclass
from importlib import import_module

import torch
from torch import nn
from torch.nn import functional as F

_UNSUPPORTED_ERRORS = (
    "not supported",
    "unsupported",
    "only support",
    "no kernel image",
    "not compiled",
    "invalid device function",
)


def _is_unsupported(exc):
    return any(s in str(exc).lower() for s in _UNSUPPORTED_ERRORS)


def _load_sageattn():
    try:
        return getattr(import_module("sageattention"), "sageattn", None)
    except (ImportError, OSError, RuntimeError):
        return None


@dataclass(frozen=True)
class BucketPlan:
    total_tokens: int
    num_seqlens: int
    buckets: tuple[tuple[int, int, int, int], ...]
    perm: torch.Tensor | None
    inv_perm: torch.Tensor | None
    is_identity: bool

    @classmethod
    def from_cu_seqlens(cls, cu_seqlens, *, device):
        seqlens = cu_seqlens.tolist()
        total_tokens = int(seqlens[-1]) if seqlens else 0
        num_seqlens = len(seqlens)
        if num_seqlens <= 1 or total_tokens == 0:
            return cls(total_tokens, num_seqlens, (), None, None, True)

        groups = {}
        for idx in range(num_seqlens - 1):
            start, end = int(seqlens[idx]), int(seqlens[idx + 1])
            length = end - start
            if length > 0:
                groups.setdefault(length, []).append((start, end))

        if not groups:
            return cls(total_tokens, num_seqlens, (), None, None, True)

        if len(groups) == 1:
            seq_len, spans = next(iter(groups.items()))
            if len(spans) * seq_len == total_tokens and all(
                spans[i][0] == i * seq_len for i in range(len(spans))
            ):
                return cls(total_tokens, num_seqlens, ((0, total_tokens, len(spans), seq_len),), None, None, True)

        ordered = sorted(groups.items(), key=lambda kv: (len(kv[1]) * kv[0], kv[0]), reverse=True)
        perm_parts = []
        buckets = []
        offset = 0
        for seq_len, spans in ordered:
            count = len(spans)
            for start, end in spans:
                perm_parts.append(torch.arange(start, end, dtype=torch.long, device=device))
            next_offset = offset + count * seq_len
            buckets.append((offset, next_offset, count, seq_len))
            offset = next_offset

        perm = torch.cat(perm_parts, dim=0)
        if perm.numel() == total_tokens and torch.equal(
            perm, torch.arange(total_tokens, dtype=torch.long, device=device)
        ):
            return cls(total_tokens, num_seqlens, tuple(buckets), None, None, True)

        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(total_tokens, dtype=torch.long, device=device)
        return cls(total_tokens, num_seqlens, tuple(buckets), perm, inv_perm, False)


class SageVarlen(nn.Module):
    def __init__(self, kernel, fallback, context=None):
        super().__init__()
        self.kernel = kernel
        self.fallback = fallback
        self.context = context if context is not None else {}

    def forward(self, *args, **kwargs):
        try:
            out = self.kernel(*args, **kwargs)
            self.context["active_backend"] = "sageattn_2_varlen"
            return out
        except (ImportError, NotImplementedError, OSError):
            pass
        except (RuntimeError, AssertionError) as exc:
            if not _is_unsupported(exc):
                raise
        return self.fallback(*args, **kwargs)


class BucketedVarlenAttention(nn.Module):
    """Group equal-length windows into batched dense attention with zero per-tile CPU sync."""

    def __init__(self, fallback, *, window_method=None, backend="auto",
                 plan_cache=None, context=None, sageattn_fn=None):
        super().__init__()
        self.fallback = fallback
        self.window_method = window_method
        self.backend = backend
        self.plan_cache = plan_cache if plan_cache is not None else {}
        self.context = context if context is not None else {}
        self.sageattn_fn = sageattn_fn

    @property
    def active_backend(self):
        return self.context.get("active_backend", "sdpa")

    def _run_bucket(self, q_b, k_b, v_b, deterministic):
        if (self.sageattn_fn is not None and self.backend in ("auto", "sageattention")
                and q_b.is_cuda and q_b.dtype in (torch.float16, torch.bfloat16)
                and q_b.size(-1) in (64, 96, 128) and not deterministic):
            try:
                out = self.sageattn_fn(q_b, k_b, v_b, tensor_layout="NHD", is_causal=False)
                self.context["active_backend"] = "sageattn_1"
                return out.to(v_b.dtype)
            except (ImportError, NotImplementedError, OSError):
                self.sageattn_fn = None
            except (RuntimeError, AssertionError) as exc:
                if not _is_unsupported(exc):
                    raise
                self.sageattn_fn = None

        self.context.setdefault("active_backend", "sdpa")
        if self.context.get("active_backend") == "sageattn_1" and self.sageattn_fn is None:
            self.context["active_backend"] = "sdpa"
        out = F.scaled_dot_product_attention(
            q_b.transpose(1, 2),
            k_b.transpose(1, 2),
            v_b.transpose(1, 2),
            is_causal=False,
        )
        return out.transpose(1, 2)

    def forward(self, q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None, **kwargs):
        if cu_seqlens_q is not cu_seqlens_k and not torch.equal(cu_seqlens_q, cu_seqlens_k):
            return self.fallback(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, **kwargs)

        shape_key = self.context.get("shape_key")
        key = (self.window_method, shape_key) if shape_key is not None else (id(cu_seqlens_q), cu_seqlens_q.numel())
        plan = self.plan_cache.get(key)
        if plan is None or plan.total_tokens != q.size(0) or plan.num_seqlens != cu_seqlens_q.numel():
            plan = BucketPlan.from_cu_seqlens(cu_seqlens_q, device=q.device)
            self.plan_cache[key] = plan

        if not plan.buckets:
            return q.new_empty(q.shape)

        deterministic = bool(kwargs.get("deterministic", False))
        _, heads, head_dim = q.shape
        if plan.is_identity:
            q_p, k_p, v_p = q, k, v
        else:
            q_p, k_p, v_p = q[plan.perm], k[plan.perm], v[plan.perm]

        if len(plan.buckets) == 1:
            _, _, count, seq_len = plan.buckets[0]
            out_p = self._run_bucket(
                q_p.reshape(count, seq_len, heads, head_dim),
                k_p.reshape(count, seq_len, heads, head_dim),
                v_p.reshape(count, seq_len, heads, head_dim),
                deterministic,
            ).reshape(plan.total_tokens, heads, head_dim)
        else:
            out_p = torch.empty_like(q_p)
            for start, end, count, seq_len in plan.buckets:
                out_p[start:end] = self._run_bucket(
                    q_p[start:end].reshape(count, seq_len, heads, head_dim),
                    k_p[start:end].reshape(count, seq_len, heads, head_dim),
                    v_p[start:end].reshape(count, seq_len, heads, head_dim),
                    deterministic,
                ).reshape(end - start, heads, head_dim)

        return out_p if plan.is_identity else out_p[plan.inv_perm]


def patch_attention(model, backend, device):
    """Use SageAttention 2 varlen when available, otherwise zero-sync bucketed SageAttention 1 / SDPA."""
    device = torch.device(device)
    sm_ok = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    varlen_kernel = None
    sageattn_fn = None
    active_backend = "sdpa"

    if backend != "sdpa" and sm_ok:
        try:
            from src.optimization import compatibility
            if compatibility.SAGE_ATTN_2_AVAILABLE:
                varlen_kernel = compatibility.call_sage_attn_2_varlen
                active_backend = "sageattn_2_varlen"
        except Exception:
            varlen_kernel = None
        if varlen_kernel is None:
            sageattn_fn = _load_sageattn()
            if sageattn_fn is not None:
                active_backend = "sageattn_1"

    plan_cache = {}
    context = {"shape_key": None, "active_backend": active_backend}
    model._seedvr2_attn_ctx = context

    for idx, block in enumerate(model.blocks):
        attn = block.attn.attn
        attn.attention_mode = "sdpa"
        window_method = getattr(block.attn, "window_method", f"block_{idx % 2}")
        bucketed = BucketedVarlenAttention(
            attn,
            window_method=window_method,
            backend=backend,
            plan_cache=plan_cache,
            context=context,
            sageattn_fn=sageattn_fn,
        )
        block.attn.attn = SageVarlen(varlen_kernel, bucketed, context=context) if varlen_kernel is not None else bucketed
    return model
