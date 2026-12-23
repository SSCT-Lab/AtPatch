"""Intercept self-attention in a single eager forward on the calling thread."""

from inspect import signature
from math import sqrt

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode


def redistribute(
    attention: Tensor,
    reference: Tensor,
    flags: Tensor,
    *,
    rescale: bool = True,
    allowed: Tensor | None = None,
) -> Tensor:
    """Replace selected keys simultaneously, independently for each query and head.

    Reference maps can be shared [heads, queries, keys] or have the same
    [batch, heads, queries, keys] shape as attention. Flags are [batch, keys].
    A boolean allow-list can restrict the reference to visible keys.
    """
    if (
        attention.ndim != 4
        or reference.shape not in (attention.shape[1:], attention.shape)
        or flags.shape != (attention.size(0), attention.size(-1))
    ):
        raise ValueError("Expected [B,H,N,N] maps, shared or batched references and [B,N] flags")
    if not flags.any():
        return attention
    compute_type = torch.float64 if attention.dtype == torch.float64 else torch.float32
    a = attention.to(compute_type)
    q = reference.to(compute_type)
    selected = flags[:, None, None, :].bool()
    if allowed is not None:
        selected = selected & allowed
        q = q.masked_fill(~allowed, 0)
        q = q / q.sum(-1, keepdim=True).clamp_min(1e-30)
    if not rescale:
        return torch.where(selected, q, a).to(attention.dtype)
    fixed = torch.where(selected, q, 0.0)
    remaining = a.masked_fill(selected, 0.0)
    mass = remaining.sum(-1, keepdim=True)
    budget = (1.0 - fixed.sum(-1, keepdim=True)).clamp_min(0.0)
    result = fixed + (remaining / mass.clamp_min(1e-30)) * budget
    # All keys selected, or softmax underflow left no usable proportions.
    result = torch.where(mass > 1e-30, result, q)
    valid = selected.any(-1, keepdim=True) & (q.sum(-1, keepdim=True) > 0)
    return torch.where(valid, result.to(attention.dtype), attention)


_MHA = signature(F.multi_head_attention_forward)


class AttentionMode(TorchFunctionMode):
    """Visit each materialized map before aggregation with V. No global monkey-patching."""

    def __init__(self, visit):
        self.visit = visit

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.scaled_dot_product_attention:
            return self._sdpa(*args, **kwargs)
        if func is F.multi_head_attention_forward:
            bound = _MHA.bind(*args, **kwargs)
            bound.apply_defaults()
            return self._mha(bound.arguments)
        result = func(*args, **kwargs)
        if func in (F.softmax, torch.softmax, Tensor.softmax):
            dim = args[1] if len(args) > 1 else kwargs.get("dim")
            if result.ndim == 4 and result.size(-2) == result.size(-1) and dim in (-1, 3):
                logits = args[0] if args else kwargs["input"]
                # Do not confuse softmax underflow with masked-out keys.
                allowed = torch.isfinite(logits) & (logits > -1e4)
                return self.visit(result.nan_to_num(), allowed)
        return result

    def _sdpa(
        self,
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        *,
        scale=None,
        enable_gqa=False,
    ):
        if dropout_p or enable_gqa or query.ndim != 4 or query.shape != key.shape:
            raise ValueError("Use dense [B,H,N,D] self-attention with dropout_p=0 and no GQA")
        factor = scale if scale is not None else 1 / sqrt(query.size(-1))
        dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
        scores = query.to(dtype) @ key.to(dtype).transpose(-1, -2) * factor
        allowed = None
        if is_causal:
            allowed = torch.ones(scores.shape[-2:], device=scores.device, dtype=torch.bool).tril()
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                visible = attn_mask
            else:
                scores = scores + attn_mask
                visible = torch.isfinite(attn_mask) & (attn_mask > -1e4)
            allowed = visible if allowed is None else allowed & visible
        if allowed is not None:
            scores = scores.masked_fill(~allowed, -torch.inf)
        weights = scores.softmax(-1).nan_to_num().to(value.dtype)
        return self.visit(weights, allowed) @ value

    def _mha(self, p):
        # Let PyTorch handle masks, projection variants and averaging conventions.
        if p["query"].ndim != 3 or p["is_causal"] and p["attn_mask"] is None:
            raise ValueError("Use batched MultiheadAttention with an explicit causal mask")
        if p["training"] and p["dropout_p"]:
            raise ValueError("Set the model to eval mode before patching")
        if p["bias_k"] is not None or p["add_zero_attn"] or p["static_v"] is not None:
            raise ValueError("Extra and static attention keys are unsupported")
        out, weights = F.multi_head_attention_forward(
            **{**p, "need_weights": True, "average_attn_weights": False}
        )
        # A fully masked query has a zero context in SDPA. PyTorch's explicit
        # weight path instead gives NaN, so rebuild the context for masked calls.
        masked = p["attn_mask"] is not None or p["key_padding_mask"] is not None
        if masked:
            weights = weights.nan_to_num()
        if weights.shape[-1] != weights.shape[-2]:
            raise ValueError("Only square self-attention maps are supported")
        patched = self.visit(weights, weights > 0 if masked else None)
        if patched is not weights or masked:
            v_weight = (
                p["v_proj_weight"]
                if p["use_separate_proj_weight"]
                else p["in_proj_weight"].chunk(3)[2]
            )
            bias = p["in_proj_bias"]
            v = F.linear(p["value"], v_weight, None if bias is None else bias.chunk(3)[2])
            n, b, d = v.shape
            v = v.transpose(0, 1).reshape(b, n, p["num_heads"], -1).transpose(1, 2)
            merged = (patched @ v).transpose(1, 2).reshape(b, n, d).transpose(0, 1)
            out = F.linear(merged, p["out_proj_weight"], p["out_proj_bias"])
        if not p["need_weights"]:
            return out, None
        return out, patched.mean(1) if p["average_attn_weights"] else patched
