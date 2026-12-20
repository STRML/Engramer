"""L1 multinomial memory with frozen, suffix-conditioned reference logits."""

from __future__ import annotations

from itertools import groupby

import numpy as np


def solve_residual(logits, tokens, counts, l1):
    """Exact KKT solution for one shared reference distribution per context.

    Only observed target columns may change. Work in log space to avoid
    underflow for low-probability targets. No gradient through the base LM.
    """
    if isinstance(l1, bool) or not np.isfinite(l1) or not 1e-12 <= float(l1) < 1:
        raise ValueError("l1 must be between 1e-12 and 1")
    l1 = float(l1)
    z = np.asarray(logits, dtype=np.float64)
    if (
        z.ndim != 1
        or not len(z)
        or np.isnan(z).any()
        or (z == np.inf).any()
        or not np.isfinite(z).any()
    ):
        raise ValueError("expected finite or -inf-masked reference logits")
    z = z - np.logaddexp.reduce(z)
    t = np.asarray(tokens, dtype=np.int64)
    c = np.asarray(counts, dtype=np.float64)
    if (
        t.ndim != 1
        or not len(t)
        or c.shape != t.shape
        or not np.isfinite(c).all()
        or np.any(c <= 0)
        or np.any((t < 0) | (t >= len(z)))
        or len(np.unique(t)) != len(t)
    ):
        raise ValueError("expected unique in-range target tokens with positive counts")
    f_scaled = c / float(np.max(c))
    f = f_scaled / f_scaled.sum()
    lower, upper = np.maximum(f - l1, 0.0), f + l1
    z_t = z[t]
    finite_obs = np.isfinite(z_t)
    if np.any(~finite_obs & (lower > 0)):
        raise ValueError("observed target with positive lower bound has -inf reference logit")
    if not finite_obs.any():
        return np.zeros(len(t), dtype=np.float32)

    with np.errstate(divide="ignore"):
        ll, lu = np.log(lower), np.log(upper)
    other = np.ones(len(z), dtype=bool)
    other[t] = False
    outside = float(np.logaddexp.reduce(z[other], initial=-np.inf))
    obs_upper_sum = float(upper[finite_obs].sum())
    if outside == -np.inf:
        if obs_upper_sum < 1.0 - 1e-12:
            raise ValueError("infeasible -inf reference support")
        if int(finite_obs.sum()) == 1:
            return np.zeros(len(t), dtype=np.float32)
        if obs_upper_sum <= 1.0:
            w_boundary = np.zeros(len(t), dtype=np.float64)
            shift = float(np.max(lu[finite_obs] - z_t[finite_obs]))
            w_boundary[finite_obs] = lu[finite_obs] - (z_t[finite_obs] + shift)
            w_boundary[np.abs(w_boundary) < 1e-10] = 0.0
            f32_info = np.finfo(np.float32)
            return np.clip(w_boundary, f32_info.min, f32_info.max).astype(np.float32)

    rem = max(1.0 - float(lower[finite_obs].sum()), 1e-15)
    top_anchor = max(float(z_t[finite_obs].max()), outside)
    lo = min(-40.0, float(np.log(rem / (len(t) + 1))) - 4.0 - top_anchor)
    hi_bounds = []
    if obs_upper_sum > 1.0:
        hi_bounds.append(float(np.max(lu[finite_obs] - z_t[finite_obs])) + 2.0)
    if outside > -np.inf:
        hi_bounds.append(-outside + 2.0)
    hi = min(hi_bounds)

    z_obs, ll_obs, lu_obs = z_t[finite_obs], ll[finite_obs], lu[finite_obs]
    # Up to 1075 steps guarantees 1-ULP convergence across the entire float64 range.
    for _ in range(1075):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        p = np.clip(z_obs + mid, ll_obs, lu_obs)
        mass = np.logaddexp(np.logaddexp.reduce(p), outside + mid)
        if mass < 0:
            lo = mid
        else:
            hi = mid
    w = np.zeros(len(t), dtype=np.float64)
    reference = z_obs + 0.5 * (lo + hi)
    w[finite_obs] = np.clip(reference, ll_obs, lu_obs) - reference
    w[np.abs(w) < 1e-10] = 0.0
    f32_info = np.finfo(np.float32)
    return np.clip(w, f32_info.min, f32_info.max).astype(np.float32)


def fit_reference(table, model, vocab_size, l1, batch_size):
    import torch

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    if getattr(model.config, "is_encoder_decoder", False):
        raise ValueError("expected a decoder-only causal LM")
    if model.get_input_embeddings().num_embeddings < vocab_size:
        raise ValueError("model vocabulary is smaller than memory vocabulary")
    device = model.get_input_embeddings().weight.device
    weights = {}
    training = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        with torch.inference_mode():
            for _, group in groupby(sorted(table, key=len), key=len):
                keys = list(group)
                for start in range(0, len(keys), batch_size):
                    rows = keys[start : start + batch_size]
                    logits = model(
                        input_ids=torch.tensor(rows, device=device), use_cache=False
                    ).logits[:, -1]
                    if logits.shape[-1] < vocab_size:
                        raise ValueError("model output vocabulary is smaller than vocab_size")
                    # Retain full output logits so any padded columns contribute
                    # to the outside normalization mass exactly as at generation time.
                    for key, z in zip(rows, logits.float().cpu().numpy()):
                        counts = table[key]
                        weights[key] = solve_residual(
                            z, list(counts), list(counts.values()), l1
                        )
    finally:
        for module, flag in training:
            module.training = flag
    return np.concatenate([weights[k] for k in table])
