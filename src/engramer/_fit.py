"""Fit independent, L1-regularized multinomial logit models in a single batch."""

from collections.abc import Iterable
from operator import index

import numpy as np


def count_transitions(
    sequences: Iterable[Iterable[int]], vocab_size: int, min_order: int, max_order: int
) -> dict[tuple[int, ...], dict[int, int]]:
    counts = {}
    for sequence in sequences:
        # Reset the prefix for each document. Never learn transitions across boundaries.
        ids = tuple(map(index, sequence))
        if ids and (min(ids) < 0 or max(ids) >= vocab_size):
            raise ValueError("token IDs must be in [0, vocab_size)")
        for order in range(min_order, min(max_order + 1, len(ids))):
            for end in range(order, len(ids)):
                targets = counts.setdefault(ids[end - order : end], {})
                token = ids[end]
                targets[token] = targets.get(token, 0) + 1
    return counts


def fit_logits(
    counts: np.ndarray, offsets: np.ndarray, vocab_size: int, l1: float
) -> np.ndarray:
    """Solve L1-penalized softmax regression for one-hot contexts in CSR order.

    f is the within-context empirical distribution. Unobserved tokens have
    fixed zero logits and share a probability a = 1/Z. The L1 subgradient
    conditions give p_i = clip(a, f_i - l1, f_i + l1). The only unknown in
    each row is a, since the probabilities must sum to one.
    """
    if isinstance(l1, bool) or not np.isfinite(l1) or not 1e-12 <= float(l1) < 1:
        raise ValueError("l1 must be between 1e-12 and 1")
    starts = offsets[:-1]
    sizes = np.diff(offsets)
    row = np.repeat(np.arange(len(sizes)), sizes)
    freq = counts / np.add.reduceat(counts, starts)[row]
    lower, upper = freq - l1, freq + l1
    unseen = vocab_size - sizes

    # For most long suffixes only one continuation was seen. Start with the
    # solution for all positive lower bounds active and the rest at a.
    active = lower > 0
    free = vocab_size - np.add.reduceat(active.astype(np.int64), starts)
    a = np.add.reduceat(np.minimum(freq, l1), starts) / np.maximum(1, free)
    invalid = (active & (lower < a[row])) | (upper < a[row])
    retry = (free == 0) | np.logical_or.reduceat(invalid, starts)
    if retry.any():
        # Rows with additional zero or negative coefficients, including small
        # or fully covered vocabularies. Total mass is monotone in a.
        pick = retry[row]
        lo = np.full(retry.sum(), l1 / vocab_size)
        hi = np.ones_like(lo)
        left, right = lower[pick], upper[pick]
        group = np.repeat(np.arange(len(lo)), sizes[retry])
        first = np.cumsum(sizes[retry], dtype=np.int64) - sizes[retry]
        for _ in range(52):
            mid = np.sqrt(lo) * np.sqrt(hi)
            probabilities = np.clip(mid[group], left, right)
            mass = unseen[retry] * mid + np.add.reduceat(probabilities, first)
            lo = np.where(mass < 1, mid, lo)
            hi = np.where(mass < 1, hi, mid)
        a[retry] = hi

    baseline = a[row]
    probabilities = np.clip(baseline, lower, upper)
    logits = np.log(probabilities) - np.log(baseline)
    logits[np.abs(logits) < 1e-12] = 0.0
    return logits.astype(np.float32)
