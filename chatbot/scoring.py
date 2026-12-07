"""
scoring.py
----------
Combines BM25 (sparse) and cosine-similarity (dense) scores into one final,
confidence-gated ranking. This is the "Score Normalization -> Weighted
Score Fusion -> Confidence Calculation" stage of the pipeline.

Design notes:
  - Min-max normalization is done PER QUERY, over the current candidate pool
    only (not the whole dataset) -- this makes BM25's unbounded score scale
    and cosine's 0-1 scale comparable enough to combine with fixed weights.
  - Weighted fusion (config.BM25_WEIGHT / config.COSINE_WEIGHT) lets BM25's
    exact-term-matching strength and cosine's paraphrase-understanding
    strength both contribute, rather than picking one.
  - Confidence requires BOTH a good fused score AND genuine absolute signal
    from at least one method (see MIN_BM25_SCORE / MIN_COSINE_SCORE in
    config.py) -- pure normalized/ranked scores have no way to express "none
    of these are actually relevant," since even an irrelevant query still
    has a "highest scoring" candidate among the pool that normalizes to 1.0.
"""

import numpy as np

from . import config


def _min_max_normalize(scores: dict) -> dict:
    """
    scores: {idx: raw_score}. Returns {idx: normalized_score in [0,1]}.
    If all scores are equal (including all-zero), returns 0.0 for everything
    -- there's no meaningful ranking signal to normalize.
    """
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return {idx: 0.0 for idx in scores}
    return {idx: (v - lo) / (hi - lo) for idx, v in scores.items()}


def fuse_scores(bm25_scores: np.ndarray, cosine_scores: np.ndarray, pool_size: int = None):
    """
    bm25_scores, cosine_scores: full arrays, one raw score per FAQ row
    (same order, same length).

    Returns a list of (idx, raw_bm25, raw_cosine, fused_score), sorted by
    fused_score descending, restricted to the union of the top `pool_size`
    candidates from EACH method (default: config.CANDIDATE_POOL).
    """
    pool_size = pool_size or config.CANDIDATE_POOL
    n = len(bm25_scores)
    pool_size = min(pool_size, n)

    bm25_top_idx = np.argsort(-bm25_scores)[:pool_size]
    cosine_top_idx = np.argsort(-cosine_scores)[:pool_size]
    pool_idx = set(int(i) for i in bm25_top_idx) | set(int(i) for i in cosine_top_idx)

    bm25_pool = {idx: float(bm25_scores[idx]) for idx in pool_idx}
    cosine_pool = {idx: float(cosine_scores[idx]) for idx in pool_idx}

    bm25_norm = _min_max_normalize(bm25_pool)
    cosine_norm = _min_max_normalize(cosine_pool)

    fused = []
    for idx in pool_idx:
        fused_score = (
            config.BM25_WEIGHT * bm25_norm[idx] + config.COSINE_WEIGHT * cosine_norm[idx]
        )
        fused.append((idx, bm25_pool[idx], cosine_pool[idx], fused_score))

    fused.sort(key=lambda c: c[3], reverse=True)
    return fused


def compute_confidence(raw_bm25: float, raw_cosine: float, fused_score: float) -> bool:
    """
    A match is confident only if the fused score clears the threshold AND
    at least one of the underlying methods found genuine absolute signal
    (not just a relatively-best-of-a-bad-bunch candidate).
    """
    has_real_signal = raw_bm25 > config.MIN_BM25_SCORE or raw_cosine > config.MIN_COSINE_SCORE
    return fused_score >= config.CONFIDENCE_THRESHOLD and has_real_signal