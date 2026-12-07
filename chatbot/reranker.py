"""
reranker.py
-----------
Cross-encoder reranking -- the optional third stage of retrieval, applied
AFTER BM25+embedding fusion (scoring.py) and BEFORE confidence/threshold
logic (retrieval.py) touches the results.

Why this exists: BM25 and embeddings both score (query, doc) INDEPENDENTLY
-- a doc's cosine score doesn't know what BM25 saw and vice versa, and
neither ever looks at the query and doc TOGETHER as one input. A
cross-encoder does exactly that: it feeds (query, doc) into a single
transformer forward pass and lets attention compare both texts directly,
catching relevance signals bi-encoders structurally can't see.

DESIGN HISTORY (read before retuning):
  v1: full override -- cross-encoder ranking completely replaced fusion
      ranking for the top RERANK_TOP_N candidates. This fixed one real bug
      ("What is user onboarding?" beating "How can I register on the
      portal?" for the query "registration process") but ALSO caused
      regressions: for "complaint status", a well-tuned fusion ranking
      correctly had the general "How to Check Status of Complaint" above
      a narrow "Disposed but unsatisfied" edge-case FAQ -- the raw
      cross-encoder override flipped them based on a mild, likely
      domain-irrelevant preference (this cross-encoder is trained on
      generic mMARCO web passages, not this FAQ domain).
  v2 (this version): BLENDED scoring + a MARGIN GATE on the top spot.
      The cross-encoder's opinion is combined with the original fused
      score (RERANK_CE_WEIGHT controls how much say it gets) rather than
      replacing it outright. On top of that, the #1 fusion candidate can
      only be dethroned if the challenger wins by a real margin
      (RERANK_OVERRIDE_MARGIN) -- a close, ambiguous disagreement leaves
      the already-tuned fusion order alone. A decisive disagreement
      (like the onboarding case) still gets corrected.

Trade-off: cross-encoders can't precompute/cache document representations
the way embeddings can, since the model needs the query at inference time.
This is why it's a RERANKING stage over a small top-N pool from fusion,
never a first-pass retrieval method over the whole corpus.

IMPORTANT: this module only decides ORDER among the top-N candidates. It
does NOT overwrite fused_score in the returned tuples -- confidence gating
(scoring.py, CONFIDENCE_THRESHOLD) stays calibrated against fusion scores
exactly as before.
"""

import numpy as np
from sentence_transformers import CrossEncoder

from . import config

_model = None


def get_model() -> CrossEncoder:
    """Lazily load the model once per process (same pattern as embedding.py)."""
    global _model
    if _model is None:
        _model = CrossEncoder(config.RERANK_MODEL_NAME)
    return _model


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """
    Cross-encoder models in this family output raw logits, not 0-1 scores
    -- sigmoid maps them into [0,1] so they're on a comparable scale to
    fused_score (which is already 0-1 from min-max normalization in
    scoring.py) before blending.
    """
    return 1.0 / (1.0 + np.exp(-x))


def rerank(query: str, candidates: list, question_texts: dict, top_n: int = None , debug=False) -> list:
    """
    query: the effective query string (already normalized/Hinglish-expanded
    by the caller, same string passed to BM25/embedding scoring).

    candidates: list of (idx, raw_bm25, raw_cosine, fused_score), sorted by
    fused_score descending -- the direct output of scoring.fuse_scores().

    question_texts: {idx: question_text} for every idx in candidates -- the
    FAQ's QUESTION text specifically, not the keyword-augmented combined
    text.

    Returns candidates in the SAME
    (idx, raw_bm25, raw_cosine, fused_score) format,
    only the ORDER changes.
    """

    top_n = top_n or config.RERANK_TOP_N

    if not candidates:
        return candidates

    head = candidates[:top_n]
    tail = candidates[top_n:]

    pairs = [(query, question_texts[idx]) for idx, *_ in head]

    model = get_model()

    raw_ce_scores = model.predict(pairs)

    ce_scores = _sigmoid(np.asarray(raw_ce_scores, dtype=float))

    # ---------------------------------------------------------
    # Adaptive Cross-Encoder Weight
    # ---------------------------------------------------------

    if len(head) >= 2:
        gap = head[0][3] - head[1][3]
    else:
        gap = 1.0

    if gap >= config.HIGH_CONFIDENCE_GAP:
        w = config.RERANK_CE_WEIGHT_HIGH

    elif gap >= config.MEDIUM_CONFIDENCE_GAP:
        w = config.RERANK_CE_WEIGHT_MEDIUM

    else:
        w = config.RERANK_CE_WEIGHT_LOW

    

    blended_scores = [
        w * ce + (1 - w) * fused
        for (idx, bm25, cosine, fused), ce in zip(head, ce_scores)
    ]

    order = sorted(
        range(len(head)),
        key=lambda i: blended_scores[i],
        reverse=True
    )

    reranked_head = [head[i] for i in order]

    # ---------------------------------------------------------
    # Margin gate
    # ---------------------------------------------------------

    new_top_i = order[0]

    if new_top_i != 0:

        margin = blended_scores[new_top_i] - blended_scores[0]

        if margin < config.RERANK_OVERRIDE_MARGIN:
            reranked_head = head

    if debug:
        debug_info = []

        for candidate, ce, blended in zip(head, ce_scores, blended_scores):
            idx, bm25, cosine, fused = candidate

            debug_info.append({
                "idx": idx,
                "bm25": bm25,
                "cosine": cosine,
                "hybrid": fused,
                "cross_encoder": float(ce),
                "adaptive_weight": float(w),
                "final_score": float(blended),
            })

        return reranked_head + tail, debug_info

    return reranked_head + tail