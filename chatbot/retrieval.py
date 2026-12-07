# """
# retrieval.py
# ------------
# Orchestrates the full matching pipeline:

#     User Query
#         -> Text Normalization        (preprocessing.normalize_text)
#         -> Language Detection        (preprocessing.detect_language)
#         -> Query Embedding Generation (embedding.embed_query)
#         -> Embedding Retrieval (cosine) + BM25 Retrieval (keyword scores)
#         -> Score Normalization + Weighted Score Fusion (scoring.fuse_scores)
#         -> Existing Rule Adjustments  (small talk / brand-name routing --
#                                         applied BEFORE the scoring pipeline
#                                         runs at all, since these queries have
#                                         a deterministic correct answer that
#                                         similarity search shouldn't guess at)
#         -> Confidence Calculation     (scoring.compute_confidence)
#         -> Return Best FAQ

# See config.py for every tunable constant, and debug_top_matches() below to
# inspect why a query matched what it did.
# """

# from dataclasses import dataclass
# from typing import Optional

# from . import config
# from .preprocessing import load_faq_data, normalize_text, detect_language
# from .hinglish import normalize_hinglish
# from .embedding import embed_texts_cached, embed_query
# from .bm25 import BM25Index
# from .scoring import fuse_scores, compute_confidence


# @dataclass
# class MatchResult:
#     answer: str
#     matched_question: str
#     score: float
#     language: str
#     is_confident: bool
#     row_id: Optional[int] = None
#     is_small_talk: bool = False
#     needs_clarification: bool = False
#     clarification_options: Optional[list] = None
#     llm_synthesized: bool = False
#     raw_answer: Optional[str] = None
#     bypass_llm: bool = False

# @dataclass
# class RetrievedFAQ:
#     """
#     Represents one retrieved FAQ that will be passed
#     to the LLM as context.
#     """

#     row_id: int
#     question: str
#     answer: str
#     score: float
#     bm25: float
#     cosine: float


# class FAQRetriever:
#     """
#     Loads the FAQ dataset once, builds a BM25 index and embedding matrix per
#     language, and serves matching queries through the full hybrid pipeline.
#     """

#     def __init__(self, data_path: str = None):
#         data_path = data_path or config.DEFAULT_DATA_PATH
#         self.df = load_faq_data(data_path)

#         combined_en = self.df["combined_en"].tolist()
#         combined_hi = self.df["combined_hi"].tolist()

#         # Dense (semantic) side
#         self.emb_en = embed_texts_cached(combined_en, "faq_en")
#         self.emb_hi = embed_texts_cached(combined_hi, "faq_hi")

#         # Sparse (lexical) side -- built over the same combined text, so
#         # both retrieval methods see identical underlying content.
#         self.bm25_en = BM25Index(combined_en)
#         self.bm25_hi = BM25Index(combined_hi)

#         # Row id of the introductory "what is this portal" FAQ, used for
#         # brand-name-only query routing. None (disabled) if not found,
#         # rather than guessing wrong.
#         self.intro_row_idx_en = self._find_row(
#             "question_en", config.INTRO_QUESTION_NORMALIZED_EN
#         )

#     def _find_row(self, question_col: str, target_normalized: str):
#         for idx, q in enumerate(self.df[question_col]):
#             if normalize_text(q) == target_normalized:
#                 return idx
#         return None

#     @staticmethod
#     def _effective_query(query_norm: str, lang: str) -> str:
#         """
#         Applies Hinglish (Romanized Hindi) normalization for English-routed
#         queries -- e.g. "otp nhi aa rha" -> "otp not arriving" -- so BM25 and
#         embeddings see meaningful English tokens instead of untranslated
#         Hindi words they have no way to match. Hindi-script queries (already
#         routed to the Hindi FAQ pool via Devanagari detection) don't need
#         this and are returned unchanged.
#         """
#         if lang == "hi":
#             return query_norm
#         return normalize_hinglish(query_norm)

#     # -- Rule adjustments (bypass the scoring pipeline entirely) -----------

#     def _small_talk_reply(self, normalized_query: str, lang: str):
#         table = config.SMALL_TALK_HI if lang == "hi" else config.SMALL_TALK_EN
#         if normalized_query in table:
#             return MatchResult(
#                 answer=table[normalized_query],
#                 matched_question="",
#                 score=1.0,
#                 language=lang,
#                 is_confident=True,
#                 is_small_talk=True,
#                 bypass_llm=True,
#             )
#         return None

#     def _brand_name_reply(self, normalized_query: str, lang: str):
#         if lang != "en" or self.intro_row_idx_en is None:
#             return None
#         content_tokens = (
#             set(normalized_query.split()) - config.STOPWORDS
#         ) - config.PRODUCT_NAME_TOKENS
#         if content_tokens:
#             return None
#         row = self.df.iloc[self.intro_row_idx_en]
#         return MatchResult(
#             answer=row["answer_en"],
#             matched_question=row["question_en"],
#             score=1.0,
#             language=lang,
#             is_confident=True,
#             row_id=int(row["id"]),
#             bypass_llm=True,
#         )

#     # -- Core hybrid retrieval pipeline --------------------------------------

#     def _retrieve_and_fuse(self, query: str, lang: str):
#         """
#         Runs: query embedding -> BM25 scoring -> cosine scoring ->
#         score normalization -> weighted fusion. Returns (fused_candidates,
#         question_col, answer_col), where fused_candidates is a list of
#         (idx, raw_bm25, raw_cosine, fused_score) sorted best-first.
#         """
#         query_norm = normalize_text(query)
#         effective_query = self._effective_query(query_norm, lang)
#         query_vec = embed_query(effective_query)

#         if lang == "hi":
#             emb_matrix, bm25_index = self.emb_hi, self.bm25_hi
#             question_col, answer_col = "question_hi", "answer_hi"
#         else:
#             emb_matrix, bm25_index = self.emb_en, self.bm25_en
#             question_col, answer_col = "question_en", "answer_en"

#         bm25_scores = bm25_index.score(effective_query)
#         cosine_scores = emb_matrix @ query_vec  # L2-normalized -> dot product = cosine

#         fused_candidates = fuse_scores(bm25_scores, cosine_scores)
#         return fused_candidates, question_col, answer_col

#     def retrieve_top_k(self, query: str, lang: str, k: int = 3) -> list:
#         """
#         Retrieve top-k FAQ entries for RAG context building.

#         This method only retrieves relevant context. It does not apply
#         final answer selection, confidence filtering, or fallback logic --
#         callers (e.g. rag_pipeline.py) should check confidence via
#         get_answer()/_best_match() BEFORE calling this, not rely on this
#         method to decide whether the results are actually relevant.

#         NOTE: lang must be "hi" or "en" (matching detect_language()'s
#         output) -- pass the SAME lang value get_answer() used, don't
#         re-detect it separately, or Hindi queries will silently route to
#         the wrong FAQ pool.
#         """
#         candidates, question_col, answer_col = self._retrieve_and_fuse(query, lang)

#         results = []
#         for idx, bm25, cosine, fused in candidates[:k]:
#             row = self.df.iloc[idx]
#             results.append(
#                 RetrievedFAQ(
#                     row_id=int(row["id"]),
#                     question=row[question_col],
#                     answer=row[answer_col],
#                     score=float(fused),
#                     bm25=float(bm25),
#                     cosine=float(cosine),
#                 )
#             )
#         return results

#     def _question_tokens(self, question: str) -> set:
#         return set(normalize_text(question).split()) - config.STOPWORDS

#     def _topic_diversity_ok(self, question_texts: list) -> bool:
#         """
#         True if the given questions are TOPICALLY DIFFERENT from each other
#         (low average pairwise word overlap) -- meaning a short query
#         matching all of them equally well has no single obvious answer.
#         False if they're near-paraphrases of the same FAQ (high overlap),
#         in which case there's no real ambiguity to clarify.
#         """
#         tokens_list = [self._question_tokens(q) for q in question_texts]
#         if len(tokens_list) < 2:
#             return False
#         overlaps = []
#         for i in range(len(tokens_list)):
#             for j in range(i + 1, len(tokens_list)):
#                 a, b = tokens_list[i], tokens_list[j]
#                 if not a or not b:
#                     continue
#                 overlaps.append(len(a & b) / len(a | b))
#         if not overlaps:
#             return False
#         return (sum(overlaps) / len(overlaps)) < config.CLARIFICATION_OVERLAP_THRESHOLD

#     def _maybe_clarify(self, query: str, lang: str, candidates: list, question_col: str):
#         """
#         Returns a clarification MatchResult if the query is short AND its
#         top candidates are topically diverse (see _topic_diversity_ok) --
#         otherwise returns None and normal best-match resolution proceeds.
#         """
#         if not candidates:
#             return None

#         query_norm = normalize_text(query)
#         effective_query = self._effective_query(query_norm, lang)
#         query_tokens = set(effective_query.split()) - config.STOPWORDS
#         if len(query_tokens) > config.SHORT_QUERY_TOKEN_LIMIT:
#             return None

#         best_idx, best_bm25, best_cos, _ = candidates[0]
#         has_real_signal = best_bm25 > config.MIN_BM25_SCORE or best_cos > config.MIN_COSINE_SCORE
#         if not has_real_signal:
#             return None  # gibberish -- let normal fallback handle it, not clarification

#         # Take top candidates, deduping near-identical questions (your
#         # dataset has some literal duplicate rows) so options don't repeat.
#         seen, deduped_questions = set(), []
#         for idx, *_ in candidates[: config.CLARIFICATION_CANDIDATE_COUNT]:
#             q = self.df.iloc[idx][question_col]
#             qn = normalize_text(q)
#             if qn in seen:
#                 continue
#             seen.add(qn)
#             deduped_questions.append(q)

#         if len(deduped_questions) < 2 or not self._topic_diversity_ok(deduped_questions):
#             return None

#         prompt = config.CLARIFICATION_PROMPT_HI if lang == "hi" else config.CLARIFICATION_PROMPT_EN
#         return MatchResult(
#             answer=prompt,
#             matched_question="",
#             score=0.0,
#             language=lang,
#             is_confident=False,
#             needs_clarification=True,
#             clarification_options=deduped_questions,
#         )

#     def _best_match(self, query: str, lang: str) -> MatchResult:
#         candidates, question_col, answer_col = self._retrieve_and_fuse(query, lang)
#         fallback = config.FALLBACK_HI if lang == "hi" else config.FALLBACK_EN

#         if not candidates:
#             return MatchResult(
#                 answer=fallback, matched_question="", score=0.0,
#                 language=lang, is_confident=False,
#             )

#         clarification = self._maybe_clarify(query, lang, candidates, question_col)
#         if clarification is not None:
#             return clarification

#         best_idx, raw_bm25, raw_cosine, fused_score = candidates[0]
#         row = self.df.iloc[best_idx]
#         is_confident = compute_confidence(raw_bm25, raw_cosine, fused_score)

#         # If not confident, the fused score reflects relative standing among
#         # a pool that may contain nothing genuinely relevant -- report 0
#         # rather than a misleadingly high number.
#         reported_score = float(fused_score) if is_confident else 0.0

#         return MatchResult(
#             answer=row[answer_col] if is_confident else fallback,
#             matched_question=row[question_col],
#             score=reported_score,
#             language=lang,
#             is_confident=is_confident,
#             row_id=int(row["id"]) if is_confident else None,
#         )

#     def debug_top_matches(self, query: str, k: int = 5) -> list:
#         """
#         Diagnostic helper (not used by the Flask API) -- returns the top-k
#         candidates with their raw BM25 score, raw cosine score, and fused
#         score, so you can see why a match won and retune config.py against
#         real queries.

#         Example:
#             r = FAQRetriever()
#             for c in r.debug_top_matches("resend otp"):
#                 print(c)
#         """
#         lang = detect_language(query)
#         candidates, question_col, _ = self._retrieve_and_fuse(query, lang)
#         return [
#             {
#                 "question": self.df.iloc[idx][question_col],
#                 "bm25": round(bm25, 3),
#                 "cosine": round(cos, 3),
#                 "fused_score": round(fused, 4),
#                 "would_be_confident": compute_confidence(bm25, cos, fused),
#             }
#             for idx, bm25, cos, fused in candidates[:k]
#         ]

#     # -- Public entry point --------------------------------------------------

#     def get_answer(self, query: str) -> MatchResult:
#         if not query or not query.strip():
#             return MatchResult(
#                 answer=config.FALLBACK_EN, matched_question="", score=0.0,
#                 language="en", is_confident=False,
#             )

#         # Text Normalization + Language Detection
#         lang = detect_language(query)
#         normalized = normalize_text(query)

#         # Existing Rule Adjustments -- these bypass scoring entirely, since
#         # small talk and brand-name-only queries have a deterministic
#         # correct response that similarity search shouldn't have to guess at.
#         small_talk = self._small_talk_reply(normalized, lang)
#         if small_talk is not None:
#             return small_talk

#         brand_name = self._brand_name_reply(normalized, lang)
#         if brand_name is not None:
#             return brand_name

#         # Full pipeline: embedding -> BM25 + cosine retrieval -> score
#         # normalization -> weighted fusion -> confidence calculation.
#         return self._best_match(query, lang)

"""
retrieval.py
------------
Orchestrates the full matching pipeline:

    User Query
        -> Text Normalization        (preprocessing.normalize_text)
        -> Language Detection        (preprocessing.detect_language)
        -> Query Embedding Generation (embedding.embed_query)
        -> Embedding Retrieval (cosine) + BM25 Retrieval (keyword scores)
        -> Score Normalization + Weighted Score Fusion (scoring.fuse_scores)
        -> Cross-Encoder Reranking   (reranker.rerank -- reorders the top
                                        fused candidates only; never changes
                                        fused_score itself, see reranker.py)
        -> Existing Rule Adjustments  (small talk / brand-name routing --
                                        applied BEFORE the scoring pipeline
                                        runs at all, since these queries have
                                        a deterministic correct answer that
                                        similarity search shouldn't guess at)
        -> Confidence Calculation     (scoring.compute_confidence)
        -> Return Best FAQ

See config.py for every tunable constant, and debug_top_matches() below to
inspect why a query matched what it did.
"""

from dataclasses import dataclass
from typing import Optional

from . import config
from .preprocessing import load_faq_data, normalize_text, detect_language
from .hinglish import normalize_hinglish
from .embedding import embed_texts_cached, embed_query
from .bm25 import BM25Index
from .scoring import fuse_scores, compute_confidence
from .reranker import rerank


@dataclass
class MatchResult:
    answer: str
    matched_question: str
    score: float
    language: str
    is_confident: bool
    row_id: Optional[int] = None
    is_small_talk: bool = False
    needs_clarification: bool = False
    clarification_options: Optional[list] = None
    llm_synthesized: bool = False
    raw_answer: Optional[str] = None
    bypass_llm: bool = False

@dataclass
class RetrievedFAQ:
    """
    Represents one retrieved FAQ that will be passed
    to the LLM as context.
    """

    row_id: int
    question: str
    answer: str
    score: float
    bm25: float
    cosine: float


class FAQRetriever:
    """
    Loads the FAQ dataset once, builds a BM25 index and embedding matrix per
    language, and serves matching queries through the full hybrid pipeline.
    """

    def __init__(self, data_path: str = None):
        data_path = data_path or config.DEFAULT_DATA_PATH
        self.df = load_faq_data(data_path)

        combined_en = self.df["combined_en"].tolist()
        combined_hi = self.df["combined_hi"].tolist()

        # Dense (semantic) side
        self.emb_en = embed_texts_cached(combined_en, "faq_en")
        self.emb_hi = embed_texts_cached(combined_hi, "faq_hi")

        # Sparse (lexical) side -- built over the same combined text, so
        # both retrieval methods see identical underlying content.
        self.bm25_en = BM25Index(combined_en)
        self.bm25_hi = BM25Index(combined_hi)

        # Row id of the introductory "what is this portal" FAQ, used for
        # brand-name-only query routing. None (disabled) if not found,
        # rather than guessing wrong.
        self.intro_row_idx_en = self._find_row(
            "question_en", config.INTRO_QUESTION_NORMALIZED_EN
        )

    def _find_row(self, question_col: str, target_normalized: str):
        for idx, q in enumerate(self.df[question_col]):
            if normalize_text(q) == target_normalized:
                return idx
        return None

    @staticmethod
    def _effective_query(query_norm: str, lang: str) -> str:
        """
        Applies Hinglish (Romanized Hindi) normalization for English-routed
        queries -- e.g. "otp nhi aa rha" -> "otp not arriving" -- so BM25 and
        embeddings see meaningful English tokens instead of untranslated
        Hindi words they have no way to match. Hindi-script queries (already
        routed to the Hindi FAQ pool via Devanagari detection) don't need
        this and are returned unchanged.
        """
        if lang == "hi":
            return query_norm
        return normalize_hinglish(query_norm)

    # -- Rule adjustments (bypass the scoring pipeline entirely) -----------

    def _small_talk_reply(self, normalized_query: str, lang: str):
        table = config.SMALL_TALK_HI if lang == "hi" else config.SMALL_TALK_EN
        if normalized_query in table:
            return MatchResult(
                answer=table[normalized_query],
                matched_question="",
                score=1.0,
                language=lang,
                is_confident=True,
                is_small_talk=True,
                bypass_llm=True,
            )
        return None

    def _brand_name_reply(self, normalized_query: str, lang: str):
        if lang != "en" or self.intro_row_idx_en is None:
            return None
        content_tokens = (
            set(normalized_query.split()) - config.STOPWORDS
        ) - config.PRODUCT_NAME_TOKENS
        if content_tokens:
            return None
        row = self.df.iloc[self.intro_row_idx_en]
        return MatchResult(
            answer=row["answer_en"],
            matched_question=row["question_en"],
            score=1.0,
            language=lang,
            is_confident=True,
            row_id=int(row["id"]),
            bypass_llm=True,
        )

    # -- Core hybrid retrieval pipeline --------------------------------------

    def _retrieve_and_fuse(self, query: str, lang: str):
        """
        Runs: query embedding -> BM25 scoring -> cosine scoring ->
        score normalization -> weighted fusion -> cross-encoder reranking.
        Returns (fused_candidates, question_col, answer_col), where
        fused_candidates is a list of (idx, raw_bm25, raw_cosine,
        fused_score) sorted best-first (post-reranking order; fused_score
        values themselves are untouched by reranking -- see reranker.py).
        """
        query_norm = normalize_text(query)
        effective_query = self._effective_query(query_norm, lang)
        query_vec = embed_query(effective_query)

        if lang == "hi":
            emb_matrix, bm25_index = self.emb_hi, self.bm25_hi
            question_col, answer_col = "question_hi", "answer_hi"
        else:
            emb_matrix, bm25_index = self.emb_en, self.bm25_en
            question_col, answer_col = "question_en", "answer_en"

        bm25_scores = bm25_index.score(effective_query)
        cosine_scores = emb_matrix @ query_vec  # L2-normalized -> dot product = cosine

        fused_candidates = fuse_scores(bm25_scores, cosine_scores)

        if config.RERANK_ENABLED and fused_candidates:
            # Only the top RERANK_TOP_N fused candidates are reranked (see
            # reranker.py for why) -- reranking against the FAQ's QUESTION
            # text specifically, not the keyword-augmented combined text,
            # since we want "does this FAQ's question match the user's
            # intent", not a score muddied by keyword-list noise BM25
            # already accounted for.
            question_texts = {
                idx: self.df.iloc[idx][question_col]
                for idx, *_ in fused_candidates[: config.RERANK_TOP_N]
            }
            if config.DEBUG_RERANK:
                fused_candidates, debug_info = rerank(
                    effective_query,
                    fused_candidates,
                    question_texts,
                    debug=True,
                )

                print("\n" + "=" * 80)
                print("Query:", query)
                print("=" * 80)

                for rank, item in enumerate(debug_info, start=1):
                    row = self.df.iloc[item["idx"]]

                    print(f"\nRank {rank}")
                    print("-" * 60)
                    print("Question         :", row[question_col])
                    print(f"BM25             : {item['bm25']:.4f}")
                    print(f"Cosine           : {item['cosine']:.4f}")
                    print(f"Hybrid Score     : {item['hybrid']:.4f}")
                    print(f"Cross Encoder    : {item['cross_encoder']:.4f}")
                    print(f"Adaptive Weight  : {item['adaptive_weight']:.2f}")
                    print(f"Final Score      : {item['final_score']:.4f}")

        else:
            fused_candidates = rerank(
                effective_query,
                fused_candidates,
                question_texts,
            )

        return fused_candidates, question_col, answer_col

    def retrieve_top_k(self, query: str, lang: str, k: int = 3) -> list:
        """
        Retrieve top-k FAQ entries for RAG context building.

        This method only retrieves relevant context. It does not apply
        final answer selection, confidence filtering, or fallback logic --
        callers (e.g. rag_pipeline.py) should check confidence via
        get_answer()/_best_match() BEFORE calling this, not rely on this
        method to decide whether the results are actually relevant.

        NOTE: lang must be "hi" or "en" (matching detect_language()'s
        output) -- pass the SAME lang value get_answer() used, don't
        re-detect it separately, or Hindi queries will silently route to
        the wrong FAQ pool.
        """
        candidates, question_col, answer_col = self._retrieve_and_fuse(query, lang)

        results = []
        for idx, bm25, cosine, fused in candidates[:k]:
            row = self.df.iloc[idx]
            results.append(
                RetrievedFAQ(
                    row_id=int(row["id"]),
                    question=row[question_col],
                    answer=row[answer_col],
                    score=float(fused),
                    bm25=float(bm25),
                    cosine=float(cosine),
                )
            )
        return results

    def _question_tokens(self, question: str) -> set:
        return set(normalize_text(question).split()) - config.STOPWORDS

    def _topic_diversity_ok(self, question_texts: list) -> bool:
        """
        True if the given questions are TOPICALLY DIFFERENT from each other
        (low average pairwise word overlap) -- meaning a short query
        matching all of them equally well has no single obvious answer.
        False if they're near-paraphrases of the same FAQ (high overlap),
        in which case there's no real ambiguity to clarify.
        """
        tokens_list = [self._question_tokens(q) for q in question_texts]
        if len(tokens_list) < 2:
            return False
        overlaps = []
        for i in range(len(tokens_list)):
            for j in range(i + 1, len(tokens_list)):
                a, b = tokens_list[i], tokens_list[j]
                if not a or not b:
                    continue
                overlaps.append(len(a & b) / len(a | b))
        if not overlaps:
            return False
        return (sum(overlaps) / len(overlaps)) < config.CLARIFICATION_OVERLAP_THRESHOLD

    def _maybe_clarify(self, query: str, lang: str, candidates: list, question_col: str):
        """
        Returns a clarification MatchResult if the query is short AND its
        top candidates are topically diverse (see _topic_diversity_ok) --
        otherwise returns None and normal best-match resolution proceeds.
        """
        if not candidates:
            return None

        query_norm = normalize_text(query)
        effective_query = self._effective_query(query_norm, lang)
        query_tokens = set(effective_query.split()) - config.STOPWORDS
        if len(query_tokens) > config.SHORT_QUERY_TOKEN_LIMIT:
            return None

        best_idx, best_bm25, best_cos, _ = candidates[0]
        has_real_signal = best_bm25 > config.MIN_BM25_SCORE or best_cos > config.MIN_COSINE_SCORE
        if not has_real_signal:
            return None  # gibberish -- let normal fallback handle it, not clarification

        # Take top candidates, deduping near-identical questions (your
        # dataset has some literal duplicate rows) so options don't repeat.
        seen, deduped_questions = set(), []
        for idx, *_ in candidates[: config.CLARIFICATION_CANDIDATE_COUNT]:
            q = self.df.iloc[idx][question_col]
            qn = normalize_text(q)
            if qn in seen:
                continue
            seen.add(qn)
            deduped_questions.append(q)

        if len(deduped_questions) < 2 or not self._topic_diversity_ok(deduped_questions):
            return None

        prompt = config.CLARIFICATION_PROMPT_HI if lang == "hi" else config.CLARIFICATION_PROMPT_EN
        return MatchResult(
            answer=prompt,
            matched_question="",
            score=0.0,
            language=lang,
            is_confident=False,
            needs_clarification=True,
            clarification_options=deduped_questions,
        )

    def _best_match(self, query: str, lang: str) -> MatchResult:
        candidates, question_col, answer_col = self._retrieve_and_fuse(query, lang)
        fallback = config.FALLBACK_HI if lang == "hi" else config.FALLBACK_EN

        if not candidates:
            return MatchResult(
                answer=fallback, matched_question="", score=0.0,
                language=lang, is_confident=False,
            )

        clarification = self._maybe_clarify(query, lang, candidates, question_col)
        if clarification is not None:
            return clarification

        best_idx, raw_bm25, raw_cosine, fused_score = candidates[0]
        row = self.df.iloc[best_idx]
        is_confident = compute_confidence(raw_bm25, raw_cosine, fused_score)

        # If not confident, the fused score reflects relative standing among
        # a pool that may contain nothing genuinely relevant -- report 0
        # rather than a misleadingly high number.
        reported_score = float(fused_score) if is_confident else 0.0

        return MatchResult(
            answer=row[answer_col] if is_confident else fallback,
            matched_question=row[question_col],
            score=reported_score,
            language=lang,
            is_confident=is_confident,
            row_id=int(row["id"]) if is_confident else None,
        )

    def debug_top_matches(self, query: str, k: int = 5):
        lang = detect_language(query)

        candidates, question_col, answer_col = self._retrieve_and_fuse(query, lang)

        print("\n" + "=" * 80)
        print("QUERY:", query)
        print("LANGUAGE:", lang)
        print("=" * 80)

        for rank, (idx, bm25, cosine, fused) in enumerate(candidates[:k], start=1):

            row = self.df.iloc[idx]

            print(f"\nRank {rank}")
            print("-" * 50)
            print("Question        :", row[question_col])
            print("Answer          :", row[answer_col][:120], "...")
            print(f"BM25 Score      : {bm25:.4f}")
            print(f"Cosine Score    : {cosine:.4f}")
            print(f"Hybrid Score    : {fused:.4f}")
            print(f"Confident       : {compute_confidence(bm25, cosine, fused)}")

    # -- Public entry point --------------------------------------------------

    def get_answer(self, query: str) -> MatchResult:
        if not query or not query.strip():
            return MatchResult(
                answer=config.FALLBACK_EN, matched_question="", score=0.0,
                language="en", is_confident=False,
            )

        # Text Normalization + Language Detection
        lang = detect_language(query)
        normalized = normalize_text(query)

        # Existing Rule Adjustments -- these bypass scoring entirely, since
        # small talk and brand-name-only queries have a deterministic
        # correct response that similarity search shouldn't have to guess at.
        small_talk = self._small_talk_reply(normalized, lang)
        if small_talk is not None:
            return small_talk

        brand_name = self._brand_name_reply(normalized, lang)
        if brand_name is not None:
            return brand_name

        # Full pipeline: embedding -> BM25 + cosine retrieval -> score
        # normalization -> weighted fusion -> cross-encoder reranking ->
        # confidence calculation.
        return self._best_match(query, lang)