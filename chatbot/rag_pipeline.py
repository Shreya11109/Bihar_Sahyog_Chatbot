"""
rag_pipeline.py
----------------
Orchestrates: retrieval -> confidence gate -> adaptive context selection ->
LLM synthesis -> refusal safety net -> (LLM answer | raw fallback).

Design history worth knowing if you're debugging this later:
  - v1 (original): always sent top-3 docs to Gemma regardless of relevance.
    This bypassed the confidence gate entirely and let gemma3:4b get
    confused by weak/irrelevant docs #2-3, sometimes causing it to say
    "I could not find this information" even when doc #1 had the exact
    right answer (observed on "payment issues").
  - v2: fixed by hard-coding k=1 (single doc only). Solved the bug, but
    gave up genuine multi-doc synthesis entirely.
  - v3 (this version): ADAPTIVE context. Retrieve up to RAG_CONTEXT_MAX_K
    candidates, but only include ones that are genuinely strong matches
    (score >= RAG_CONTEXT_RELEVANCE_RATIO * top_score) -- a narrow query
    gets one clean doc, a query where multiple FAQs are all strongly
    relevant gets richer context. PLUS a deterministic safety net: if the
    LLM still says something equivalent to "I don't know" despite
    retrieval already having confirmed a confident match, that response is
    overridden with the raw FAQ answer -- never trust the LLM's refusal
    over ground truth we already established in code.

NOT included by design (deliberately deferred, not forgotten):
  - Cross-encoder reranking: retrieval quality (BM25 + embeddings +
    canonicalization + adaptive fusion weights) was already solving the
    hard cases we tested without it. Add reranker.py back only if real
    testing surfaces genuine wrong-DOCUMENT-retrieved cases (not
    wrong-LLM-phrasing cases, which the refusal safety net already covers).
  - Conversation memory: real added complexity (session state, a new
    failure mode) that wasn't worth it before the core single-turn
    pipeline is validated against real traffic. Revisit after that.
"""

from chatbot import config
from chatbot.retrieval import FAQRetriever, MatchResult
from chatbot.prompt import build_prompt
from chatbot.ollama_client import OllamaClient


def _looks_like_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in config.LLM_REFUSAL_PHRASES)


class RAGPipeline:
    def __init__(self, retriever: FAQRetriever):
        self.retriever = retriever
        self.llm = OllamaClient(model="LiquidAI/lfm2.5-1.2b-instruct")

    def _select_context_docs(self, query: str, lang: str):
        """
        Retrieve up to RAG_CONTEXT_MAX_K candidates, keep only the ones
        genuinely close to the top score -- a narrow query gets one clean
        doc, a query where multiple FAQs are all strongly relevant gets
        richer context.
        """
        top_docs = self.retriever.retrieve_top_k(query, lang, k=config.RAG_CONTEXT_MAX_K)
        if not top_docs:
            return []
        top_score = top_docs[0].score
        if top_score <= 0:
            return top_docs[:1]
        threshold = top_score * config.RAG_CONTEXT_RELEVANCE_RATIO
        return [doc for doc in top_docs if doc.score >= threshold]

    def answer(self, query: str) -> MatchResult:
        """
        Returns a MatchResult (not a bare string) so the API layer can
        expose confidence, matched_question, clarification options, etc.
        """
        # Single source of truth for routing: normalization, language
        # detection, small talk, brand-name routing, clarification, and
        # the confidence-gated best match all happen here, correctly.
        result = self.retriever.get_answer(query)

        # Small talk, brand-name routing, clarification, or "not
        # confident" -- none of these should go through the LLM. They
        # either already have a deterministic correct answer (bypass_llm),
        # or there's no confident match to synthesize from in the first place.
        if result.bypass_llm or result.needs_clarification or not result.is_confident:
            return result

        # From here on, we KNOW get_answer() found a confident match.
        # Gather adaptively-filtered context so the LLM can synthesize
        # across closely related FAQs when genuinely useful, without
        # drowning a small model in weak/irrelevant docs.
        # If the retrieval is extremely confident, the FAQ answer is already
# reliable. Skip the LLM to reduce response time.
        if result.score >= config.LLM_REWRITE_THRESHOLD:
            return result
        context_docs = self._select_context_docs(query, result.language)
        if not context_docs:
            # Shouldn't happen if result.is_confident is True, but don't
            # trust that invariant blindly -- fall back safely.
            return result

        retrieved_docs = [
            {"question": doc.question, "answer": doc.answer, "score": doc.score}
            for doc in context_docs
        ]

        prompt = build_prompt(query, retrieved_docs, result.language)
        synthesized = self.llm.generate(prompt)

        if synthesized is None:
            # Ollama unavailable/failed -- serve the raw, already-confident
            # FAQ answer instead of breaking or returning nothing.
            return result

        if _looks_like_refusal(synthesized):
            # The LLM said something like "I don't have this information"
            # despite retrieval having ALREADY confirmed a confident match
            # (result.is_confident is True, we wouldn't be here otherwise).
            # This is the LLM being wrong, not the system being wrong --
            # never let a model's refusal override ground truth we already
            # established in code. Serve the raw FAQ answer instead.
            return result

        result.raw_answer = result.answer
        result.answer = synthesized
        result.llm_synthesized = True
        return result