"""
ollama_client.py
-----------------
Thin wrapper around the local Ollama API.

CRITICAL FIX from the original version: the original had NO error handling
-- if Ollama was down, slow, unreachable, or the model wasn't pulled, the
`chat()` call would raise an exception that propagated all the way up
through rag_pipeline.py to Flask, crashing the ENTIRE /api/chat endpoint
with a 500 error. That means an unrelated infrastructure problem (Ollama
not running) would take down the whole chatbot, not just the LLM-phrasing
quality.

This version catches all failure modes and returns None instead, so
callers (rag_pipeline.py) can fall back to the raw FAQ answer -- LLM
synthesis is a quality enhancement layered on a working system, never a
single point of failure.
"""

import ollama

DEFAULT_TIMEOUT_SECONDS = 30


class OllamaClient:
    def __init__(self, model: str = "LiquidAI/lfm2.5-1.2b-instruct", timeout: int = DEFAULT_TIMEOUT_SECONDS):
        self.model = model
        # ollama.Client exposes an httpx-style timeout, unlike the bare
        # module-level ollama.chat() shortcut used in the original version
        # -- without this, a stuck/slow Ollama process could hang the
        # Flask request indefinitely.
        self.client = ollama.Client(timeout=timeout)

    def generate(self, prompt: str) -> "str | None":
        """
        Returns the generated text, or None if Ollama failed for ANY
        reason (not running, model not pulled, timeout, malformed
        response). Callers MUST handle the None case -- never assume this
        always succeeds.
        """
        try:
            response = self.client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.5},  # lower = more grounded/deterministic,
                                                 # appropriate for factual FAQ answering
            )
            text = response["message"]["content"].strip()
            return text if text else None
        except Exception:
            # Broad catch is intentional here: the ollama package can raise
            # several different exception types depending on the failure
            # (connection refused, timeout, model not found, malformed
            # response) -- ALL of them should degrade to "synthesis
            # unavailable", never crash the request.
            return None

    def is_available(self) -> bool:
        """Quick health check -- call once at app startup, not per-request."""
        try:
            self.client.list()
            return True
        except Exception:
            return False