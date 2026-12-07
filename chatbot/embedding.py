


import os
import hashlib
import numpy as np
from sentence_transformers import SentenceTransformer

from . import config

_model = None


def get_model() -> SentenceTransformer:
   
    global _model
    if _model is None:
        _model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    return _model


def _hash_texts(texts: list) -> str:
    joined = "||".join(texts).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()[:16]


def embed_texts(texts: list) -> np.ndarray:
    
    model = get_model()
    return model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def embed_texts_cached(texts: list, cache_name: str) -> np.ndarray:
    
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    key = _hash_texts(texts)
    cache_path = os.path.join(config.CACHE_DIR, f"{cache_name}_{key}.npy")

    if os.path.exists(cache_path):
        return np.load(cache_path)

    embeddings = embed_texts(texts)
    np.save(cache_path, embeddings)
    return embeddings


def embed_query(text: str) -> np.ndarray:
   
    return embed_texts([text])[0]