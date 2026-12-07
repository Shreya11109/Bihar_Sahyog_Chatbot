

from rank_bm25 import BM25Okapi

from . import config
from .preprocessing import normalize_text


def _tokenize(text: str) -> list:
    
    tokens = normalize_text(text).split()
    return [t[: config.BM25_TOKEN_PREFIX_LEN] for t in tokens]


class BM25Index:
   

    def __init__(self, corpus_texts: list):
       
        self._tokenized_corpus = [_tokenize(t) for t in corpus_texts]
        self._bm25 = BM25Okapi(self._tokenized_corpus)

    def score(self, query: str):
        
        query_tokens = _tokenize(query)
        return self._bm25.get_scores(query_tokens)