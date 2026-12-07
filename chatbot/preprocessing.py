"""
preprocessing.py
----------------
Handles all text cleaning, normalization, language detection, and
FAQ dataset loading for the Bihar Sahyog chatbot.

Fixes addressed here:
  - Case sensitivity  -> normalize_text() lowercases + strips accents/extra spaces
  - Language mismatch -> detect_language() uses Devanagari unicode range to
                          reliably separate Hindi vs English queries, so the
                          retriever only ever searches the matching language pool.
"""

import re
import unicodedata
import pandas as pd

# Devanagari block covers all Hindi characters used in the dataset.
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Strip punctuation that doesn't carry semantic meaning but can break
# exact/keyword matching (quotes, extra hyphens, etc.)
_PUNCT_RE = re.compile(r"[\"'`’‘“”.,!?;:()\[\]{}]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """
    Normalize text for both embedding, BM25, and keyword comparison.
    - Unicode NFC normalization (fixes composed/decomposed Hindi glyph mismatches)
    - Lowercased (fixes "Bihar Sahyog" vs "bihar sahyog")
    - Punctuation stripped
    - Collapsed whitespace
    """
    if text is None:
        return ""
    text = str(text)
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def detect_language(text: str) -> str:
    """
    Returns 'hi' if the text contains any Devanagari characters, else 'en'.
    Deterministic and reliable even for short queries (e.g. "1100"), where
    general-purpose language-detection libraries are unreliable.
    """
    if text and _DEVANAGARI_RE.search(text):
        return "hi"
    return "en"


def split_keywords(raw_keywords: str) -> list:
    """
    Keyword columns are comma separated and inconsistently spaced/newlined
    in the source spreadsheet. Clean and split them into a list.
    """
    if not isinstance(raw_keywords, str) or not raw_keywords.strip():
        return []
    raw_keywords = raw_keywords.replace("\n", ",")
    parts = [normalize_text(p) for p in raw_keywords.split(",")]
    return [p for p in parts if p]


def build_combined_text(question: str, keywords: str) -> str:
    """
    Combine question + keywords into one normalized string used for
    embedding and BM25 indexing.
    """
    q = normalize_text(question)
    kw_list = split_keywords(keywords)
    kw_text = " ".join(dict.fromkeys(kw_list))  # de-duplicate, preserve order
    return f"{q} {kw_text}".strip()


def load_faq_data(path: str) -> pd.DataFrame:
    """
    Load the FAQ Excel file and return a cleaned DataFrame with:
      - id
      - question_en, answer_en, keywords_en (list), combined_en
      - question_hi, answer_hi, keywords_hi (list), combined_hi
    """
    df = pd.read_excel(path, sheet_name="Merged_Output")

    df = df[
        [
            "S.No.",
            "Questions_In_English",
            "Answers_In_English",
            "English_Keywords",
            "Questions_In_Hindi",
            "Answers_In_Hindi",
            "Hindi_Keywords",
        ]
    ].copy()

    df = df.rename(
        columns={
            "S.No.": "id",
            "Questions_In_English": "question_en",
            "Answers_In_English": "answer_en",
            "English_Keywords": "keywords_en_raw",
            "Questions_In_Hindi": "question_hi",
            "Answers_In_Hindi": "answer_hi",
            "Hindi_Keywords": "keywords_hi_raw",
        }
    )

    df = df.dropna(subset=["question_en", "question_hi"], how="all").reset_index(drop=True)

    df["keywords_en"] = df["keywords_en_raw"].apply(split_keywords)
    df["keywords_hi"] = df["keywords_hi_raw"].apply(split_keywords)

    df["combined_en"] = df.apply(
        lambda r: build_combined_text(r["question_en"], r["keywords_en_raw"]), axis=1
    )
    df["combined_hi"] = df.apply(
        lambda r: build_combined_text(r["question_hi"], r["keywords_hi_raw"]), axis=1
    )

    return df.drop(columns=["keywords_en_raw", "keywords_hi_raw"])