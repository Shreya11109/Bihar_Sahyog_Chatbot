
"""
hinglish.py
-----------
Normalizes Romanized Hindi ("Hinglish") queries into English before they hit
BM25/embedding retrieval, so the existing English pipeline can match them
correctly. General-purpose transliteration is unreliable for casual,
inconsistent spelling ("krni h", "kre", "nhi", "rha") -- for a bounded
government-FAQ domain, a curated glossary is more reliable and fully
inspectable/debuggable, unlike a black-box transliteration model.

This does NOT touch the language-detection logic (detect_language still
only checks Devanagari script) -- Hinglish text has no Devanagari
characters, so it's already correctly routed to the English FAQ pool. This
module's job is just to make the English-pool tokens actually MATCH.

Two layers, applied in order:
  1. PHRASE_REPLACEMENTS -- common multi-word patterns replaced first
     (longest/most specific match wins), since word-by-word translation
     loses meaning for phrasal patterns like "otp nahi aa raha" (OTP not
     arriving) or "shikayat darz karni hai" (need to file a complaint).
  2. WORD_REPLACEMENTS -- remaining individual Hinglish words mapped to
     their English equivalent.
  3. FILLER_WORDS -- pronouns/auxiliaries/postpositions with no matching
     value ("mujhe", "hai", "karna") are dropped, same idea as English
     stopwords.

To extend: add new phrases/words as you find real queries that miss. Keep
phrases sorted longest-first (done automatically by _sort_phrases) so a
longer, more specific match always wins over a shorter partial one.
"""

import re

# Longest-match-first phrase replacements. Word-boundary matched, so these
# won't accidentally fire inside unrelated words.
PHRASE_REPLACEMENTS = {
    "nahi aa raha hai": "not arriving",
    "nahi aa raha": "not arriving",
    "nhi aa rha hai": "not arriving",
    "nhi aa rha": "not arriving",
    "nahi mil raha hai": "not received",
    "nahi mil raha": "not received",
    "nhi mil rha": "not received",
    "darz karni hai": "file",
    "darz karna hai": "file",
    "darz krni hai": "file",
    "darz krni h": "file",
    "darz krna h": "file",
    "darj karni hai": "file",
    "darj krni h": "file",
    "shikayat darz": "file complaint",
    "shikayat darj": "file complaint",
    "shikayaat darz": "file complaint",
    "complain karna hai": "complain",
    "complain krna hai": "complain",
    "complain krna h": "complain",
    "complain karni hai": "complain",
    "kaise kare": "how to",
    "kaise kre": "how to",
    "kaise karu": "how to",
    "kaise karoon": "how to",
    "kab tak": "when",
    "kitne din": "how many days",
    "kitne dino": "how many days",
}

# Single-word replacements, applied after phrase replacements to whatever
# tokens remain.
WORD_REPLACEMENTS = {
    "shikayat": "complaint", "shikayaat": "complaint", "shikayt": "complaint",
    "shikyat": "complaint", "shikayate": "complaint",
    "darz": "file", "darj": "file",
    "nhi": "not", "nahi": "not", "nai": "not",
    "kaise": "how", "kese": "how",
    "kya": "what",
    "kab": "when",
    "kaha": "where", "kahan": "where",
    "kyu": "why", "kyun": "why", "kyon": "why",
    "kitna": "how much", "kitne": "how many",
    "chahiye": "need",
    "madad": "help", "sahayata": "help",
    "paisa": "payment", "paise": "payment", "rupaye": "payment", "bhugtan": "payment",
    "dastavez": "document", "dastawej": "document",
    "dobara": "resend", "phirse": "resend", "wapas": "resend", "fir se": "resend",
    "samay": "time",
    "khata": "account",
    "deri": "delay", "der": "delay",
    "band": "closed",
    "khula": "open",
    "badlna": "change", "badalna": "change",
    "hataye": "delete", "hatana": "delete",
    "awedan": "application",
    "khol": "open", "khole": "open",
}

# Pronouns/auxiliaries/postpositions -- no matching value, dropped entirely
# (same role as English STOPWORDS in config.py).
FILLER_WORDS = {
    "mujhe", "mujhko", "mera", "meri", "mere", "apna", "apni", "apne",
    "hai", "h", "hain", "hun", "hoon",
    "karna", "karni", "krna", "krni", "kre", "karu", "karoon", "kru",
    "karo", "kro", "kar",
    "ka", "ki", "ke", "ko", "se", "mein", "me",
    "hoga", "hogi", "tha", "thi", "the", "ho",
    "aap", "tum", "hum", "main",
}


def _sort_phrases():
    return sorted(PHRASE_REPLACEMENTS.keys(), key=len, reverse=True)


_SORTED_PHRASES = _sort_phrases()


def normalize_hinglish(text: str) -> str:
    """
    text: an already-lowercased, punctuation-stripped string (i.e. already
    passed through preprocessing.normalize_text).

    Returns a string with recognized Hinglish phrases/words replaced by
    their English equivalents and filler words dropped. Unrecognized words
    (including genuine English words already in the query, and any Hinglish
    words not in the glossary) are left untouched -- this is additive
    normalization, not a full translation, so it degrades gracefully on
    words it doesn't recognize rather than mangling them.
    """
    if not text:
        return text

    working = f" {text} "
    for phrase in _SORTED_PHRASES:
        pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"
        working = re.sub(pattern, f" {PHRASE_REPLACEMENTS[phrase]} ", working)

    tokens = working.split()
    result_tokens = []
    for tok in tokens:
        if tok in FILLER_WORDS:
            continue
        result_tokens.append(WORD_REPLACEMENTS.get(tok, tok))

    return " ".join(result_tokens)