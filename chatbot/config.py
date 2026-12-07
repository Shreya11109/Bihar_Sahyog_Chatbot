



RAG_CONTEXT_MAX_K = 3
RAG_CONTEXT_RELEVANCE_RATIO = 0.7


LLM_REFUSAL_PHRASES = [
    "could not find this information",
    "do not have this information",
    "don't have this information",
    "not available in the faq",
    "i could not find",
]


BM25_WEIGHT = 0.6
COSINE_WEIGHT = 0.4


CANDIDATE_POOL = 15


RERANK_ENABLED = True


RERANK_TOP_N = 8


RERANK_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"



HIGH_CONFIDENCE_GAP = 0.20
MEDIUM_CONFIDENCE_GAP = 0.10


RERANK_CE_WEIGHT_HIGH = 0.15     
RERANK_CE_WEIGHT_MEDIUM = 0.25  
RERANK_CE_WEIGHT_LOW = 0.40      



RERANK_OVERRIDE_MARGIN = 0.08
LLM_REWRITE_THRESHOLD = 0.95
DEBUG_RERANK = True


CONFIDENCE_THRESHOLD = 0.55

MIN_BM25_SCORE = 0.1
MIN_COSINE_SCORE = 0.25


STOPWORDS = {
    "how", "to", "a", "an", "the", "is", "are", "do", "does", "i", "can",
    "what", "for", "of", "on", "in", "at", "and", "or", "my", "it", "this",
    "that", "please", "want", "need", "you", "me",
}


BM25_TOKEN_PREFIX_LEN = 5


SHORT_QUERY_TOKEN_LIMIT = 1
CLARIFICATION_OVERLAP_THRESHOLD = 0.35
CLARIFICATION_CANDIDATE_COUNT = 4

CLARIFICATION_PROMPT_EN = "I want to make sure I point you to the right answer. Are you asking about one of these?"
CLARIFICATION_PROMPT_HI = "मैं सही जानकारी देना चाहता हूँ। क्या आप इनमें से किसी के बारे में पूछ रहे हैं?"


PRODUCT_NAME_TOKENS = {"bihar", "sahyog", "portal", "website", "site", "app"}
INTRO_QUESTION_NORMALIZED_EN = "what is bihar sahyog portal"


SMALL_TALK_EN = {
    "hi": "Hi! I'm the Bihar Sahyog assistant. Ask me anything about filing or tracking a grievance on the portal.",
    "hii": "Hi! I'm the Bihar Sahyog assistant. Ask me anything about filing or tracking a grievance on the portal.",
    "hello": "Hello! How can I help you with the Bihar Sahyog Portal today?",
    "hey": "Hey! How can I help you with the Bihar Sahyog Portal today?",
    "thanks": "You're welcome! Let me know if you have any other questions.",
    "thank you": "You're welcome! Let me know if you have any other questions.",
    "bye": "Goodbye! Feel free to come back if you have more questions.",
    "ok": "Alright! Let me know if there's anything else you'd like to ask.",
    "okay": "Alright! Let me know if there's anything else you'd like to ask.",
}
SMALL_TALK_HI = {
    "namaste": "नमस्ते! मैं बिहार सहयोग पोर्टल सहायक हूँ। शिकायत दर्ज करने या ट्रैक करने से जुड़ा कोई भी सवाल पूछें।",
    "hello": "नमस्ते! बिहार सहयोग पोर्टल के बारे में मैं आपकी कैसे मदद कर सकता हूँ?",
    "dhanyavad": "आपका स्वागत है! अगर कोई और सवाल हो तो पूछें।",
    "shukriya": "आपका स्वागत है! अगर कोई और सवाल हो तो पूछें।",
}

FALLBACK_EN = (
    "I'm not confident I have the right answer for that. "
    "Could you rephrase, or call the 1100 helpline for direct assistance?"
)
FALLBACK_HI = (
    "मुझे इसका सही उत्तर नहीं मिल पाया। "
    "कृपया अपना प्रश्न दोबारा लिखें या सीधी सहायता के लिए 1100 हेल्पलाइन पर कॉल करें।"
)

EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


DEFAULT_DATA_PATH = "data/faq_final.xlsx"
CACHE_DIR = "chatbot/cache"