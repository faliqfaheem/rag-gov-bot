"""All tunable settings in one place, so evaluation runs change one thing at a time."""
import os


def _setting(name, default):
    """Environment variable first, then Streamlit secrets (Streamlit Cloud), then the default.
    Streamlit only copies secrets into the environment after st.secrets is first read,
    which is too late for this module, so read st.secrets directly."""
    if name in os.environ:
        return os.environ[name]
    try:
        import streamlit as st
        return st.secrets.get(name, default)
    except Exception:  # no secrets file (local runs, tests)
        return default

# Embeddings (must be the same model for ingest and for questions)
EMBED_MODEL = "intfloat/multilingual-e5-small"

# Chunking
CHUNK_SIZE = 1500      # characters, roughly 350 tokens
CHUNK_OVERLAP = 200    # about 13% of the chunk

# Retrieval
TOP_K = 5              # chunks sent to the AI per question
MIN_SIMILARITY = 0.80  # refuse without calling the AI if the best chunk is below this
HYBRID = False         # True = fuse BM25 keyword search with vector search (RRF)
CANDIDATES = 20        # how many results each retriever returns before fusion

# Storage
CHROMA_PATH = "chroma_db"
COLLECTION = "gov_faq"

# AI model: "ollama" on your laptop, "gemini" online
AI_PROVIDER = _setting("AI_PROVIDER", "ollama")
OLLAMA_MODEL = _setting("OLLAMA_MODEL", "qwen2.5:3b")
GEMINI_MODEL = _setting("GEMINI_MODEL", "gemini-3.6-flash")  # stable Flash as of Dec 2026; check AI Studio
# Tried in order when the main model is busy (HTTP 503) or rate-limited (429).
GEMINI_FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

# Public app limits
MAX_QUESTIONS_PER_SESSION = 20
