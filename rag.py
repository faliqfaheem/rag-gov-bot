"""Step 3: retrieve the most relevant chunks and answer from them only.

Three safeguards against made-up answers:
  1. a relevance threshold: weak matches are refused without calling the AI;
  2. a strict prompt: answer only from the numbered sources and cite them;
  3. code-built citations: [1] is turned into a real URL here, never by the AI.
"""
import functools
import os
import re
import time

import config

REFUSAL = ("I don't know. That isn't covered in the official documents I have.\n\n"
           "Maaf, maklumat ini tiada dalam dokumen rasmi yang saya ada.")

# Kept deliberately short: a longer "v2" prompt (exact numbers, no leading Yes/No)
# made the 3B model answer "No"/"Yes" fragments and refuse far more often.
# See the results table in README.md.
PROMPT = """You answer questions about Malaysian government services.
Use ONLY the numbered sources below. Cite them like [1] or [2].
If the sources do not contain the answer, reply exactly: I don't know.
Answer in the same language as the question. Keep it under 150 words.

Sources:
{sources}

Question: {question}
Answer:"""


@functools.lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)


@functools.lru_cache(maxsize=1)
def _collection():
    import chromadb
    return chromadb.PersistentClient(path=config.CHROMA_PATH).get_collection(config.COLLECTION)


@functools.lru_cache(maxsize=1)
def _bm25():
    """Keyword index over the same chunks, built once from Chroma."""
    from rank_bm25 import BM25Okapi
    data = _collection().get(include=["documents", "metadatas"])
    tokens = [tokenize(d) for d in data["documents"]]
    return BM25Okapi(tokens), data["ids"], data["documents"], data["metadatas"]


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def vector_search(question, k):
    qv = _model().encode("query: " + question, normalize_embeddings=True)
    r = _collection().query(query_embeddings=[qv.tolist()], n_results=k)
    return [
        {"id": i, "text": doc, "meta": meta, "similarity": 1 - dist}
        for i, doc, meta, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])
    ]


def keyword_search(question, k):
    bm25, ids, docs, metas = _bm25()
    scores = bm25.get_scores(tokenize(question))
    best = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)[:k]
    return [{"id": ids[i], "text": docs[i], "meta": metas[i]} for i in best if scores[i] > 0]


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion: merge ranked lists using rank positions only."""
    scores = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking):
            scores[item_id] = scores.get(item_id, 0) + 1 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def retrieve(question, k=None):
    k = k or config.TOP_K
    if not config.HYBRID:
        return vector_search(question, k)
    vec = vector_search(question, config.CANDIDATES)
    kw = keyword_search(question, config.CANDIDATES)
    by_id = {h["id"]: h for h in kw}
    by_id.update({h["id"]: h for h in vec})  # vector hits carry a similarity score
    return [by_id[i] for i in rrf([[h["id"] for h in vec], [h["id"] for h in kw]])][:k]


def top_similarity(hits):
    """Best vector similarity among the hits (keyword-only hits have none)."""
    return max((h.get("similarity") or 0.0 for h in hits), default=0.0)


def _gemini_key():
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    import streamlit as st
    return st.secrets["GEMINI_API_KEY"]


BUSY_CODES = {429, 503}  # rate limit / "model is experiencing high demand"


def with_fallback(models, call, sleep=time.sleep):
    """Try each model in turn; a busy model gets one retry after a short wait."""
    last = None
    for model in models:
        for attempt in range(2):
            try:
                return call(model)
            except Exception as e:
                if getattr(e, "code", None) not in BUSY_CODES:
                    raise
                last = e
                if attempt == 0:
                    sleep(2)
    raise last


def call_llm(prompt):
    if config.AI_PROVIDER == "gemini":
        from google import genai
        client = genai.Client(api_key=_gemini_key())
        models = [config.GEMINI_MODEL] + [m for m in config.GEMINI_FALLBACK_MODELS if m != config.GEMINI_MODEL]
        return with_fallback(
            models, lambda m: client.models.generate_content(model=m, contents=prompt).text or "")
    import ollama
    reply = ollama.chat(model=config.OLLAMA_MODEL, messages=[{"role": "user", "content": prompt}],
                        options={"temperature": 0})
    return reply["message"]["content"]


def answer(question, retrieve=retrieve, llm=call_llm):
    hits = retrieve(question)
    if top_similarity(hits) < config.MIN_SIMILARITY:
        return {"answer": REFUSAL, "sources": [], "hits": hits, "refused": True}

    sources = "\n\n".join(f"[{i + 1}] {h['text']}" for i, h in enumerate(hits))
    text = llm(PROMPT.format(sources=sources, question=question)).strip()
    if text.lower().replace("\u2019", "'").startswith(("i don't know", "i do not know", "saya tidak tahu")):
        return {"answer": REFUSAL, "sources": [], "hits": hits, "refused": True}

    numbers = [n for group in re.findall(r"\[([\d,\s]+)\]", text) for n in re.findall(r"\d+", group)]
    cited = sorted({int(n) for n in numbers if 0 < int(n) <= len(hits)})
    used = [{"n": n, "title": hits[n - 1]["meta"].get("title"), "url": hits[n - 1]["meta"]["source_url"]}
            for n in cited]
    return {"answer": text, "sources": used, "hits": hits, "refused": False}
