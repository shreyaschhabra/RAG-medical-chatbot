"""RAG pipeline — resource loading, retrieval, reranking, and generation.

Import this module from app.py. All ML/LLM logic lives here; no UI code.
"""
import csv
import logging
import os
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

from config import (
    DB_PATH, EMBED_MODEL, FALLBACK_REPO_IDS, FETCH_K, GEMINI_MODEL, GEMINI_URL, MAX_TOKENS,
    RERANK_MODEL, REPO_ID, ROUTER_URL, TEMPERATURE, TOP_K,
)
from ingest import build_vectorstore

load_dotenv()

logger = logging.getLogger(__name__)

_SYSTEM = (
    "You are MediBot, a medical Q&A assistant. "
    "Answer ONLY using the context below. "
    "If the answer is not in the context, say 'I don't have that information in my knowledge base.'"
    "\n\nContext:\n{context}"
)


def _secret(name: str) -> str:
    try:
        return st.secrets.get(name) or os.environ.get(name, "")
    except Exception:
        return os.environ.get(name, "")


class LLMUnavailable(Exception):
    """No configured model could answer. The message lists each model's HTTP status or error type."""


@st.cache_resource(show_spinner=False)
def get_client(url: str, secret_name: str) -> InferenceClient:
    """Client for one OpenAI-compatible endpoint."""
    return InferenceClient(base_url=url, api_key=_secret(secret_name), timeout=60)


def _models() -> list:
    """(model, url, secret name) in the order they are tried."""
    models = [(m, ROUTER_URL, "HF_TOKEN") for m in [REPO_ID, *FALLBACK_REPO_IDS]]
    if _secret("GEMINI_API_KEY"):
        models.append((GEMINI_MODEL, GEMINI_URL, "GEMINI_API_KEY"))
    return models


@st.cache_resource(show_spinner="Loading knowledge base and models — first run takes ~60 s…")
def load_resources():
    """Load (or build) FAISS, BM25 and the cross-encoder. Cached for the session lifetime."""
    if not os.path.exists(f"{DB_PATH}/index.faiss"):
        build_vectorstore()

    emb = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    db  = FAISS.load_local(DB_PATH, emb, allow_dangerous_deserialization=True)

    all_docs  = list(db.docstore._dict.values())
    bm25      = BM25Retriever.from_documents(all_docs)
    bm25.k    = FETCH_K
    faiss_ret = db.as_retriever(search_kwargs={"k": FETCH_K})
    retriever = EnsembleRetriever(retrievers=[bm25, faiss_ret], weights=[0.4, 0.6])

    reranker = CrossEncoder(RERANK_MODEL)

    return retriever, reranker


def retrieve_docs(query: str, retriever, reranker) -> list:
    """Hybrid-retrieve FETCH_K candidates, then rerank and return top TOP_K."""
    docs   = retriever.invoke(query)
    pairs  = [[query, d.page_content] for d in docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, docs), reverse=True)
    return [doc for _, doc in ranked[:TOP_K]]


def stream_response(query: str, history: list, docs: list):
    """Yield response tokens one by one, with the last 3 conversation turns as context.

    Models are tried in order until one answers. Raises LLMUnavailable if none does.
    """
    context  = "\n\n---\n\n".join(d.page_content for d in docs)
    hist_str = "\n".join(f"Human: {q}\nAssistant: {a}" for q, a in history[-3:])
    system   = _SYSTEM.format(context=context)
    if hist_str:
        system += f"\n\nConversation so far:\n{hist_str}"

    messages = [{"role": "system", "content": system}, {"role": "user", "content": query}]
    reasons = []
    for model, url, secret_name in _models():
        started = False
        try:
            chunks = get_client(url, secret_name).chat.completions.create(
                model=model, messages=messages, stream=True,
                temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
            )
            for chunk in chunks:
                text = chunk.choices[0].delta.content if chunk.choices else None
                if text:
                    started = True
                    yield text
        except Exception as error:
            logger.exception("Model %s failed", model)
            status = getattr(getattr(error, "response", None), "status_code", None)
            reasons.append(str(status or type(error).__name__))
            if started:  # part of an answer is on screen: do not restart with another model
                yield "\n\n*The answer was cut short. Please ask again.*"
        if started:
            st.session_state["answered_by"] = model
            return
    raise LLMUnavailable(", ".join(reasons))


def log_feedback(question: str, answer: str, rating: str) -> None:
    """Append one feedback row to feedback.csv."""
    with open("feedback.csv", "a", newline="") as f:
        csv.writer(f).writerow([datetime.now().isoformat(), question, answer[:300], rating])
