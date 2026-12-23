REPO_ID       = "Qwen/Qwen3-30B-A3B-Instruct-2507"
# Tried in order if the main model is no longer hosted or fails before answering
FALLBACK_REPO_IDS = ["Qwen/Qwen2.5-72B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"]
EMBED_MODEL   = "BAAI/bge-base-en-v1.5"       # retrieval-optimised; much stronger than MiniLM
RERANK_MODEL  = "cross-encoder/ms-marco-MiniLM-L-6-v2"
ROUTER_URL    = "https://router.huggingface.co/v1"
# Used last, and only when GEMINI_API_KEY is set (Gemini's OpenAI-compatible endpoint)
GEMINI_URL    = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GEMINI_MODEL  = "gemini-3.1-flash-lite"
DB_PATH       = "vectorstore/db_faiss"
DATA_PATH     = "data/"
CHUNK_SIZE    = 1000                            # was 500 — preserves full medical sentences
CHUNK_OVERLAP = 200                             # was 50  — avoids context cut-off at boundaries
FETCH_K       = 15                              # was 8   — more candidates before reranking
TOP_K         = 5                              # was 3   — more context for the LLM
TEMPERATURE   = 0.4
MAX_TOKENS    = 512
