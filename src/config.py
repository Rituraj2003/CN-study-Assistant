"""Central configuration and LLM factory for the CN RAG agent."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Paths: app lives inside <Computer Network>/cn-rag-app/
APP_DIR = Path(__file__).resolve().parent.parent
CN_DOCS_DIR = APP_DIR.parent
DATA_DIR = APP_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma"
BM25_PATH = DATA_DIR / "bm25.pkl"
MANIFEST_PATH = DATA_DIR / "manifest.json"
LOGS_DIR = APP_DIR / "logs"
TRACE_LOG_PATH = LOGS_DIR / "traces.jsonl"

CHROMA_COLLECTION_NAME = "cn_documents"

# Chunking & retrieval hyperparameters
CHUNK_SIZE = 850
CHUNK_OVERLAP = 120
RETRIEVAL_TOP_K = 6
MAX_QUERY_RETRIES = 1

# LLM client reliability settings
LLM_TIMEOUT_SECONDS = 30.0
LLM_MAX_RETRIES = 2


def load_settings() -> dict[str, str]:
    """Load runtime settings from .env (reloaded so UI edits take effect immediately)."""
    load_dotenv(APP_DIR / ".env", override=True)
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    default_models = {
        "gemini": "gemini-3.5-flash-lite",
        "openai": "gpt-4o-mini",
        "groq": "llama-3.3-70b-versatile",
    }
    model = os.getenv("LLM_MODEL", "").strip() or default_models.get(provider, "gemini-3.5-flash-lite")
    include_pptx = os.getenv("INCLUDE_PPTX", "false").strip().lower() == "true"

    return {
        "provider": provider,
        "model": model,
        "include_pptx": str(include_pptx).lower(),
        "langsmith_enabled": str(
            os.getenv("LANGCHAIN_TRACING_V2", "false").strip().lower() == "true"
            and bool(os.getenv("LANGCHAIN_API_KEY", "").strip())
        ).lower(),
    }


def get_api_key_status() -> tuple[bool, str]:
    """Check whether an API key is configured for the selected LLM provider."""
    settings = load_settings()
    provider = settings["provider"]

    if provider == "gemini":
        key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if not key or key == "your_gemini_api_key_here":
            return False, "Missing GEMINI_API_KEY (or GOOGLE_API_KEY) in .env"
        return True, f"Gemini key configured ({settings['model']})"

    if provider == "openai":
        key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if not key or key == "your_openai_api_key_here":
            return False, "Missing OPENAI_API_KEY in .env"
        return True, f"OpenAI key configured ({settings['model']})"

    if provider == "groq":
        key = (os.getenv("GROQ_API_KEY") or "").strip()
        if not key or key == "your_groq_api_key_here":
            return False, "Missing GROQ_API_KEY in .env"
        return True, f"Groq key configured ({settings['model']})"

    return False, f"Unsupported LLM_PROVIDER: {provider}"


def get_llm(temperature: float = 0.0):
    """Instantiate the configured LangChain chat model."""
    settings = load_settings()
    ok, msg = get_api_key_status()
    if not ok:
        raise RuntimeError(msg)

    provider = settings["provider"]
    model = settings["model"]

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        kwargs: dict[str, object] = {
            "model": model,
            "google_api_key": api_key,
            "timeout": LLM_TIMEOUT_SECONDS,
            "max_retries": LLM_MAX_RETRIES,
        }
        if "gemini-3.5" not in model:
            kwargs["temperature"] = temperature
        return ChatGoogleGenerativeAI(**kwargs)

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            temperature=temperature,
            request_timeout=LLM_TIMEOUT_SECONDS,
            max_retries=LLM_MAX_RETRIES,
        )

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model,
            temperature=temperature,
            request_timeout=LLM_TIMEOUT_SECONDS,
            max_retries=LLM_MAX_RETRIES,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")
