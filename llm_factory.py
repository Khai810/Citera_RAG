from __future__ import annotations

from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel

from config import settings


def get_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.2,
    streaming: bool = True,
) -> BaseChatModel:
    """Create a chat LLM client for Ollama (local) or Google Gemini (cloud)."""
    selected_provider = (provider or settings.llm_provider).strip().lower()

    if selected_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model or settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=temperature,
        )

    if selected_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not settings.gemini_api_key:
            raise ValueError("Missing GEMINI_API_KEY in environment (.env).")

        return ChatGoogleGenerativeAI(
            model=model or settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=temperature,
            streaming=streaming,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER='{selected_provider}'. Use 'ollama' or 'gemini'."
    )
