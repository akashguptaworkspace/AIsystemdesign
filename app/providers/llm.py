from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from app.config import Settings

DEFAULT_GOOGLE_LLM = "gemini-3.5-flash-lite"


def get_llm(settings: Settings, model: str | None = None) -> BaseChatModel:
    """The chat model used everywhere in DocuMind (`model`: another one, e.g. VISION_MODEL)."""
    chosen = model or settings.llm_model
    if settings.use_google(chosen):
        if not chosen.startswith("gemini"):
            chosen = DEFAULT_GOOGLE_LLM
        return ChatGoogleGenerativeAI(
            model=chosen,
            temperature=settings.temperature,
            api_key=settings.google_api_key,
            retries=2,
            max_tokens=settings.max_answer_tokens or None,
        )
    return ChatOpenAI(
        model=chosen,
        temperature=settings.temperature,
        api_key=settings.openai_api_key,
        max_retries=2,  # retry short network hiccups automatically
        # Section 15: the longest answer it may write (output tokens cost 4× input ones)
        max_tokens=settings.max_answer_tokens or None,
    )
