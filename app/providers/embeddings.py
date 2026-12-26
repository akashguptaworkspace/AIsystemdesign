from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings

from app.config import Settings

DEFAULT_GOOGLE_EMBEDDING = "gemini-embedding-001"


def get_embeddings(settings: Settings) -> Embeddings:
    """The embedding model used everywhere in DocuMind (text → vector)."""
    if settings.use_google(settings.embedding_model):
        model = settings.embedding_model
        if model.startswith("text-embedding-"):
            model = DEFAULT_GOOGLE_EMBEDDING
        return GoogleGenerativeAIEmbeddings(model=model, api_key=settings.google_api_key)
    return OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key)
