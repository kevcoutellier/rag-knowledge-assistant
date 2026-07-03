"""Provider factory — swap Azure OpenAI / OpenAI / Ollama with a single env var."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from .config import Settings, get_settings


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    s = settings or get_settings()
    match s.llm_provider:
        case "azure":
            from langchain_openai import AzureChatOpenAI

            return AzureChatOpenAI(
                azure_endpoint=s.azure_openai_endpoint,
                api_key=s.azure_openai_api_key,
                api_version=s.azure_openai_api_version,
                azure_deployment=s.azure_openai_chat_deployment,
                temperature=s.temperature,
            )
        case "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                api_key=s.openai_api_key,
                model=s.openai_chat_model,
                temperature=s.temperature,
            )
        case "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(
                base_url=s.ollama_base_url,
                model=s.ollama_chat_model,
                temperature=s.temperature,
            )
    raise ValueError(f"Unknown LLM provider: {s.llm_provider}")


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    s = settings or get_settings()
    match s.effective_embedding_provider:
        case "azure":
            from langchain_openai import AzureOpenAIEmbeddings

            return AzureOpenAIEmbeddings(
                azure_endpoint=s.azure_openai_endpoint,
                api_key=s.azure_openai_api_key,
                api_version=s.azure_openai_api_version,
                azure_deployment=s.azure_openai_embedding_deployment,
            )
        case "openai":
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(api_key=s.openai_api_key, model=s.openai_embedding_model)
        case "ollama":
            from langchain_ollama import OllamaEmbeddings

            return OllamaEmbeddings(base_url=s.ollama_base_url, model=s.ollama_embedding_model)
    raise ValueError(f"Unknown embedding provider: {s.effective_embedding_provider}")
