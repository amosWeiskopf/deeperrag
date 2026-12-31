"""Provider exports and factory helpers."""

from deeperrag.config import AppConfig
from deeperrag.providers.base import (
    ChatCompletionResult,
    ChatMessage,
    ChatModel,
    Embedder,
    Reranker,
    TokenOverflowError,
)
from deeperrag.providers.cassettes import CassetteChatModel
from deeperrag.providers.chat import (
    AnthropicChatModel,
    OfflineTestChatModel,
    OpenAICompatibleChatModel,
)
from deeperrag.providers.embeddings import (
    DeterministicTestEmbedder,
    FastEmbedEmbedder,
    OpenAICompatibleEmbedder,
    VoyageEmbedder,
)
from deeperrag.providers.reranker import FastEmbedReranker, LexicalOverlapReranker
from deeperrag.tokens import TokenCounter


def build_embedder(config: AppConfig) -> Embedder:
    emb = config.embeddings
    if emb.provider == "test_deterministic":
        return DeterministicTestEmbedder()
    if emb.provider == "openai_compatible":
        return OpenAICompatibleEmbedder(
            model_name=emb.model_name,
            base_url=emb.base_url or "https://api.openai.com/v1",
            api_key_env=emb.api_key_env or "OPENAI_API_KEY",
            batch_size=emb.batch_size,
            timeout_seconds=emb.timeout_seconds,
        )
    if emb.provider == "voyage":
        return VoyageEmbedder(
            model_name=emb.model_name,
            base_url=emb.base_url or "https://api.voyageai.com/v1",
            api_key_env=emb.api_key_env or "VOYAGE_API_KEY",
            batch_size=emb.batch_size,
            timeout_seconds=emb.timeout_seconds,
        )
    return FastEmbedEmbedder(
        model_name=emb.model_name,
        cache_dir=emb.cache_dir,
        batch_size=emb.batch_size,
    )


def build_reranker(config: AppConfig) -> Reranker | None:
    if not config.reranker.enabled:
        return None
    if config.reranker.provider == "lexical":
        return LexicalOverlapReranker()
    return FastEmbedReranker(
        model_name=config.reranker.model_name,
        cache_dir=config.embeddings.cache_dir,
    )


def build_chat_model(config: AppConfig, token_counter: TokenCounter) -> ChatModel:
    if config.models.provider == "openai_compatible":
        return OpenAICompatibleChatModel(
            base_url=config.models.base_url,
            api_key_env=config.models.api_key_env,
            timeout_seconds=config.models.timeout_seconds,
        )
    if config.models.provider == "anthropic":
        key_env = (
            "ANTHROPIC_API_KEY"
            if config.models.api_key_env == "OPENAI_API_KEY"
            else config.models.api_key_env
        )
        return AnthropicChatModel(
            api_key_env=key_env,
            timeout_seconds=config.models.timeout_seconds,
        )
    return OfflineTestChatModel(token_counter=token_counter)


__all__ = [
    "AnthropicChatModel",
    "CassetteChatModel",
    "ChatCompletionResult",
    "ChatMessage",
    "ChatModel",
    "DeterministicTestEmbedder",
    "Embedder",
    "FastEmbedEmbedder",
    "FastEmbedReranker",
    "LexicalOverlapReranker",
    "OfflineTestChatModel",
    "OpenAICompatibleChatModel",
    "OpenAICompatibleEmbedder",
    "Reranker",
    "TokenOverflowError",
    "VoyageEmbedder",
    "build_chat_model",
    "build_embedder",
    "build_reranker",
]
