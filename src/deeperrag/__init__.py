"""Cost-bounded adaptive hierarchical RAG engine and local context compiler."""

from deeperrag.config import AppConfig, load_config
from deeperrag.models import ContextPack, QueryResponse, ScopeFilter
from deeperrag.sdk import DeeperRAG

__version__ = "0.1.0"

__all__ = [
    "AppConfig",
    "ContextPack",
    "DeeperRAG",
    "QueryResponse",
    "ScopeFilter",
    "__version__",
    "load_config",
]
