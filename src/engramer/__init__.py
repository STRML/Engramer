"""N-gram memory and gated retrieval memory for Hugging Face generation."""

from .adapter import EngramAdapter
from .conformal_gate import (
    ConformalDecision,
    ConformalGate,
    CrossEncoderReranker,
    Reranker,
    RerankScore,
    candidate_text,
    retrieve_and_gate,
)
from .gate import ConfidenceGate
from .intermediate import intermediate_memory
from .memory_store import MemoryRecord, MemoryStore, SearchHit
from .projection import SemanticProjection, mine_hard_negatives
from .prompt_inject import format_session_core, format_turn_suffix
from .retrieval import MiniLMEncoder, PromptIndex
from .semantic import Scope, SemanticGate, SemanticIndex
from .span_decoder import GatedSpanLogitsProcessor, bind_continuation_ids
from .ssd import OnlineMemory, SSDMemory

__all__ = [
    "ConfidenceGate",
    "ConformalDecision",
    "ConformalGate",
    "CrossEncoderReranker",
    "EngramAdapter",
    "GatedSpanLogitsProcessor",
    "MemoryRecord",
    "MemoryStore",
    "MiniLMEncoder",
    "OnlineMemory",
    "PromptIndex",
    "RerankScore",
    "Reranker",
    "SSDMemory",
    "Scope",
    "SearchHit",
    "SemanticGate",
    "SemanticIndex",
    "SemanticProjection",
    "bind_continuation_ids",
    "candidate_text",
    "format_session_core",
    "format_turn_suffix",
    "intermediate_memory",
    "mine_hard_negatives",
    "retrieve_and_gate",
]

__version__ = "0.03"
