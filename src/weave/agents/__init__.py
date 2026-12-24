"""Harness-agnostic agent adapters, FreeHand prompt/meter, Zone 1 providers, and registry."""

from __future__ import annotations

from weave.agents.base import (
    AgentAdapter,
    AgentCapabilities,
    AgentContext,
    EventCallback,
    MeterSnapshot,
    PhaseMode,
    SessionMode,
    SessionResult,
)
from weave.agents.cli_harnesses import (
    AgyAdapter,
    ClaudeCodeAdapter,
    CodexAdapter,
    FreehandCliAdapter,
)
from weave.agents.freehand_api import (
    BASH_TOOL,
    FreehandApiAdapter,
    TranscriptValidationError,
    validate_transcript,
)
from weave.agents.prompt import build_runtime_prompt, format_meter_line
from weave.agents.providers import (
    AnthropicMessagesProvider,
    GeminiProvider,
    LLMProvider,
    OpenAIChatCompletionsProvider,
    OpenAIResponsesProvider,
    ProviderError,
    ProviderResponse,
    ToolCall,
    ToolDefinition,
    UsageTokens,
    create_provider,
)
from weave.agents.registry import (
    AGENT_ENTRY_POINT_GROUP,
    discover_agents,
    get_agent,
    get_agent_entry_point,
    list_agents,
    load_agent_class,
)

__all__ = [
    "AGENT_ENTRY_POINT_GROUP",
    "BASH_TOOL",
    "AgentAdapter",
    "AgentCapabilities",
    "AgentContext",
    "AgyAdapter",
    "AnthropicMessagesProvider",
    "ClaudeCodeAdapter",
    "CodexAdapter",
    "EventCallback",
    "FreehandApiAdapter",
    "FreehandCliAdapter",
    "GeminiProvider",
    "LLMProvider",
    "MeterSnapshot",
    "OpenAIChatCompletionsProvider",
    "OpenAIResponsesProvider",
    "PhaseMode",
    "ProviderError",
    "ProviderResponse",
    "SessionMode",
    "SessionResult",
    "ToolCall",
    "ToolDefinition",
    "TranscriptValidationError",
    "UsageTokens",
    "build_runtime_prompt",
    "create_provider",
    "discover_agents",
    "format_meter_line",
    "get_agent",
    "get_agent_entry_point",
    "list_agents",
    "load_agent_class",
    "validate_transcript",
]
