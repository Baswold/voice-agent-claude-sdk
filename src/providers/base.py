"""Base provider abstraction for multi-LLM support."""

from abc import ABC, abstractmethod
from typing import AsyncIterator, Dict, Any, List, Optional
from dataclasses import dataclass
from enum import Enum


class MessageRole(str, Enum):
    """Message roles in conversation."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


@dataclass
class ToolCall:
    """Represents a tool call from the LLM."""
    name: str
    arguments: Dict[str, Any]
    id: str


@dataclass
class AgentResponse:
    """Streaming response chunk from the agent."""
    content: str = ""
    tool_calls: List[ToolCall] = None
    is_final: bool = False

    def __post_init__(self):
        if self.tool_calls is None:
            self.tool_calls = []


@dataclass
class Message:
    """Conversation message."""
    role: MessageRole
    content: str
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


class BaseProvider(ABC):
    """
    Abstract base class for LLM providers.

    Providers must implement streaming chat with tool support.
    Claude SDK provider gets built-in tools, others implement manually.
    """

    def __init__(self, api_key: str, model: Optional[str] = None):
        """
        Initialize provider.

        Args:
            api_key: API key for the provider
            model: Model identifier (provider-specific)
        """
        self.api_key = api_key
        self.model = model

    @abstractmethod
    async def stream_chat(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        system_prompt: Optional[str] = None
    ) -> AsyncIterator[AgentResponse]:
        """
        Stream chat completion with tool support.

        Args:
            messages: Conversation history
            tools: Available tools (in provider-specific format)
            system_prompt: System prompt to guide behavior

        Yields:
            AgentResponse chunks as they become available
        """
        pass

    @abstractmethod
    async def execute_tool(self, tool_call: ToolCall) -> Any:
        """
        Execute a tool and return the result.

        Args:
            tool_call: Tool call to execute

        Returns:
            Tool execution result
        """
        pass

    @abstractmethod
    def get_available_tools(self) -> List[Dict[str, Any]]:
        """
        Get list of available tools in provider-specific format.

        Returns:
            List of tool definitions
        """
        pass

    async def cleanup(self):
        """Cleanup resources. Override if needed."""
        pass
