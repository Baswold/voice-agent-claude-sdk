"""Claude provider using Claude Agent SDK with full tool support."""

from typing import AsyncIterator, List, Dict, Any, Optional
from .base import BaseProvider, Message, AgentResponse, ToolCall, MessageRole
from ..tools.mcp_server import create_voice_mcp_server


class ClaudeProvider(BaseProvider):
    """
    Premium provider using Claude Agent SDK.

    Features:
    - Built-in tools: Bash, Read, Write, Edit, Glob, Grep, WebSearch, WebFetch
    - Custom MCP tools: quit_agent, get_current_time, calculate, interrupt_agent
    - Native streaming support
    - Multi-turn conversation management
    """

    def __init__(self, api_key: str, model: Optional[str] = None):
        """
        Initialize Claude Provider with SDK.

        Args:
            api_key: Anthropic API key
            model: Claude model to use (default: claude-sonnet-4-5-20251101)
        """
        super().__init__(api_key, model or "claude-sonnet-4-5-20251101")

        try:
            from claude_agent_sdk import ClaudeAgentOptions
            from anthropic import AsyncAnthropic

            self.anthropic_client = AsyncAnthropic(api_key=api_key)
            self.options_class = ClaudeAgentOptions

            # Create MCP server with custom tools
            self.mcp_server = create_voice_mcp_server()

            # Built-in SDK tools that are automatically available
            self.builtin_tools = [
                "Bash",      # Execute terminal commands (long)
                "Read",      # Read files (medium)
                "Write",     # Write files (long)
                "Edit",      # Edit files (long)
                "Glob",      # Find files by pattern (medium)
                "Grep",      # Search file contents (medium)
            ]

            # Custom MCP tools
            self.custom_tools = [
                "mcp__voice-agent-tools__quit_agent",
                "mcp__voice-agent-tools__get_current_time",
                "mcp__voice-agent-tools__calculate",
                "mcp__voice-agent-tools__interrupt_agent",
            ]

            # All available tools
            self.all_tools = self.builtin_tools + self.custom_tools

            self.conversation_history = []

        except ImportError as e:
            raise ImportError(
                "Claude Agent SDK is required for ClaudeProvider. "
                "Install with: pip install claude-agent-sdk"
            ) from e

    async def stream_chat(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        system_prompt: Optional[str] = None
    ) -> AsyncIterator[AgentResponse]:
        """
        Stream chat completion using Claude SDK.

        Args:
            messages: Conversation messages
            tools: Tools to use (defaults to all available tools)
            system_prompt: System prompt for agent behavior

        Yields:
            AgentResponse chunks
        """
        try:
            from claude_agent_sdk import query, ClaudeAgentOptions

            # Convert messages to SDK format
            sdk_messages = self._convert_messages_to_sdk(messages)

            # Build tools list
            tools_list = tools if tools is not None else self.all_tools

            # Create options
            options = ClaudeAgentOptions(
                mcp_servers={"voice-agent-tools": self.mcp_server},
                allowed_tools=tools_list,
                system_prompt=system_prompt or "",
                model=self.model,
            )

            # Stream using SDK
            current_content = []
            current_tool_calls = []

            async for message in query(
                prompt=sdk_messages,
                options=options
            ):
                # Parse SDK message
                response = self._parse_sdk_message(message)

                if response:
                    yield response

        except Exception as e:
            # Yield error as final response
            yield AgentResponse(
                content=f"Error during chat: {str(e)}",
                is_final=True
            )

    async def execute_tool(self, tool_call: ToolCall) -> Any:
        """
        Execute a tool.

        For Claude SDK, tools are executed automatically during streaming.
        This method is primarily for manual tool execution or non-SDK providers.

        Args:
            tool_call: Tool to execute

        Returns:
            Tool result
        """
        # Import tool implementations
        from ..tools.mcp_server import (
            quit_agent_impl,
            get_current_time_impl,
            calculate_impl,
            interrupt_agent_impl
        )

        tool_map = {
            "quit_agent": quit_agent_impl,
            "mcp__voice-agent-tools__quit_agent": quit_agent_impl,
            "get_current_time": get_current_time_impl,
            "mcp__voice-agent-tools__get_current_time": get_current_time_impl,
            "calculate": calculate_impl,
            "mcp__voice-agent-tools__calculate": calculate_impl,
            "interrupt_agent": interrupt_agent_impl,
            "mcp__voice-agent-tools__interrupt_agent": interrupt_agent_impl,
        }

        tool_func = tool_map.get(tool_call.name)
        if tool_func:
            result = await tool_func(**tool_call.arguments)
            return result
        else:
            return {"error": f"Unknown tool: {tool_call.name}"}

    def get_available_tools(self) -> List[Dict[str, Any]]:
        """
        Get available tools.

        For Claude SDK, returns tool names. Tool definitions are handled
        internally by the SDK.

        Returns:
            List of tool identifiers
        """
        return [{"name": tool} for tool in self.all_tools]

    def _convert_messages_to_sdk(self, messages: List[Message]) -> List[Dict[str, Any]]:
        """Convert Message objects to SDK format."""
        sdk_messages = []

        for msg in messages:
            sdk_msg = {
                "role": msg.role.value,
                "content": msg.content
            }

            if msg.tool_calls:
                sdk_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments
                        }
                    }
                    for tc in msg.tool_calls
                ]

            if msg.tool_call_id:
                sdk_msg["tool_call_id"] = msg.tool_call_id

            if msg.name:
                sdk_msg["name"] = msg.name

            sdk_messages.append(sdk_msg)

        return sdk_messages

    def _parse_sdk_message(self, sdk_message) -> Optional[AgentResponse]:
        """
        Parse SDK message into AgentResponse.

        Args:
            sdk_message: Message from Claude SDK

        Returns:
            AgentResponse or None if not a content message
        """
        try:
            # Check message type
            if hasattr(sdk_message, "type"):
                if sdk_message.type == "assistant":
                    # Assistant message with content
                    if hasattr(sdk_message, "message") and sdk_message.message:
                        content = ""
                        tool_calls = []

                        if hasattr(sdk_message.message, "content"):
                            for block in sdk_message.message.content:
                                if hasattr(block, "text"):
                                    content += block.text
                                elif hasattr(block, "type") and block.type == "tool_use":
                                    # Tool use block
                                    tool_calls.append(ToolCall(
                                        name=block.name,
                                        arguments=block.input if hasattr(block, "input") else {},
                                        id=block.id if hasattr(block, "id") else ""
                                    ))

                        if content or tool_calls:
                            return AgentResponse(
                                content=content,
                                tool_calls=tool_calls,
                                is_final=False
                            )

                elif sdk_message.type == "result":
                    # Final result
                    if hasattr(sdk_message, "result"):
                        return AgentResponse(
                            content=str(sdk_message.result),
                            is_final=True
                        )

        except Exception as e:
            # Log parse error but don't crash
            print(f"Warning: Error parsing SDK message: {e}")

        return None

    async def cleanup(self):
        """Cleanup resources."""
        await self.anthropic_client.close()
