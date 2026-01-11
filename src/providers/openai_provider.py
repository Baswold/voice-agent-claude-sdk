"""OpenAI provider with manual tool implementation."""

import json
from typing import AsyncIterator, List, Dict, Any, Optional
from .base import BaseProvider, Message, AgentResponse, ToolCall, MessageRole


class OpenAIProvider(BaseProvider):
    """
    OpenAI provider using direct API calls.

    Features:
    - Direct OpenAI API integration
    - Manual tool schema implementation
    - Streaming response support
    - Basic tool set (quit, time, calculate)

    Note: Does not have Claude SDK's built-in tools (Bash, Read, Write, etc.)
    """

    def __init__(self, api_key: str, model: Optional[str] = None):
        """
        Initialize OpenAI Provider.

        Args:
            api_key: OpenAI API key
            model: OpenAI model to use (default: gpt-4-turbo-preview)
        """
        super().__init__(api_key, model or "gpt-4-turbo-preview")

        try:
            from openai import AsyncOpenAI

            self.client = AsyncOpenAI(api_key=api_key)

        except ImportError:
            raise ImportError(
                "OpenAI SDK required. Install with: pip install openai"
            )

    async def stream_chat(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        system_prompt: Optional[str] = None
    ) -> AsyncIterator[AgentResponse]:
        """
        Stream chat completion using OpenAI API.

        Args:
            messages: Conversation messages
            tools: Tools to use (OpenAI tool format)
            system_prompt: System prompt

        Yields:
            AgentResponse chunks
        """
        try:
            # Convert messages to OpenAI format
            openai_messages = self._convert_messages(messages, system_prompt)

            # Get tool schemas
            tool_schemas = tools if tools else self.get_available_tools()

            # Stream completion
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=openai_messages,
                tools=tool_schemas if tool_schemas else None,
                stream=True
            )

            current_content = ""
            current_tool_calls = {}

            async for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None

                if delta:
                    # Handle content
                    if delta.content:
                        current_content += delta.content
                        yield AgentResponse(
                            content=delta.content,
                            is_final=False
                        )

                    # Handle tool calls
                    if delta.tool_calls:
                        for tool_call_delta in delta.tool_calls:
                            idx = tool_call_delta.index
                            if idx not in current_tool_calls:
                                current_tool_calls[idx] = {
                                    "id": tool_call_delta.id or "",
                                    "name": "",
                                    "arguments": ""
                                }

                            if tool_call_delta.function:
                                if tool_call_delta.function.name:
                                    current_tool_calls[idx]["name"] = tool_call_delta.function.name

                                if tool_call_delta.function.arguments:
                                    current_tool_calls[idx]["arguments"] += tool_call_delta.function.arguments

                # Check for finish
                if chunk.choices and chunk.choices[0].finish_reason:
                    # Execute any collected tool calls
                    if current_tool_calls:
                        tool_call_list = []
                        for tc_data in current_tool_calls.values():
                            try:
                                args = json.loads(tc_data["arguments"]) if tc_data["arguments"] else {}
                                tool_call = ToolCall(
                                    name=tc_data["name"],
                                    arguments=args,
                                    id=tc_data["id"]
                                )
                                tool_call_list.append(tool_call)
                            except json.JSONDecodeError as e:
                                print(f"Error parsing tool arguments: {e}")

                        if tool_call_list:
                            yield AgentResponse(
                                content="",
                                tool_calls=tool_call_list,
                                is_final=False
                            )

                    # Final response
                    yield AgentResponse(
                        content="",
                        is_final=True
                    )

        except Exception as e:
            yield AgentResponse(
                content=f"Error during OpenAI chat: {str(e)}",
                is_final=True
            )

    async def execute_tool(self, tool_call: ToolCall) -> Any:
        """
        Execute a tool.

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
            "get_current_time": get_current_time_impl,
            "calculate": calculate_impl,
            "interrupt_agent": interrupt_agent_impl,
        }

        tool_func = tool_map.get(tool_call.name)
        if tool_func:
            result = await tool_func(**tool_call.arguments)
            return result
        else:
            return {"error": f"Unknown tool: {tool_call.name}"}

    def get_available_tools(self) -> List[Dict[str, Any]]:
        """
        Get available tools in OpenAI format.

        Returns:
            List of OpenAI tool schemas
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": "quit_agent",
                    "description": "Gracefully exit the voice agent. Use when user says goodbye, quit, exit, or stop.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "farewell_message": {
                                "type": "string",
                                "description": "A friendly goodbye message to speak"
                            }
                        },
                        "required": ["farewell_message"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_current_time",
                    "description": "Get the current date and time in various formats",
                    "parameters": {
                        "type": "object",
                        "properties": {}
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": "Perform mathematical calculations. Supports +, -, *, /, ** operations",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {
                                "type": "string",
                                "description": "Mathematical expression to evaluate (e.g., '2 + 2 * 3')"
                            }
                        },
                        "required": ["expression"]
                    }
                }
            }
        ]

    def _convert_messages(
        self,
        messages: List[Message],
        system_prompt: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Convert Message objects to OpenAI format."""
        openai_messages = []

        # Add system prompt if provided
        if system_prompt:
            openai_messages.append({
                "role": "system",
                "content": system_prompt
            })

        # Convert messages
        for msg in messages:
            openai_msg = {
                "role": msg.role.value,
                "content": msg.content
            }

            if msg.tool_calls:
                openai_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments)
                        }
                    }
                    for tc in msg.tool_calls
                ]

            if msg.tool_call_id:
                openai_msg["tool_call_id"] = msg.tool_call_id

            openai_messages.append(openai_msg)

        return openai_messages

    async def cleanup(self):
        """Cleanup resources."""
        await self.client.close()
