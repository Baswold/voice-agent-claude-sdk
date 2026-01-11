"""Ollama provider for local LLM support."""

import json
from typing import AsyncIterator, List, Dict, Any, Optional
from .base import BaseProvider, Message, AgentResponse, ToolCall, MessageRole


class OllamaProvider(BaseProvider):
    """
    Ollama provider for local LLM inference.

    Features:
    - Local inference (privacy, offline capable)
    - OpenAI-compatible API
    - Manual tool schema implementation
    - Streaming response support
    - Basic tool set (quit, time, calculate)

    Note: Does not have Claude SDK's built-in tools (Bash, Read, Write, etc.)
    Requires Ollama server running locally.
    """

    def __init__(
        self,
        api_key: str = "ollama",
        model: Optional[str] = None,
        base_url: str = "http://localhost:11434/v1"
    ):
        """
        Initialize Ollama Provider.

        Args:
            api_key: Dummy API key (Ollama doesn't require authentication)
            model: Ollama model to use (default: llama3.2)
            base_url: Ollama server URL (default: http://localhost:11434/v1)
        """
        super().__init__(api_key, model or "llama3.2")
        self.base_url = base_url

        try:
            from openai import AsyncOpenAI

            # Use OpenAI client with Ollama base URL
            self.client = AsyncOpenAI(
                api_key=api_key,  # Ollama ignores this
                base_url=base_url
            )

        except ImportError:
            raise ImportError(
                "OpenAI SDK required for Ollama. Install with: pip install openai"
            )

    async def stream_chat(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        system_prompt: Optional[str] = None
    ) -> AsyncIterator[AgentResponse]:
        """
        Stream chat completion using Ollama API.

        Args:
            messages: Conversation messages
            tools: Tools to use (OpenAI tool format)
            system_prompt: System prompt

        Yields:
            AgentResponse chunks
        """
        try:
            # Convert messages to OpenAI format
            ollama_messages = self._convert_messages(messages, system_prompt)

            # Get tool schemas
            tool_schemas = tools if tools else self.get_available_tools()

            # Stream completion
            # Note: Some Ollama models may not support tool calling
            stream_params = {
                "model": self.model,
                "messages": ollama_messages,
                "stream": True
            }

            # Only add tools if model supports them
            if tool_schemas and self._supports_tools():
                stream_params["tools"] = tool_schemas

            stream = await self.client.chat.completions.create(**stream_params)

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

                    # Handle tool calls (if supported)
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
                content=f"Error during Ollama chat: {str(e)}. Is Ollama running at {self.base_url}?",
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
        """Convert Message objects to Ollama (OpenAI) format."""
        ollama_messages = []

        # Add system prompt if provided
        if system_prompt:
            ollama_messages.append({
                "role": "system",
                "content": system_prompt
            })

        # Convert messages
        for msg in messages:
            ollama_msg = {
                "role": msg.role.value,
                "content": msg.content
            }

            if msg.tool_calls:
                ollama_msg["tool_calls"] = [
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
                ollama_msg["tool_call_id"] = msg.tool_call_id

            ollama_messages.append(ollama_msg)

        return ollama_messages

    def _supports_tools(self) -> bool:
        """
        Check if current model supports tool calling.

        Returns:
            True if model likely supports tools
        """
        # Models known to support tool calling
        tool_capable_models = [
            "llama3.1",
            "llama3.2",
            "mistral",
            "mixtral",
            "qwen2",
            "qwen2.5"
        ]

        # Check if model name contains any known tool-capable model
        model_lower = self.model.lower()
        return any(capable_model in model_lower for capable_model in tool_capable_models)

    async def cleanup(self):
        """Cleanup resources."""
        await self.client.close()

    @staticmethod
    async def check_server_running(base_url: str = "http://localhost:11434") -> bool:
        """
        Check if Ollama server is running.

        Args:
            base_url: Ollama server URL

        Returns:
            True if server is reachable
        """
        try:
            import httpx

            async with httpx.AsyncClient() as client:
                response = await client.get(f"{base_url}/api/tags", timeout=2.0)
                return response.status_code == 200

        except Exception:
            return False

    @staticmethod
    async def list_available_models(base_url: str = "http://localhost:11434") -> List[str]:
        """
        List available Ollama models.

        Args:
            base_url: Ollama server URL

        Returns:
            List of model names
        """
        try:
            import httpx

            async with httpx.AsyncClient() as client:
                response = await client.get(f"{base_url}/api/tags", timeout=5.0)
                if response.status_code == 200:
                    data = response.json()
                    return [model["name"] for model in data.get("models", [])]

        except Exception as e:
            print(f"Error listing Ollama models: {e}")

        return []
