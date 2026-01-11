"""OpenRouter provider for multi-model access."""

import json
from typing import AsyncIterator, List, Dict, Any, Optional
from .base import BaseProvider, Message, AgentResponse, ToolCall, MessageRole


class OpenRouterProvider(BaseProvider):
    """
    OpenRouter provider for unified multi-model access.

    Features:
    - Access to multiple LLM providers through one API
    - OpenAI-compatible API
    - Manual tool schema implementation
    - Streaming response support
    - Basic tool set (quit, time, calculate)
    - Model routing and fallbacks

    Note: Does not have Claude SDK's built-in tools (Bash, Read, Write, etc.)
    Requires OpenRouter API key.
    """

    def __init__(
        self,
        api_key: str,
        model: Optional[str] = None,
        site_url: Optional[str] = None,
        app_name: Optional[str] = "voice-agent"
    ):
        """
        Initialize OpenRouter Provider.

        Args:
            api_key: OpenRouter API key
            model: Model identifier (e.g., "anthropic/claude-3.5-sonnet")
            site_url: Your site URL (for rankings)
            app_name: Your app name (for rankings)
        """
        super().__init__(api_key, model or "anthropic/claude-3.5-sonnet")
        self.site_url = site_url
        self.app_name = app_name

        try:
            from openai import AsyncOpenAI

            # Use OpenAI client with OpenRouter base URL
            headers = {
                "HTTP-Referer": site_url if site_url else "http://localhost:3000",
                "X-Title": app_name
            }

            self.client = AsyncOpenAI(
                api_key=api_key,
                base_url="https://openrouter.ai/api/v1",
                default_headers=headers
            )

        except ImportError:
            raise ImportError(
                "OpenAI SDK required for OpenRouter. Install with: pip install openai"
            )

    async def stream_chat(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        system_prompt: Optional[str] = None
    ) -> AsyncIterator[AgentResponse]:
        """
        Stream chat completion using OpenRouter API.

        Args:
            messages: Conversation messages
            tools: Tools to use (OpenAI tool format)
            system_prompt: System prompt

        Yields:
            AgentResponse chunks
        """
        try:
            # Convert messages to OpenAI format
            openrouter_messages = self._convert_messages(messages, system_prompt)

            # Get tool schemas
            tool_schemas = tools if tools else self.get_available_tools()

            # Stream completion
            stream_params = {
                "model": self.model,
                "messages": openrouter_messages,
                "stream": True
            }

            # Add tools if provided
            if tool_schemas:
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
                content=f"Error during OpenRouter chat: {str(e)}",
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
        """Convert Message objects to OpenRouter (OpenAI) format."""
        openrouter_messages = []

        # Add system prompt if provided
        if system_prompt:
            openrouter_messages.append({
                "role": "system",
                "content": system_prompt
            })

        # Convert messages
        for msg in messages:
            openrouter_msg = {
                "role": msg.role.value,
                "content": msg.content
            }

            if msg.tool_calls:
                openrouter_msg["tool_calls"] = [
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
                openrouter_msg["tool_call_id"] = msg.tool_call_id

            openrouter_messages.append(openrouter_msg)

        return openrouter_messages

    async def cleanup(self):
        """Cleanup resources."""
        await self.client.close()

    @staticmethod
    def get_popular_models() -> Dict[str, str]:
        """
        Get popular OpenRouter models.

        Returns:
            Dictionary mapping model categories to model IDs
        """
        return {
            # Anthropic Claude models
            "claude-3.5-sonnet": "anthropic/claude-3.5-sonnet",
            "claude-3-opus": "anthropic/claude-3-opus",
            "claude-3-haiku": "anthropic/claude-3-haiku",

            # OpenAI models
            "gpt-4-turbo": "openai/gpt-4-turbo",
            "gpt-4": "openai/gpt-4",
            "gpt-3.5-turbo": "openai/gpt-3.5-turbo",

            # Google models
            "gemini-pro": "google/gemini-pro",
            "gemini-pro-vision": "google/gemini-pro-vision",

            # Meta models
            "llama-3.1-70b": "meta-llama/llama-3.1-70b-instruct",
            "llama-3.1-8b": "meta-llama/llama-3.1-8b-instruct",

            # Mistral models
            "mistral-large": "mistralai/mistral-large",
            "mixtral-8x7b": "mistralai/mixtral-8x7b-instruct",

            # Others
            "qwen-2.5-72b": "qwen/qwen-2.5-72b-instruct",
            "deepseek-chat": "deepseek/deepseek-chat",
        }

    @staticmethod
    async def get_model_info(api_key: str, model_id: str) -> Optional[Dict[str, Any]]:
        """
        Get information about a specific model.

        Args:
            api_key: OpenRouter API key
            model_id: Model identifier

        Returns:
            Model information or None if not found
        """
        try:
            import httpx

            async with httpx.AsyncClient() as client:
                response = await client.get(
                    "https://openrouter.ai/api/v1/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=5.0
                )

                if response.status_code == 200:
                    data = response.json()
                    models = data.get("data", [])
                    for model in models:
                        if model.get("id") == model_id:
                            return model

        except Exception as e:
            print(f"Error fetching model info: {e}")

        return None
