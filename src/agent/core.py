"""Core voice agent orchestration."""

import asyncio
from typing import Optional, List, Dict, Any
from dataclasses import dataclass
from ..providers.base import BaseProvider, Message, MessageRole
from ..voice.stt_manager import STTManager, Transcript
from ..voice.tts_manager import TTSManager


@dataclass
class InterruptionContext:
    """Stores context from an interrupted response."""
    partial_text: str
    user_query: str
    timestamp: float
    tool_calls: List[Any]
    was_speaking: bool


class VoiceAgent:
    """
    Main voice agent orchestration.

    Coordinates the full voice interaction loop:
    Microphone → STT → LLM + Tools → TTS → Speaker
    """

    def __init__(
        self,
        provider: BaseProvider,
        stt_manager: STTManager,
        tts_manager: TTSManager,
        system_prompt: Optional[str] = None,
        interruption_enabled: bool = True,
        save_partial_responses: bool = True
    ):
        """
        Initialize Voice Agent.

        Args:
            provider: LLM provider (Claude, OpenAI, etc.)
            stt_manager: Speech-to-text manager
            tts_manager: Text-to-speech manager
            system_prompt: System prompt for agent behavior
            interruption_enabled: Allow user to interrupt agent
            save_partial_responses: Save partial responses when interrupted
        """
        self.provider = provider
        self.stt = stt_manager
        self.tts = tts_manager
        self.system_prompt = system_prompt
        self.interruption_enabled = interruption_enabled
        self.save_partial_responses = save_partial_responses

        self.conversation_history: List[Message] = []
        self.is_running = False
        self.should_exit = False
        self.current_response_task = None

        # Interruption tracking
        self.interruption_context: Optional[InterruptionContext] = None
        self.last_interrupted_response = ""

    async def start(self) -> None:
        """Start the voice agent loop."""
        print("🎤 Voice Agent starting...")
        print("Speak naturally. Say 'quit' or 'goodbye' to exit.\n")

        self.is_running = True
        self.should_exit = False

        # Speak greeting
        await self.tts.speak("Hello! I'm your voice assistant. How can I help you today?")

        try:
            # Main listening loop
            await self._listen_loop()

        except KeyboardInterrupt:
            print("\n\n⌨️  Keyboard interrupt detected")

        except Exception as e:
            print(f"\n\n❌ Error: {e}")
            import traceback
            traceback.print_exc()

        finally:
            await self.cleanup()

    async def _listen_loop(self) -> None:
        """Main listening loop - processes user speech."""
        print("Listening...")

        async for transcript in self.stt.stream_transcription():
            if not self.is_running:
                break

            # Only process final transcripts
            if transcript.is_final and transcript.text.strip():
                user_text = transcript.text.strip()
                print(f"\n🗣️  You: {user_text}")

                # Check if user wants to resume interrupted response
                if self._is_resume_request(user_text):
                    if self.interruption_context:
                        print("   (resuming previous response)")
                        await self._resume_interrupted_response()
                        continue
                    else:
                        print("   (nothing to resume)")

                # Interrupt current response if enabled
                if self.interruption_enabled and self.tts.is_speaking:
                    print("   (interrupting current response)")
                    await self._handle_interruption()

                # Process user input
                await self._process_user_input(user_text)

                # Check if we should exit
                if self.should_exit:
                    break

                print("\nListening...")

    async def _process_user_input(self, user_text: str) -> None:
        """
        Process user utterance with LLM.

        Args:
            user_text: Transcribed user speech
        """
        # Clear previous interruption context on new query
        self.interruption_context = None

        # Add user message to history
        user_message = Message(
            role=MessageRole.USER,
            content=user_text
        )
        self.conversation_history.append(user_message)

        # Get response from provider
        full_response_text = ""
        response_chunks = []
        tool_calls_made = []
        was_interrupted = False

        try:
            print("🤖 Assistant: ", end="", flush=True)

            async for response in self.provider.stream_chat(
                messages=self.conversation_history,
                system_prompt=self.system_prompt
            ):
                # Handle tool calls
                if response.tool_calls:
                    for tool_call in response.tool_calls:
                        tool_calls_made.append(tool_call)

                        # Check for quit tool
                        if "quit" in tool_call.name.lower():
                            print(f"\n   [Calling tool: {tool_call.name}]")
                            result = await self.provider.execute_tool(tool_call)

                            if result and "message" in result:
                                farewell = result["message"]
                                print(f"{farewell}")
                                await self.tts.speak(farewell)

                            self.should_exit = True
                            return

                        # Execute other tools
                        print(f"\n   [Calling tool: {tool_call.name}]")
                        result = await self.provider.execute_tool(tool_call)
                        print(f"   [Result: {result}]")

                # Handle content
                if response.content:
                    content = response.content
                    response_chunks.append(content)
                    full_response_text += content
                    print(content, end="", flush=True)

                # If final response, speak it
                if response.is_final:
                    break

            print()  # Newline after response

            # Add assistant response to history
            if full_response_text or tool_calls_made:
                assistant_message = Message(
                    role=MessageRole.ASSISTANT,
                    content=full_response_text,
                    tool_calls=tool_calls_made if tool_calls_made else None
                )
                self.conversation_history.append(assistant_message)

            # Speak the response
            if full_response_text.strip():
                await self.tts.speak(full_response_text.strip())

        except asyncio.CancelledError:
            was_interrupted = True
            print("\n   [Response interrupted]")

            # Save interruption context if enabled
            if self.save_partial_responses and full_response_text:
                import time
                self.interruption_context = InterruptionContext(
                    partial_text=full_response_text,
                    user_query=user_text,
                    timestamp=time.time(),
                    tool_calls=tool_calls_made,
                    was_speaking=self.tts.is_speaking
                )
                self.last_interrupted_response = full_response_text
                print(f"   [Saved {len(full_response_text)} chars for resume]")

        except Exception as e:
            error_msg = f"I encountered an error: {str(e)}"
            print(f"\n❌ {error_msg}")
            await self.tts.speak(error_msg)

    async def _handle_interruption(self) -> None:
        """
        Handle interruption of current response.

        Stops TTS playback and cancels the response task.
        Interruption context is saved in _process_user_input when CancelledError occurs.
        """
        await self.tts.stop()
        if self.current_response_task:
            self.current_response_task.cancel()

    def _is_resume_request(self, user_text: str) -> bool:
        """
        Check if user is requesting to resume interrupted response.

        Args:
            user_text: User utterance

        Returns:
            True if this is a resume request
        """
        resume_phrases = [
            "continue",
            "go on",
            "keep going",
            "finish that",
            "resume",
            "carry on",
            "what were you saying",
            "you were saying"
        ]

        user_lower = user_text.lower().strip()
        return any(phrase in user_lower for phrase in resume_phrases)

    async def _resume_interrupted_response(self) -> None:
        """
        Resume a previously interrupted response.

        Speaks the partial response that was saved during interruption.
        """
        if not self.interruption_context:
            return

        context = self.interruption_context
        partial_text = context.partial_text

        # Speak the partial response
        if partial_text.strip():
            print(f"🤖 Assistant (resuming): {partial_text}")
            await self.tts.speak(partial_text.strip())

        # Clear the interruption context after resume
        self.interruption_context = None

    async def cleanup(self) -> None:
        """Cleanup resources."""
        print("\n\n👋 Shutting down voice agent...")

        self.is_running = False

        # Stop voice components
        await self.stt.stop()
        await self.tts.stop()

        # Cleanup provider
        await self.provider.cleanup()

        # Cleanup voice managers
        await self.stt.cleanup()
        await self.tts.cleanup()

        print("Goodbye!")
