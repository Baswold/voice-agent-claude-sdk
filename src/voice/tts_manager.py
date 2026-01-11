"""Text-to-speech manager for real-time audio synthesis."""

import asyncio
from typing import AsyncIterator, Literal, Optional, Callable
import io
import queue
import threading
import numpy as np


class TTSManager:
    """
    Manages streaming text-to-speech synthesis.

    Supports multiple TTS providers:
    - ElevenLabs: Premium quality with low-latency streaming
    - OpenAI TTS: Good quality cloud-based TTS
    """

    def __init__(
        self,
        provider: Literal["elevenlabs", "openai"] = "elevenlabs",
        api_key: Optional[str] = None,
        sample_rate: int = 16000,
        voice: Optional[str] = None,
        enable_streaming: bool = True,
        buffer_size: int = 1024
    ):
        """
        Initialize TTS Manager.

        Args:
            provider: TTS provider to use
            api_key: API key for the provider
            sample_rate: Audio output sample rate
            voice: Voice ID/name (provider-specific)
            enable_streaming: Enable true streaming playback (lower latency)
            buffer_size: Audio buffer size for streaming
        """
        self.provider = provider
        self.api_key = api_key
        self.sample_rate = sample_rate
        self.voice = voice
        self.enable_streaming = enable_streaming
        self.buffer_size = buffer_size
        self.is_speaking = False

        # Streaming playback state
        self.audio_queue = queue.Queue()
        self.playback_stream = None
        self.stop_playback = threading.Event()

        # Initialize provider
        if provider == "elevenlabs":
            if not api_key:
                raise ValueError("ElevenLabs API key required")
            self._init_elevenlabs()
        elif provider == "openai":
            if not api_key:
                raise ValueError("OpenAI API key required")
            self._init_openai()

    def _init_elevenlabs(self):
        """Initialize ElevenLabs client."""
        try:
            from elevenlabs.client import AsyncElevenLabs

            self.elevenlabs_client = AsyncElevenLabs(api_key=self.api_key)

            # Default voice if not specified
            if not self.voice:
                self.voice = "21m00Tcm4TlvDq8ikWAM"  # Rachel voice

        except ImportError:
            raise ImportError(
                "ElevenLabs SDK required. Install with: pip install elevenlabs"
            )

    def _init_openai(self):
        """Initialize OpenAI TTS client."""
        try:
            from openai import AsyncOpenAI

            self.openai_client = AsyncOpenAI(api_key=self.api_key)

            # Default voice if not specified
            if not self.voice:
                self.voice = "alloy"

        except ImportError:
            raise ImportError(
                "OpenAI SDK required. Install with: pip install openai"
            )

    async def speak(self, text: str) -> None:
        """
        Speak text aloud (blocking until complete).

        Uses streaming playback if enabled for lower latency.

        Args:
            text: Text to speak
        """
        if not text or len(text.strip()) == 0:
            return

        self.is_speaking = True

        try:
            if self.enable_streaming:
                # Use streaming playback for lower latency
                if self.provider == "elevenlabs":
                    await self._speak_elevenlabs_streaming(text)
                elif self.provider == "openai":
                    await self._speak_openai_streaming(text)
            else:
                # Use traditional buffered playback
                if self.provider == "elevenlabs":
                    await self._speak_elevenlabs(text)
                elif self.provider == "openai":
                    await self._speak_openai(text)
        finally:
            self.is_speaking = False

    async def speak_stream(self, text_stream: AsyncIterator[str]) -> None:
        """
        Speak text from an async stream.

        Args:
            text_stream: Async iterator of text chunks
        """
        self.is_speaking = True

        try:
            if self.provider == "elevenlabs":
                await self._speak_stream_elevenlabs(text_stream)
            elif self.provider == "openai":
                await self._speak_stream_openai(text_stream)
        finally:
            self.is_speaking = False

    async def _speak_elevenlabs(self, text: str) -> None:
        """Speak using ElevenLabs."""
        try:
            import sounddevice as sd
            import numpy as np

            # Generate audio
            audio_stream = self.elevenlabs_client.text_to_speech.convert(
                text=text,
                voice_id=self.voice,
                model_id="eleven_turbo_v2",  # Fast model for low latency
                output_format="pcm_16000" if self.sample_rate == 16000 else "pcm_22050"
            )

            # Collect audio chunks
            audio_data = b""
            async for chunk in audio_stream:
                audio_data += chunk

            # Convert to numpy array
            audio_array = np.frombuffer(audio_data, dtype=np.int16)

            # Play audio
            sd.play(audio_array, self.sample_rate)
            sd.wait()

        except ImportError:
            raise ImportError("sounddevice required. Install with: pip install sounddevice")

    async def _speak_openai(self, text: str) -> None:
        """Speak using OpenAI TTS."""
        try:
            import sounddevice as sd
            import numpy as np

            # Generate audio
            response = await self.openai_client.audio.speech.create(
                model="tts-1",
                voice=self.voice,
                input=text,
                response_format="pcm"
            )

            # Stream audio
            audio_data = b""
            async for chunk in response.iter_bytes():
                audio_data += chunk

            # Convert to numpy array
            audio_array = np.frombuffer(audio_data, dtype=np.int16)

            # Play audio
            sd.play(audio_array, 24000)  # OpenAI uses 24kHz
            sd.wait()

        except ImportError:
            raise ImportError("sounddevice required. Install with: pip install sounddevice")

    async def _speak_elevenlabs_streaming(self, text: str) -> None:
        """
        Speak using ElevenLabs with true streaming playback.

        Audio chunks are played as soon as they arrive for minimal latency.
        """
        try:
            import sounddevice as sd

            # Clear any previous audio data
            while not self.audio_queue.empty():
                try:
                    self.audio_queue.get_nowait()
                except queue.Empty:
                    break

            self.stop_playback.clear()

            # Start audio playback stream
            playback_complete = threading.Event()

            def audio_callback(outdata, frames, time_info, status):
                """Callback for sounddevice OutputStream."""
                if status:
                    print(f"Playback status: {status}")

                try:
                    # Get audio chunk from queue
                    chunk = self.audio_queue.get(timeout=0.1)

                    if chunk is None:  # Sentinel value
                        playback_complete.set()
                        raise sd.CallbackStop()

                    # Ensure chunk is correct size
                    if len(chunk) < len(outdata):
                        outdata[:len(chunk)] = chunk.reshape(-1, 1)
                        outdata[len(chunk):] = 0
                    else:
                        outdata[:] = chunk[:len(outdata)].reshape(-1, 1)

                except queue.Empty:
                    # No audio available, output silence
                    outdata[:] = 0

            # Create output stream
            stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype=np.int16,
                callback=audio_callback,
                blocksize=self.buffer_size
            )

            stream.start()

            try:
                # Generate and queue audio chunks
                audio_stream = self.elevenlabs_client.text_to_speech.convert(
                    text=text,
                    voice_id=self.voice,
                    model_id="eleven_turbo_v2",
                    output_format="pcm_16000" if self.sample_rate == 16000 else "pcm_22050"
                )

                async for chunk in audio_stream:
                    if self.stop_playback.is_set():
                        break

                    # Convert chunk to numpy array and queue it
                    audio_array = np.frombuffer(chunk, dtype=np.int16)
                    self.audio_queue.put(audio_array)

                # Signal end of stream
                self.audio_queue.put(None)

                # Wait for playback to complete
                await asyncio.get_event_loop().run_in_executor(
                    None, playback_complete.wait
                )

            finally:
                stream.stop()
                stream.close()

        except ImportError:
            raise ImportError("sounddevice required. Install with: pip install sounddevice")

    async def _speak_openai_streaming(self, text: str) -> None:
        """
        Speak using OpenAI TTS with true streaming playback.

        Audio chunks are played as soon as they arrive for minimal latency.
        """
        try:
            import sounddevice as sd

            # Clear any previous audio data
            while not self.audio_queue.empty():
                try:
                    self.audio_queue.get_nowait()
                except queue.Empty:
                    break

            self.stop_playback.clear()

            # Start audio playback stream
            playback_complete = threading.Event()

            def audio_callback(outdata, frames, time_info, status):
                """Callback for sounddevice OutputStream."""
                if status:
                    print(f"Playback status: {status}")

                try:
                    # Get audio chunk from queue
                    chunk = self.audio_queue.get(timeout=0.1)

                    if chunk is None:  # Sentinel value
                        playback_complete.set()
                        raise sd.CallbackStop()

                    # Ensure chunk is correct size
                    if len(chunk) < len(outdata):
                        outdata[:len(chunk)] = chunk.reshape(-1, 1)
                        outdata[len(chunk):] = 0
                    else:
                        outdata[:] = chunk[:len(outdata)].reshape(-1, 1)

                except queue.Empty:
                    # No audio available, output silence
                    outdata[:] = 0

            # OpenAI uses 24kHz
            openai_sample_rate = 24000

            # Create output stream
            stream = sd.OutputStream(
                samplerate=openai_sample_rate,
                channels=1,
                dtype=np.int16,
                callback=audio_callback,
                blocksize=self.buffer_size
            )

            stream.start()

            try:
                # Generate audio
                response = await self.openai_client.audio.speech.create(
                    model="tts-1",
                    voice=self.voice,
                    input=text,
                    response_format="pcm"
                )

                # Queue audio chunks as they arrive
                async for chunk in response.iter_bytes():
                    if self.stop_playback.is_set():
                        break

                    # Convert chunk to numpy array and queue it
                    audio_array = np.frombuffer(chunk, dtype=np.int16)
                    self.audio_queue.put(audio_array)

                # Signal end of stream
                self.audio_queue.put(None)

                # Wait for playback to complete
                await asyncio.get_event_loop().run_in_executor(
                    None, playback_complete.wait
                )

            finally:
                stream.stop()
                stream.close()

        except ImportError:
            raise ImportError("sounddevice required. Install with: pip install sounddevice")

    async def _speak_stream_elevenlabs(self, text_stream: AsyncIterator[str]) -> None:
        """
        Speak from streaming text using ElevenLabs.

        Collects text chunks into sentences before synthesis for better quality.
        """
        try:
            import sounddevice as sd
            import numpy as np

            sentence_buffer = ""
            sentence_endings = {'.', '!', '?', '\n'}

            async for text_chunk in text_stream:
                sentence_buffer += text_chunk

                # Check if we have complete sentences
                if any(end in text_chunk for end in sentence_endings):
                    # Split into sentences
                    sentences = []
                    current = ""

                    for char in sentence_buffer:
                        current += char
                        if char in sentence_endings:
                            sentences.append(current.strip())
                            current = ""

                    # Keep incomplete sentence in buffer
                    sentence_buffer = current

                    # Speak complete sentences
                    for sentence in sentences:
                        if sentence:
                            await self._speak_elevenlabs(sentence)

            # Speak remaining text
            if sentence_buffer.strip():
                await self._speak_elevenlabs(sentence_buffer.strip())

        except Exception as e:
            print(f"Error in TTS streaming: {e}")

    async def _speak_stream_openai(self, text_stream: AsyncIterator[str]) -> None:
        """Speak from streaming text using OpenAI TTS."""
        # Similar to ElevenLabs streaming
        await self._speak_stream_elevenlabs(text_stream)

    async def stop(self) -> None:
        """Stop current speech."""
        try:
            import sounddevice as sd

            # Signal streaming playback to stop
            self.stop_playback.set()

            # Clear audio queue
            while not self.audio_queue.empty():
                try:
                    self.audio_queue.get_nowait()
                except queue.Empty:
                    break

            # Stop sounddevice playback
            sd.stop()
            self.is_speaking = False

        except ImportError:
            pass

    async def cleanup(self) -> None:
        """Cleanup resources."""
        await self.stop()
