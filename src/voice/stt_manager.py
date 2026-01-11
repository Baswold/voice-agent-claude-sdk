"""Speech-to-text manager for real-time audio transcription."""

import asyncio
from typing import AsyncIterator, Tuple, Optional, Literal
from dataclasses import dataclass
import numpy as np


@dataclass
class Transcript:
    """Transcription result."""
    text: str
    is_final: bool
    confidence: float = 1.0


class STTManager:
    """
    Manages streaming speech-to-text transcription.

    Supports multiple STT providers:
    - Deepgram: Best real-time performance via WebSocket
    - ElevenLabs: Scribe v2 model - high quality streaming STT
    - Faster-Whisper: Local/offline transcription
    - OpenAI Whisper API: Cloud-based transcription
    """

    def __init__(
        self,
        provider: Literal["deepgram", "elevenlabs", "faster-whisper", "openai"] = "deepgram",
        api_key: Optional[str] = None,
        sample_rate: int = 16000,
        channels: int = 1
    ):
        """
        Initialize STT Manager.

        Args:
            provider: STT provider to use
            api_key: API key for cloud providers
            sample_rate: Audio sample rate in Hz
            channels: Number of audio channels
        """
        self.provider = provider
        self.api_key = api_key
        self.sample_rate = sample_rate
        self.channels = channels
        self.is_running = False
        self.audio_queue = asyncio.Queue()

        # Initialize provider-specific clients
        if provider == "deepgram":
            if not api_key:
                raise ValueError("Deepgram API key required")
            self._init_deepgram()
        elif provider == "elevenlabs":
            if not api_key:
                raise ValueError("ElevenLabs API key required")
            self._init_elevenlabs()
        elif provider == "faster-whisper":
            self._init_faster_whisper()
        elif provider == "openai":
            if not api_key:
                raise ValueError("OpenAI API key required")
            self._init_openai()

    def _init_deepgram(self):
        """Initialize Deepgram client."""
        try:
            from deepgram import DeepgramClient, DeepgramClientOptions
            from deepgram.clients.live.v1 import LiveOptions

            config = DeepgramClientOptions(api_key=self.api_key)
            self.deepgram_client = DeepgramClient(api_key=self.api_key, config=config)

            self.live_options = LiveOptions(
                model="nova-2",
                language="en-US",
                smart_format=True,
                interim_results=True,
                utterance_end_ms="1000",
                vad_events=True,
                encoding="linear16",
                sample_rate=self.sample_rate,
                channels=self.channels
            )

        except ImportError:
            raise ImportError(
                "Deepgram SDK required. Install with: pip install deepgram-sdk"
            )

    def _init_elevenlabs(self):
        """Initialize ElevenLabs Scribe v2 client."""
        try:
            from elevenlabs.client import AsyncElevenLabs

            self.elevenlabs_client = AsyncElevenLabs(api_key=self.api_key)

        except ImportError:
            raise ImportError(
                "ElevenLabs SDK required. Install with: pip install elevenlabs"
            )

    def _init_faster_whisper(self):
        """Initialize Faster-Whisper for local transcription."""
        try:
            from faster_whisper import WhisperModel

            # Use base.en model for speed (optimized for Raspberry Pi)
            self.whisper_model = WhisperModel(
                "base.en",
                device="cpu",
                compute_type="int8"  # Quantized for efficiency
            )

        except ImportError:
            raise ImportError(
                "Faster-Whisper required. Install with: pip install faster-whisper"
            )

    def _init_openai(self):
        """Initialize OpenAI Whisper API client."""
        try:
            from openai import AsyncOpenAI

            self.openai_client = AsyncOpenAI(api_key=self.api_key)

        except ImportError:
            raise ImportError(
                "OpenAI SDK required. Install with: pip install openai"
            )

    async def stream_transcription(self) -> AsyncIterator[Transcript]:
        """
        Stream real-time transcriptions from microphone.

        Yields:
            Transcript objects with text, is_final flag, and confidence
        """
        if self.provider == "deepgram":
            async for transcript in self._stream_deepgram():
                yield transcript
        elif self.provider == "elevenlabs":
            async for transcript in self._stream_elevenlabs():
                yield transcript
        elif self.provider == "faster-whisper":
            async for transcript in self._stream_faster_whisper():
                yield transcript
        elif self.provider == "openai":
            async for transcript in self._stream_openai():
                yield transcript

    async def _stream_deepgram(self) -> AsyncIterator[Transcript]:
        """Stream transcription using Deepgram WebSocket."""
        try:
            import sounddevice as sd

            # Start Deepgram connection
            dg_connection = self.deepgram_client.listen.websocket.v("1")

            # Event handlers
            transcript_queue = asyncio.Queue()

            def on_message(self, result, **kwargs):
                try:
                    sentence = result.channel.alternatives[0].transcript

                    if len(sentence.strip()) > 0:
                        is_final = result.is_final
                        confidence = result.channel.alternatives[0].confidence

                        transcript = Transcript(
                            text=sentence,
                            is_final=is_final,
                            confidence=confidence
                        )

                        asyncio.create_task(transcript_queue.put(transcript))

                except Exception as e:
                    print(f"Error in Deepgram message handler: {e}")

            def on_error(self, error, **kwargs):
                print(f"Deepgram error: {error}")

            # Register event handlers
            dg_connection.on("results", on_message)
            dg_connection.on("error", on_error)

            # Start connection
            if not await dg_connection.start(self.live_options):
                raise RuntimeError("Failed to start Deepgram connection")

            self.is_running = True

            # Start microphone capture in background
            async def capture_audio():
                """Capture audio and send to Deepgram."""
                with sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=self.channels,
                    dtype='int16'
                ) as stream:
                    while self.is_running:
                        data, overflowed = stream.read(4096)
                        if not overflowed:
                            dg_connection.send(data.tobytes())
                        await asyncio.sleep(0.01)

            # Start capture task
            capture_task = asyncio.create_task(capture_audio())

            try:
                # Stream transcripts
                while self.is_running:
                    transcript = await asyncio.wait_for(transcript_queue.get(), timeout=0.1)
                    yield transcript

            finally:
                # Cleanup
                self.is_running = False
                capture_task.cancel()
                await dg_connection.finish()

        except ImportError:
            raise ImportError("sounddevice required. Install with: pip install sounddevice")

    async def _stream_elevenlabs(self) -> AsyncIterator[Transcript]:
        """Stream transcription using ElevenLabs Scribe v2."""
        try:
            import sounddevice as sd

            # Start ElevenLabs Scribe v2 WebSocket connection
            transcript_queue = asyncio.Queue()
            self.is_running = True

            # Note: ElevenLabs Scribe v2 API
            # This is a placeholder implementation - adjust based on actual SDK
            async def transcribe_stream():
                """Transcribe audio stream with Scribe v2."""
                try:
                    # Create transcription stream
                    # The ElevenLabs SDK may have a different API structure
                    # This is an example implementation
                    async with self.elevenlabs_client.speech_to_text.stream(
                        model="scribe-v2",
                        language="en"
                    ) as stream:
                        with sd.InputStream(
                            samplerate=self.sample_rate,
                            channels=self.channels,
                            dtype='int16'
                        ) as audio_stream:
                            while self.is_running:
                                data, overflowed = audio_stream.read(4096)
                                if not overflowed:
                                    # Send audio to ElevenLabs
                                    await stream.send_audio(data.tobytes())

                                    # Check for transcription results
                                    if stream.has_result():
                                        result = await stream.get_result()
                                        if result and result.text:
                                            transcript = Transcript(
                                                text=result.text,
                                                is_final=result.is_final if hasattr(result, 'is_final') else True,
                                                confidence=result.confidence if hasattr(result, 'confidence') else 1.0
                                            )
                                            await transcript_queue.put(transcript)

                                await asyncio.sleep(0.01)

                except Exception as e:
                    print(f"Error in ElevenLabs STT: {e}")

            # Start transcription task
            transcribe_task = asyncio.create_task(transcribe_stream())

            try:
                # Stream transcripts
                while self.is_running:
                    try:
                        transcript = await asyncio.wait_for(transcript_queue.get(), timeout=0.1)
                        yield transcript
                    except asyncio.TimeoutError:
                        continue

            finally:
                self.is_running = False
                transcribe_task.cancel()

        except ImportError:
            raise ImportError(
                "sounddevice and elevenlabs required. "
                "Install with: pip install sounddevice elevenlabs"
            )
        except Exception as e:
            # Fallback: If ElevenLabs STT API is different than expected
            print(f"ElevenLabs Scribe v2 API error: {e}")
            print("Note: ElevenLabs Scribe v2 may require different API calls.")
            print("Please check the official ElevenLabs SDK documentation for the correct API.")
            raise

    async def _stream_faster_whisper(self) -> AsyncIterator[Transcript]:
        """Stream transcription using local Faster-Whisper."""
        try:
            import sounddevice as sd
            from collections import deque

            # Buffer for audio chunks
            audio_buffer = deque(maxlen=100)  # ~3 seconds at 30 chunks/sec
            silence_threshold = 0.01
            silence_duration = 1.0  # seconds
            silence_chunks = int(silence_duration * 30)

            self.is_running = True

            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype='float32'
            ) as stream:
                consecutive_silence = 0

                while self.is_running:
                    data, overflowed = stream.read(int(self.sample_rate / 30))  # ~33ms chunks

                    if not overflowed:
                        audio_buffer.append(data.flatten())

                        # Check for silence (simple energy-based VAD)
                        energy = np.sqrt(np.mean(data ** 2))

                        if energy < silence_threshold:
                            consecutive_silence += 1
                        else:
                            consecutive_silence = 0

                        # If silence detected and we have audio, transcribe
                        if consecutive_silence >= silence_chunks and len(audio_buffer) > 10:
                            # Concatenate buffer
                            audio_array = np.concatenate(list(audio_buffer))

                            # Transcribe
                            segments, info = self.whisper_model.transcribe(
                                audio_array,
                                language="en",
                                vad_filter=True
                            )

                            # Collect all segments
                            full_text = " ".join([seg.text for seg in segments])

                            if full_text.strip():
                                yield Transcript(
                                    text=full_text.strip(),
                                    is_final=True,
                                    confidence=1.0  # Whisper doesn't provide confidence
                                )

                            # Clear buffer
                            audio_buffer.clear()
                            consecutive_silence = 0

                    await asyncio.sleep(0.001)

        except ImportError:
            raise ImportError("sounddevice required. Install with: pip install sounddevice")

    async def _stream_openai(self) -> AsyncIterator[Transcript]:
        """Stream transcription using OpenAI Whisper API."""
        # OpenAI Whisper API doesn't support true streaming, so we use chunk-based approach
        # Similar to Faster-Whisper implementation but uploads to API
        raise NotImplementedError("OpenAI Whisper API streaming not yet implemented")

    async def stop(self):
        """Stop transcription."""
        self.is_running = False

    async def cleanup(self):
        """Cleanup resources."""
        await self.stop()
        if hasattr(self, 'deepgram_client'):
            # Cleanup Deepgram connection if needed
            pass
