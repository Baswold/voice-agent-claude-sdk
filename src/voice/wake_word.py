"""Wake word detection for always-on voice agent activation."""

import asyncio
import sounddevice as sd
import numpy as np
from typing import Callable, Optional, Awaitable
from pathlib import Path


class WakeWordDetector:
    """
    Wake word detection using OpenWakeWord.

    Detects custom wake words like "Hey Claude" for hands-free activation.

    Features:
    - Low power consumption for always-on operation
    - Custom wake word support
    - Configurable confidence threshold
    - False positive rejection
    - <200ms detection latency
    """

    def __init__(
        self,
        wake_word: str = "hey_claude",
        threshold: float = 0.5,
        sample_rate: int = 16000,
        chunk_size: int = 1280,  # 80ms at 16kHz
        inference_framework: str = "onnx"
    ):
        """
        Initialize wake word detector.

        Args:
            wake_word: Wake word model name (e.g., "hey_claude", "alexa", "custom_model")
            threshold: Detection confidence threshold (0.0-1.0)
            sample_rate: Audio sample rate (must be 16000 for OpenWakeWord)
            chunk_size: Audio chunk size in samples
            inference_framework: 'onnx' or 'tflite' (onnx recommended for speed)
        """
        if sample_rate != 16000:
            raise ValueError("OpenWakeWord requires 16000 Hz sample rate")

        self.wake_word = wake_word
        self.threshold = threshold
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.inference_framework = inference_framework

        self.is_running = False
        self.model = None

        # Initialize model
        self._init_model()

        # Statistics
        self.total_detections = 0
        self.false_positives = 0

    def _init_model(self):
        """Initialize OpenWakeWord model."""
        try:
            from openwakeword.model import Model

            # Initialize model with specified wake word
            self.model = Model(
                wakeword_models=[self.wake_word],
                inference_framework=self.inference_framework
            )

        except ImportError:
            raise ImportError(
                "OpenWakeWord not installed. "
                "Install with: pip install openwakeword onnxruntime"
            )
        except Exception as e:
            # If specific wake word model not found, provide helpful error
            raise RuntimeError(
                f"Failed to load wake word model '{self.wake_word}'. "
                f"Error: {e}\n\n"
                f"To use custom wake words:\n"
                f"1. Download or train custom model\n"
                f"2. Place .onnx or .tflite file in openwakeword models directory\n"
                f"3. Or use built-in models: 'alexa', 'hey_mycroft', etc."
            )

    async def listen_for_wake_word(
        self,
        on_detection: Callable[[], Awaitable[None]],
        on_false_positive: Optional[Callable[[], Awaitable[None]]] = None
    ):
        """
        Listen continuously for wake word.

        Args:
            on_detection: Async callback when wake word detected
            on_false_positive: Optional callback for false positive (confidence near threshold)
        """
        self.is_running = True

        # Detection state
        last_detection_time = 0
        cooldown_period = 2.0  # Seconds to wait between detections

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype='int16',
                blocksize=self.chunk_size
            ) as stream:

                while self.is_running:
                    # Read audio chunk
                    audio_data, overflowed = stream.read(self.chunk_size)

                    if overflowed:
                        continue

                    # Convert to format expected by model
                    audio_float = audio_data.astype(np.float32) / 32768.0

                    # Run prediction
                    prediction = self.model.predict(audio_float)

                    # Check if wake word detected
                    if self.wake_word in prediction:
                        confidence = prediction[self.wake_word]

                        if confidence >= self.threshold:
                            # Check cooldown to prevent double triggers
                            import time
                            current_time = time.time()

                            if current_time - last_detection_time > cooldown_period:
                                self.total_detections += 1
                                last_detection_time = current_time

                                # Trigger callback
                                await on_detection()

                        elif on_false_positive and confidence >= (self.threshold * 0.8):
                            # Near-threshold detection (potential false positive)
                            await on_false_positive()

                    # Small delay to prevent CPU spinning
                    await asyncio.sleep(0.001)

        except asyncio.CancelledError:
            # Graceful shutdown
            self.is_running = False
        except Exception as e:
            print(f"Error in wake word detection: {e}")
            self.is_running = False

    async def listen_with_feedback(
        self,
        on_detection: Callable[[float], Awaitable[None]],
        continuous_feedback: bool = False
    ):
        """
        Listen for wake word with confidence score feedback.

        Args:
            on_detection: Async callback with confidence score
            continuous_feedback: If True, callback receives all confidence scores
        """
        self.is_running = True

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype='int16',
                blocksize=self.chunk_size
            ) as stream:

                while self.is_running:
                    audio_data, overflowed = stream.read(self.chunk_size)

                    if overflowed:
                        continue

                    audio_float = audio_data.astype(np.float32) / 32768.0
                    prediction = self.model.predict(audio_float)

                    if self.wake_word in prediction:
                        confidence = prediction[self.wake_word]

                        if continuous_feedback or confidence >= self.threshold:
                            await on_detection(confidence)

                    await asyncio.sleep(0.001)

        except asyncio.CancelledError:
            self.is_running = False

    def stop(self):
        """Stop wake word detection."""
        self.is_running = False

    def get_stats(self) -> dict:
        """
        Get wake word detection statistics.

        Returns:
            Dictionary of statistics
        """
        return {
            "wake_word": self.wake_word,
            "threshold": self.threshold,
            "total_detections": self.total_detections,
            "false_positives": self.false_positives,
            "is_running": self.is_running
        }

    def set_threshold(self, threshold: float):
        """
        Adjust detection threshold.

        Args:
            threshold: New threshold (0.0-1.0)
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Threshold must be between 0.0 and 1.0")
        self.threshold = threshold


class MultiWakeWordDetector:
    """
    Detector for multiple wake words.

    Useful for supporting different wake phrases like "Hey Claude" and "Claude".
    """

    def __init__(
        self,
        wake_words: list[str],
        thresholds: Optional[dict[str, float]] = None,
        sample_rate: int = 16000
    ):
        """
        Initialize multi wake word detector.

        Args:
            wake_words: List of wake word model names
            thresholds: Optional dict of wake_word -> threshold mappings
            sample_rate: Audio sample rate
        """
        self.wake_words = wake_words
        self.thresholds = thresholds or {word: 0.5 for word in wake_words}
        self.sample_rate = sample_rate

        self.is_running = False

        # Initialize model with all wake words
        from openwakeword.model import Model
        self.model = Model(wakeword_models=wake_words)

    async def listen_for_any_wake_word(
        self,
        on_detection: Callable[[str, float], Awaitable[None]]
    ):
        """
        Listen for any of the configured wake words.

        Args:
            on_detection: Callback with (wake_word, confidence) when detected
        """
        self.is_running = True

        chunk_size = 1280  # 80ms at 16kHz
        cooldown_period = 2.0
        last_detection_time = 0

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype='int16',
                blocksize=chunk_size
            ) as stream:

                while self.is_running:
                    audio_data, overflowed = stream.read(chunk_size)

                    if overflowed:
                        continue

                    audio_float = audio_data.astype(np.float32) / 32768.0
                    predictions = self.model.predict(audio_float)

                    # Check all wake words
                    for wake_word in self.wake_words:
                        if wake_word in predictions:
                            confidence = predictions[wake_word]
                            threshold = self.thresholds.get(wake_word, 0.5)

                            if confidence >= threshold:
                                import time
                                current_time = time.time()

                                if current_time - last_detection_time > cooldown_period:
                                    last_detection_time = current_time
                                    await on_detection(wake_word, confidence)
                                    break  # Only trigger once per cycle

                    await asyncio.sleep(0.001)

        except asyncio.CancelledError:
            self.is_running = False

    def stop(self):
        """Stop detection."""
        self.is_running = False


# Convenience function for basic usage
async def simple_wake_word_listener(
    wake_word: str = "hey_claude",
    on_detected: Optional[Callable[[], Awaitable[None]]] = None
) -> WakeWordDetector:
    """
    Simple wake word listener with sensible defaults.

    Args:
        wake_word: Wake word to detect
        on_detected: Callback when detected

    Returns:
        WakeWordDetector instance
    """
    detector = WakeWordDetector(wake_word=wake_word)

    if on_detected:
        async def default_callback():
            print(f"Wake word '{wake_word}' detected!")
            await on_detected()

        await detector.listen_for_wake_word(default_callback)

    return detector
