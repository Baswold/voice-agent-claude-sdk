"""Voice Activity Detection using WebRTC VAD."""

import webrtcvad
from collections import deque
from typing import Optional
import numpy as np


class VADManager:
    """
    Voice Activity Detection manager using WebRTC VAD.

    Replaces simple energy-based silence detection with industry-standard
    WebRTC VAD for better noise robustness and accuracy.

    Features:
    - Configurable aggressiveness (0-3)
    - Frame-based processing (10/20/30ms frames)
    - Smoothing via buffer to avoid false positives
    - Support for different sample rates
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        aggressiveness: int = 2,
        frame_duration_ms: int = 30,
        speech_threshold: float = 0.7
    ):
        """
        Initialize VAD manager.

        Args:
            sample_rate: Audio sample rate (8000, 16000, 32000, or 48000 Hz)
            aggressiveness: VAD aggressiveness mode (0-3, higher = more aggressive)
                           0 - Quality mode (least aggressive, more speech detected)
                           1 - Low bitrate
                           2 - Aggressive (recommended for noisy environments)
                           3 - Very aggressive (may miss some speech)
            frame_duration_ms: Frame duration (10, 20, or 30 ms)
            speech_threshold: Ratio of speech frames needed to classify as speech (0.0-1.0)
        """
        # Validate sample rate
        if sample_rate not in [8000, 16000, 32000, 48000]:
            raise ValueError(f"Sample rate must be 8000, 16000, 32000, or 48000, got {sample_rate}")

        # Validate frame duration
        if frame_duration_ms not in [10, 20, 30]:
            raise ValueError(f"Frame duration must be 10, 20, or 30 ms, got {frame_duration_ms}")

        # Validate aggressiveness
        if not 0 <= aggressiveness <= 3:
            raise ValueError(f"Aggressiveness must be 0-3, got {aggressiveness}")

        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.speech_threshold = speech_threshold

        # Initialize WebRTC VAD
        self.vad = webrtcvad.Vad(aggressiveness)

        # Calculate frame size in samples
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)

        # Speech detection buffer for smoothing
        # Larger buffer = more smoothing but slower response
        buffer_size = int(1000 / frame_duration_ms)  # ~1 second of frames
        self.speech_buffer = deque(maxlen=buffer_size)

        # Statistics
        self.total_frames = 0
        self.speech_frames = 0

    def is_speech(self, audio_frame: bytes) -> bool:
        """
        Determine if audio frame contains speech.

        Args:
            audio_frame: Audio frame as bytes (PCM 16-bit)

        Returns:
            True if speech detected, False otherwise
        """
        # WebRTC VAD requires exact frame size
        if len(audio_frame) != self.frame_size * 2:  # *2 for 16-bit samples
            # Pad or trim to exact size
            if len(audio_frame) < self.frame_size * 2:
                audio_frame = audio_frame + b'\x00' * (self.frame_size * 2 - len(audio_frame))
            else:
                audio_frame = audio_frame[:self.frame_size * 2]

        try:
            # Run VAD
            is_speech = self.vad.is_speech(audio_frame, self.sample_rate)

            # Update buffer
            self.speech_buffer.append(is_speech)

            # Update statistics
            self.total_frames += 1
            if is_speech:
                self.speech_frames += 1

            # Determine if currently in speech based on buffer
            if len(self.speech_buffer) > 0:
                speech_ratio = sum(self.speech_buffer) / len(self.speech_buffer)
                return speech_ratio >= self.speech_threshold
            else:
                return is_speech

        except Exception as e:
            # If VAD fails, return False (safer than crashing)
            return False

    def is_speech_numpy(self, audio_array: np.ndarray) -> bool:
        """
        Determine if audio array (numpy) contains speech.

        Args:
            audio_array: Audio as numpy array (float32 or int16)

        Returns:
            True if speech detected, False otherwise
        """
        # Convert to bytes
        if audio_array.dtype == np.float32:
            # Convert float32 [-1.0, 1.0] to int16
            audio_array = (audio_array * 32767).astype(np.int16)
        elif audio_array.dtype != np.int16:
            audio_array = audio_array.astype(np.int16)

        audio_bytes = audio_array.tobytes()
        return self.is_speech(audio_bytes)

    def get_speech_ratio(self) -> float:
        """
        Get ratio of speech frames in current buffer.

        Returns:
            Ratio of speech frames (0.0-1.0)
        """
        if len(self.speech_buffer) == 0:
            return 0.0
        return sum(self.speech_buffer) / len(self.speech_buffer)

    def reset(self):
        """Reset VAD state and buffers."""
        self.speech_buffer.clear()
        self.total_frames = 0
        self.speech_frames = 0

    def get_stats(self) -> dict:
        """
        Get VAD statistics.

        Returns:
            Dictionary of statistics
        """
        return {
            "total_frames": self.total_frames,
            "speech_frames": self.speech_frames,
            "speech_ratio": self.speech_frames / self.total_frames if self.total_frames > 0 else 0.0,
            "buffer_speech_ratio": self.get_speech_ratio(),
            "aggressiveness": self.vad.aggressiveness if hasattr(self.vad, 'aggressiveness') else None
        }


class SilenceDetector:
    """
    Detects end of speech (silence) for conversation turn detection.

    Works with VAD to determine when user has finished speaking.
    """

    def __init__(
        self,
        vad_manager: VADManager,
        silence_duration_s: float = 1.0,
        min_speech_duration_s: float = 0.3
    ):
        """
        Initialize silence detector.

        Args:
            vad_manager: VAD manager instance
            silence_duration_s: Duration of silence to detect end of speech
            min_speech_duration_s: Minimum speech duration to avoid false positives
        """
        self.vad = vad_manager
        self.silence_duration_s = silence_duration_s
        self.min_speech_duration_s = min_speech_duration_s

        # Calculate silence frames needed
        frames_per_second = 1000 / vad_manager.frame_duration_ms
        self.silence_frames_needed = int(silence_duration_s * frames_per_second)
        self.min_speech_frames = int(min_speech_duration_s * frames_per_second)

        # State tracking
        self.consecutive_silence = 0
        self.consecutive_speech = 0
        self.total_speech_frames = 0
        self.in_speech = False

    def process_frame(self, audio_frame: bytes) -> str:
        """
        Process audio frame and return state.

        Args:
            audio_frame: Audio frame as bytes

        Returns:
            State: "silence", "speech", or "speech_end"
        """
        is_speech = self.vad.is_speech(audio_frame)

        if is_speech:
            self.consecutive_speech += 1
            self.total_speech_frames += 1
            self.consecutive_silence = 0

            # Transition to speech state if enough frames
            if self.consecutive_speech >= 3:  # Require 3 consecutive speech frames
                self.in_speech = True

            return "speech"

        else:
            self.consecutive_silence += 1
            self.consecutive_speech = 0

            # Check if we've detected end of speech
            if self.in_speech:
                # Enough silence and had sufficient speech
                if (self.consecutive_silence >= self.silence_frames_needed and
                    self.total_speech_frames >= self.min_speech_frames):

                    # Reset for next utterance
                    self.reset()
                    return "speech_end"

            return "silence"

    def reset(self):
        """Reset detector state."""
        self.consecutive_silence = 0
        self.consecutive_speech = 0
        self.total_speech_frames = 0
        self.in_speech = False

    def get_state(self) -> dict:
        """
        Get current detector state.

        Returns:
            Dictionary of current state
        """
        return {
            "in_speech": self.in_speech,
            "consecutive_silence": self.consecutive_silence,
            "consecutive_speech": self.consecutive_speech,
            "total_speech_frames": self.total_speech_frames,
            "silence_frames_needed": self.silence_frames_needed
        }
