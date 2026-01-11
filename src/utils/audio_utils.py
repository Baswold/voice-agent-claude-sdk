"""Audio preprocessing utilities for voice quality enhancement."""

import numpy as np
from typing import Optional, Tuple
import warnings


class AudioPreprocessor:
    """
    Audio preprocessing pipeline for voice quality enhancement.

    Features:
    - Noise reduction using spectral gating
    - Automatic Gain Control (AGC)
    - Optional echo cancellation
    - Real-time processing optimized for streaming
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        enable_noise_reduction: bool = True,
        enable_agc: bool = True,
        enable_echo_cancellation: bool = False,
        target_level: float = 0.3,
        noise_reduce_strength: float = 0.5
    ):
        """
        Initialize audio preprocessor.

        Args:
            sample_rate: Audio sample rate in Hz
            enable_noise_reduction: Enable noise reduction
            enable_agc: Enable automatic gain control
            enable_echo_cancellation: Enable echo cancellation (requires speexdsp)
            target_level: Target audio level for AGC (0.0-1.0)
            noise_reduce_strength: Noise reduction strength (0.0-1.0)
        """
        self.sample_rate = sample_rate
        self.enable_noise_reduction = enable_noise_reduction
        self.enable_agc = enable_agc
        self.enable_echo_cancellation = enable_echo_cancellation
        self.target_level = target_level
        self.noise_reduce_strength = noise_reduce_strength

        # AGC state
        self.current_gain = 1.0
        self.gain_smoothing = 0.95  # Smoothing factor for gain changes

        # Noise profile (learned from first few frames)
        self.noise_profile: Optional[np.ndarray] = None
        self.noise_profile_frames = 0
        self.noise_profile_target = 10  # Frames to collect for noise profile

        # Echo cancellation
        self.echo_canceller = None
        if enable_echo_cancellation:
            try:
                import speexdsp
                self.echo_canceller = speexdsp.EchoCanceller(
                    frame_size=int(sample_rate * 0.02),  # 20ms frames
                    filter_length=int(sample_rate * 0.1)  # 100ms filter
                )
            except ImportError:
                warnings.warn(
                    "speexdsp not available, echo cancellation disabled. "
                    "Install with: pip install speexdsp-python"
                )
                self.enable_echo_cancellation = False

    def process(self, audio: np.ndarray) -> np.ndarray:
        """
        Process audio through the enhancement pipeline.

        Args:
            audio: Input audio (float32, [-1.0, 1.0] range)

        Returns:
            Enhanced audio (same format)
        """
        # Ensure float32 and normalize
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        if np.max(np.abs(audio)) > 1.0:
            audio = audio / 32768.0  # Convert from int16 range

        # Noise reduction
        if self.enable_noise_reduction:
            audio = self._reduce_noise(audio)

        # Automatic Gain Control
        if self.enable_agc:
            audio = self._apply_agc(audio)

        # Echo cancellation
        if self.enable_echo_cancellation and self.echo_canceller:
            audio = self._cancel_echo(audio)

        # Final limiting to prevent clipping
        audio = self._hard_limiter(audio)

        return audio

    def _reduce_noise(self, audio: np.ndarray) -> np.ndarray:
        """
        Apply noise reduction using spectral subtraction.

        Uses noisereduce library if available, otherwise simple spectral gating.
        """
        try:
            import noisereduce as nr

            # Use noisereduce library for better quality
            reduced = nr.reduce_noise(
                y=audio,
                sr=self.sample_rate,
                stationary=True,
                prop_decrease=self.noise_reduce_strength
            )
            return reduced

        except ImportError:
            # Fallback: simple spectral gating
            return self._spectral_gate(audio)

    def _spectral_gate(self, audio: np.ndarray) -> np.ndarray:
        """
        Simple spectral gating noise reduction.

        This is a fallback if noisereduce is not available.
        """
        # Simple energy-based noise gate
        frame_size = 512
        hop_size = 256

        output = np.zeros_like(audio)
        threshold = np.percentile(np.abs(audio), 20) * 1.5  # Adaptive threshold

        for i in range(0, len(audio) - frame_size, hop_size):
            frame = audio[i:i + frame_size]
            energy = np.sqrt(np.mean(frame ** 2))

            if energy > threshold:
                # Keep frame as is
                output[i:i + frame_size] = frame
            else:
                # Attenuate frame
                output[i:i + frame_size] = frame * 0.1

        return output

    def _apply_agc(self, audio: np.ndarray) -> np.ndarray:
        """
        Apply automatic gain control.

        Adjusts volume to maintain consistent level while avoiding clipping.
        """
        # Calculate current RMS level
        rms = np.sqrt(np.mean(audio ** 2))

        if rms > 0.001:  # Avoid division by zero for silence
            # Calculate desired gain
            desired_gain = self.target_level / rms

            # Limit gain change rate (smoothing)
            gain_change = desired_gain / self.current_gain
            if gain_change > 2.0:
                gain_change = 2.0  # Max 2x gain increase
            elif gain_change < 0.5:
                gain_change = 0.5  # Max 50% gain decrease

            # Smooth gain changes
            self.current_gain = (
                self.current_gain * self.gain_smoothing +
                self.current_gain * gain_change * (1 - self.gain_smoothing)
            )

            # Limit maximum gain to avoid amplifying noise
            self.current_gain = min(self.current_gain, 10.0)
            self.current_gain = max(self.current_gain, 0.1)

        # Apply gain
        return audio * self.current_gain

    def _cancel_echo(self, audio: np.ndarray) -> np.ndarray:
        """
        Apply echo cancellation.

        Note: Requires reference signal (speaker output) for proper operation.
        This is a placeholder for the basic interface.
        """
        if self.echo_canceller:
            try:
                # Echo cancellation requires both near-end (mic) and far-end (speaker) signals
                # For now, just return processed audio
                # In a full implementation, you'd need to provide the playback signal
                return audio
            except Exception:
                return audio
        return audio

    def _hard_limiter(self, audio: np.ndarray, threshold: float = 0.95) -> np.ndarray:
        """
        Apply hard limiter to prevent clipping.

        Args:
            audio: Input audio
            threshold: Maximum allowed amplitude

        Returns:
            Limited audio
        """
        return np.clip(audio, -threshold, threshold)

    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio to [-1.0, 1.0] range.

        Args:
            audio: Input audio

        Returns:
            Normalized audio
        """
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val
        return audio

    def convert_to_int16(self, audio: np.ndarray) -> np.ndarray:
        """
        Convert float32 audio to int16.

        Args:
            audio: Float32 audio in [-1.0, 1.0] range

        Returns:
            Int16 audio
        """
        return (audio * 32767).astype(np.int16)

    def convert_to_float32(self, audio: np.ndarray) -> np.ndarray:
        """
        Convert int16 audio to float32.

        Args:
            audio: Int16 audio

        Returns:
            Float32 audio in [-1.0, 1.0] range
        """
        return audio.astype(np.float32) / 32768.0

    def measure_quality(self, audio: np.ndarray) -> dict:
        """
        Measure audio quality metrics.

        Args:
            audio: Audio to analyze

        Returns:
            Dictionary of quality metrics
        """
        # RMS level
        rms = np.sqrt(np.mean(audio ** 2))

        # Peak level
        peak = np.max(np.abs(audio))

        # Signal-to-noise ratio estimate (simple)
        # Compare high-energy frames to low-energy frames
        frame_size = 512
        frame_energies = []
        for i in range(0, len(audio) - frame_size, frame_size):
            frame = audio[i:i + frame_size]
            energy = np.sqrt(np.mean(frame ** 2))
            frame_energies.append(energy)

        if len(frame_energies) > 0:
            signal_level = np.percentile(frame_energies, 90)  # Top 10% of frames
            noise_level = np.percentile(frame_energies, 10)   # Bottom 10% of frames

            if noise_level > 0:
                snr_estimate = 20 * np.log10(signal_level / noise_level)
            else:
                snr_estimate = 100.0  # Very high SNR (essentially no noise)
        else:
            snr_estimate = 0.0

        # Clipping detection
        clipping_samples = np.sum(np.abs(audio) > 0.95)
        clipping_ratio = clipping_samples / len(audio)

        return {
            "rms_level": float(rms),
            "peak_level": float(peak),
            "snr_estimate_db": float(snr_estimate),
            "clipping_ratio": float(clipping_ratio),
            "is_clipping": clipping_ratio > 0.01,  # More than 1% clipping
            "quality_score": self._calculate_quality_score(rms, peak, snr_estimate, clipping_ratio)
        }

    def _calculate_quality_score(
        self,
        rms: float,
        peak: float,
        snr_db: float,
        clipping_ratio: float
    ) -> float:
        """
        Calculate overall quality score (0.0-1.0).

        Args:
            rms: RMS level
            peak: Peak level
            snr_db: Signal-to-noise ratio in dB
            clipping_ratio: Ratio of clipping samples

        Returns:
            Quality score
        """
        score = 1.0

        # Penalize low levels
        if rms < 0.05:
            score *= (rms / 0.05)

        # Penalize clipping
        if clipping_ratio > 0.01:
            score *= max(0, 1.0 - clipping_ratio * 10)

        # Reward good SNR
        if snr_db < 10:
            score *= (snr_db / 10)

        # Penalize peaks too close to 1.0 (risk of clipping)
        if peak > 0.9:
            score *= (1.0 - (peak - 0.9) * 5)

        return max(0.0, min(1.0, score))


def resample_audio(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int
) -> np.ndarray:
    """
    Resample audio to different sample rate.

    Args:
        audio: Input audio
        orig_sr: Original sample rate
        target_sr: Target sample rate

    Returns:
        Resampled audio
    """
    try:
        import scipy.signal
        # Calculate resampling ratio
        ratio = target_sr / orig_sr
        # Use scipy for high-quality resampling
        num_samples = int(len(audio) * ratio)
        resampled = scipy.signal.resample(audio, num_samples)
        return resampled
    except ImportError:
        # Fallback: simple linear interpolation
        ratio = target_sr / orig_sr
        indices = np.arange(0, len(audio), 1/ratio)
        indices = np.clip(indices, 0, len(audio) - 1)
        return np.interp(indices, np.arange(len(audio)), audio)


def merge_audio_channels(stereo_audio: np.ndarray) -> np.ndarray:
    """
    Convert stereo to mono by averaging channels.

    Args:
        stereo_audio: Stereo audio array (N, 2) or (2, N)

    Returns:
        Mono audio array (N,)
    """
    if stereo_audio.ndim == 1:
        return stereo_audio  # Already mono

    if stereo_audio.shape[0] == 2:
        # Channels first (2, N)
        return np.mean(stereo_audio, axis=0)
    else:
        # Channels last (N, 2)
        return np.mean(stereo_audio, axis=1)
