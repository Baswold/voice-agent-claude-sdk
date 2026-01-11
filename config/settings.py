"""Configuration management using Pydantic Settings."""

from typing import Literal, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False
    )

    # Provider Selection
    provider: Literal["claude", "openai", "ollama", "openrouter"] = Field(
        default="claude",
        description="LLM provider to use"
    )

    # API Keys
    anthropic_api_key: str = Field(
        default="",
        description="Anthropic API key for Claude"
    )
    openai_api_key: str = Field(
        default="",
        description="OpenAI API key"
    )
    deepgram_api_key: str = Field(
        default="",
        description="Deepgram API key for STT"
    )
    elevenlabs_api_key: str = Field(
        default="",
        description="ElevenLabs API key for TTS"
    )

    # Model Selection
    claude_model: str = Field(
        default="claude-sonnet-4-5-20251101",
        description="Claude model to use"
    )
    openai_model: str = Field(
        default="gpt-4-turbo-preview",
        description="OpenAI model to use"
    )
    ollama_model: str = Field(
        default="llama3.2",
        description="Ollama model to use"
    )

    # Voice Providers
    stt_provider: Literal["deepgram", "elevenlabs", "faster-whisper", "openai"] = Field(
        default="deepgram",
        description="Speech-to-text provider"
    )
    tts_provider: Literal["elevenlabs", "openai"] = Field(
        default="elevenlabs",
        description="Text-to-speech provider"
    )

    # Audio Configuration
    sample_rate: int = Field(
        default=16000,
        description="Audio sample rate in Hz"
    )
    channels: int = Field(
        default=1,
        description="Number of audio channels (1=mono, 2=stereo)"
    )
    chunk_size: int = Field(
        default=4096,
        description="Audio chunk size in samples"
    )

    # Voice Activity Detection (VAD)
    vad_aggressiveness: int = Field(
        default=2,
        description="VAD aggressiveness level (0-3, higher = more aggressive)"
    )
    vad_frame_duration: int = Field(
        default=30,
        description="VAD frame duration in ms (10, 20, or 30)"
    )

    # Audio Preprocessing
    enable_noise_reduction: bool = Field(
        default=True,
        description="Enable noise reduction preprocessing"
    )
    enable_agc: bool = Field(
        default=True,
        description="Enable automatic gain control"
    )
    enable_echo_cancellation: bool = Field(
        default=False,
        description="Enable echo cancellation (requires speexdsp)"
    )
    agc_target_level: float = Field(
        default=0.3,
        description="Target audio level for AGC (0.0-1.0)"
    )

    # Behavior
    interruption_enabled: bool = Field(
        default=True,
        description="Allow user to interrupt agent responses"
    )
    save_partial_responses: bool = Field(
        default=True,
        description="Save partial responses when interrupted for resume"
    )
    silence_duration: float = Field(
        default=1.0,
        description="Seconds of silence before processing utterance"
    )

    # System Prompt
    system_prompt: str = Field(
        default=(
            "You are a helpful voice assistant with access to various tools. "
            "You can execute terminal commands, read and write files, search the web, "
            "and perform calculations. Keep responses concise and natural for voice interaction. "
            "When using tools, explain what you're doing briefly."
        ),
        description="System prompt to guide agent behavior"
    )

    # OpenRouter (optional)
    openrouter_api_key: Optional[str] = Field(
        default=None,
        description="OpenRouter API key (optional)"
    )
    openrouter_model: Optional[str] = Field(
        default="anthropic/claude-sonnet-4-5",
        description="OpenRouter model to use"
    )

    # Ollama Configuration
    ollama_base_url: str = Field(
        default="http://localhost:11434/v1",
        description="Ollama API base URL"
    )

    # Wake Word Detection
    enable_wake_word: bool = Field(
        default=False,
        description="Enable wake word detection for always-on mode"
    )
    wake_word: str = Field(
        default="hey_claude",
        description="Wake word to use (e.g., 'hey_claude', 'hey_jarvis')"
    )
    wake_word_threshold: float = Field(
        default=0.5,
        description="Wake word detection threshold (0.0-1.0)"
    )
    wake_word_cooldown: float = Field(
        default=2.0,
        description="Seconds between wake word detections"
    )

    # Logging & Monitoring
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Logging level"
    )
    log_file_path: str = Field(
        default="logs/voice_agent.log",
        description="Path to log file"
    )
    enable_json_logging: bool = Field(
        default=True,
        description="Enable JSON-formatted logging for metrics"
    )
    enable_performance_tracking: bool = Field(
        default=True,
        description="Enable latency and performance tracking"
    )

    # State Management & Persistence
    conversation_db_path: str = Field(
        default="data/conversations.db",
        description="Path to conversation database"
    )
    enable_conversation_persistence: bool = Field(
        default=True,
        description="Enable conversation history persistence"
    )
    session_title_generation: bool = Field(
        default=True,
        description="Auto-generate session titles from conversations"
    )

    # Streaming TTS
    enable_streaming_tts: bool = Field(
        default=True,
        description="Enable true streaming TTS for lower latency"
    )
    tts_buffer_size: int = Field(
        default=1024,
        description="TTS audio buffer size for streaming"
    )

    # Hardware Tools
    enable_hardware_tools: bool = Field(
        default=False,
        description="Enable hardware tools (SSH, Arduino, GPIO)"
    )
    default_ssh_key_path: Optional[str] = Field(
        default="~/.ssh/id_rsa",
        description="Default SSH key path for remote connections"
    )
    default_arduino_board: str = Field(
        default="arduino:avr:uno",
        description="Default Arduino board type"
    )
    default_arduino_port: str = Field(
        default="/dev/ttyUSB0",
        description="Default Arduino serial port"
    )
    enable_gpio: bool = Field(
        default=False,
        description="Enable GPIO control (Raspberry Pi)"
    )

    def get_api_key_for_provider(self) -> str:
        """Get API key for the selected provider."""
        if self.provider == "claude":
            return self.anthropic_api_key
        elif self.provider == "openai":
            return self.openai_api_key
        elif self.provider == "openrouter":
            return self.openrouter_api_key or ""
        elif self.provider == "ollama":
            return ""  # Ollama doesn't need an API key for local
        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    def get_model_for_provider(self) -> str:
        """Get model identifier for the selected provider."""
        if self.provider == "claude":
            return self.claude_model
        elif self.provider == "openai":
            return self.openai_model
        elif self.provider == "ollama":
            return self.ollama_model
        elif self.provider == "openrouter":
            return self.openrouter_model or "anthropic/claude-sonnet-4-5"
        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    def validate_config(self) -> None:
        """Validate that required configuration is present."""
        if self.provider == "claude" and not self.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is required when using Claude provider")

        if self.provider == "openai" and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when using OpenAI provider")

        if self.provider == "openrouter" and not self.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY is required when using OpenRouter provider")

        if self.stt_provider == "deepgram" and not self.deepgram_api_key:
            raise ValueError("DEEPGRAM_API_KEY is required when using Deepgram STT")

        if self.stt_provider == "elevenlabs" and not self.elevenlabs_api_key:
            raise ValueError("ELEVENLABS_API_KEY is required when using ElevenLabs STT")

        if self.tts_provider == "elevenlabs" and not self.elevenlabs_api_key:
            raise ValueError("ELEVENLABS_API_KEY is required when using ElevenLabs TTS")


# Global settings instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get global settings instance (singleton)."""
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.validate_config()
    return _settings
