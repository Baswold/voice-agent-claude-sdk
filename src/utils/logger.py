"""Centralized logging system with performance tracking and analytics."""

import sys
import time
from pathlib import Path
from typing import Optional, Dict, Any
from contextlib import contextmanager
from loguru import logger
import json


class VoiceAgentLogger:
    """
    Structured logging for voice agent with performance metrics and analytics.

    Features:
    - Multi-level logging (console, file, error file, JSON metrics)
    - Performance tracking with latency measurement
    - Conversation analytics
    - Thread-safe operations
    - Automatic log rotation
    """

    def __init__(
        self,
        log_dir: str = "logs",
        log_level: str = "INFO",
        enable_console: bool = True,
        enable_file: bool = True,
        enable_metrics: bool = True
    ):
        """
        Initialize logger.

        Args:
            log_dir: Directory for log files
            log_level: Minimum log level (DEBUG, INFO, WARNING, ERROR)
            enable_console: Log to console (stderr)
            enable_file: Log to rotating file
            enable_metrics: Log performance metrics to JSON
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True, parents=True)

        # Remove default handler
        logger.remove()

        # Console logging
        if enable_console:
            logger.add(
                sys.stderr,
                level=log_level,
                format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
                colorize=True
            )

        # File logging (rotating)
        if enable_file:
            logger.add(
                self.log_dir / "voice_agent_{time}.log",
                level=log_level,
                format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
                rotation="100 MB",
                retention="10 days",
                compression="zip"
            )

        # Error logging (separate file)
        logger.add(
            self.log_dir / "errors_{time}.log",
            level="ERROR",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}\n{exception}",
            rotation="50 MB",
            retention="30 days",
            backtrace=True,
            diagnose=True
        )

        # Performance metrics (JSON format)
        if enable_metrics:
            logger.add(
                self.log_dir / "performance_{time}.json",
                level="INFO",
                format="{message}",
                rotation="10 MB",
                serialize=True,
                filter=lambda record: "latency" in record["extra"] or "metric" in record["extra"]
            )

        self.logger = logger
        self.metrics: Dict[str, Any] = {
            "total_messages": 0,
            "total_tool_calls": 0,
            "total_errors": 0,
            "average_latency_ms": 0.0,
            "session_start": time.time()
        }

    @contextmanager
    def measure_latency(self, operation: str, **extra_context):
        """
        Context manager to measure and log operation latency.

        Usage:
            with logger.measure_latency("stt_transcription", provider="deepgram"):
                result = await stt.transcribe(audio)

        Args:
            operation: Name of the operation being measured
            **extra_context: Additional context to log with metric
        """
        start = time.perf_counter()
        operation_id = f"{operation}_{int(time.time() * 1000)}"

        try:
            yield
            success = True
        except Exception as e:
            success = False
            raise
        finally:
            elapsed = (time.perf_counter() - start) * 1000  # milliseconds

            # Log with latency metric
            self.logger.bind(
                latency=elapsed,
                metric=operation,
                operation_id=operation_id,
                success=success,
                **extra_context
            ).info(f"⏱️  {operation}: {elapsed:.1f}ms")

            # Update running average
            self._update_latency_metric(operation, elapsed)

    def log_conversation_turn(
        self,
        user_input: str,
        assistant_response: str,
        tool_calls: int = 0,
        total_latency_ms: float = 0.0
    ):
        """
        Log a complete conversation turn with analytics.

        Args:
            user_input: User's message
            assistant_response: Assistant's response
            tool_calls: Number of tool calls made
            total_latency_ms: Total turn latency in milliseconds
        """
        self.metrics["total_messages"] += 1
        self.metrics["total_tool_calls"] += tool_calls

        self.logger.bind(
            metric="conversation_turn",
            turn_number=self.metrics["total_messages"],
            tool_calls=tool_calls,
            latency=total_latency_ms,
            user_length=len(user_input),
            response_length=len(assistant_response)
        ).info(
            f"💬 Turn {self.metrics['total_messages']}: "
            f"{len(user_input)} chars in → {len(assistant_response)} chars out | "
            f"{tool_calls} tools | {total_latency_ms:.1f}ms"
        )

    def log_tool_execution(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        result: Any,
        latency_ms: float,
        success: bool = True
    ):
        """
        Log tool execution with details.

        Args:
            tool_name: Name of the tool
            arguments: Tool arguments
            result: Tool result
            latency_ms: Execution latency in milliseconds
            success: Whether execution succeeded
        """
        self.logger.bind(
            metric="tool_execution",
            tool=tool_name,
            latency=latency_ms,
            success=success
        ).info(
            f"🔧 Tool: {tool_name} | "
            f"Args: {json.dumps(arguments, default=str)[:100]} | "
            f"{latency_ms:.1f}ms | "
            f"{'✓' if success else '✗'}"
        )

    def log_error(
        self,
        error: Exception,
        context: str,
        **extra_info
    ):
        """
        Log an error with full context.

        Args:
            error: The exception
            context: Context description
            **extra_info: Additional contextual information
        """
        self.metrics["total_errors"] += 1

        self.logger.bind(**extra_info).error(
            f"❌ Error in {context}: {type(error).__name__}: {str(error)}"
        )

    def log_audio_stats(
        self,
        audio_type: str,  # "input" or "output"
        duration_s: float,
        sample_rate: int,
        quality_score: Optional[float] = None
    ):
        """
        Log audio processing statistics.

        Args:
            audio_type: "input" (STT) or "output" (TTS)
            duration_s: Audio duration in seconds
            sample_rate: Audio sample rate
            quality_score: Optional quality metric
        """
        self.logger.bind(
            metric="audio_processing",
            type=audio_type,
            duration=duration_s,
            sample_rate=sample_rate,
            quality=quality_score
        ).info(
            f"🎵 Audio {audio_type}: {duration_s:.2f}s @ {sample_rate}Hz"
            + (f" | Quality: {quality_score:.2f}" if quality_score else "")
        )

    def log_wake_word_detection(
        self,
        detected: bool,
        confidence: float,
        wake_word: str
    ):
        """
        Log wake word detection event.

        Args:
            detected: Whether wake word was detected
            confidence: Detection confidence score
            wake_word: The wake word that was detected
        """
        if detected:
            self.logger.bind(
                metric="wake_word",
                confidence=confidence,
                word=wake_word
            ).info(f"👂 Wake word '{wake_word}' detected (confidence: {confidence:.2f})")

    def get_session_stats(self) -> Dict[str, Any]:
        """
        Get current session statistics.

        Returns:
            Dictionary of session metrics
        """
        session_duration = time.time() - self.metrics["session_start"]

        return {
            **self.metrics,
            "session_duration_s": session_duration,
            "messages_per_minute": (self.metrics["total_messages"] / session_duration * 60) if session_duration > 0 else 0
        }

    def _update_latency_metric(self, operation: str, latency_ms: float):
        """Update running average latency for operation."""
        key = f"avg_latency_{operation}"
        count_key = f"count_{operation}"

        if key not in self.metrics:
            self.metrics[key] = latency_ms
            self.metrics[count_key] = 1
        else:
            count = self.metrics[count_key]
            current_avg = self.metrics[key]
            # Running average: new_avg = (old_avg * count + new_value) / (count + 1)
            self.metrics[key] = (current_avg * count + latency_ms) / (count + 1)
            self.metrics[count_key] = count + 1

    def info(self, message: str, **kwargs):
        """Log info message."""
        self.logger.bind(**kwargs).info(message)

    def debug(self, message: str, **kwargs):
        """Log debug message."""
        self.logger.bind(**kwargs).debug(message)

    def warning(self, message: str, **kwargs):
        """Log warning message."""
        self.logger.bind(**kwargs).warning(message)

    def error(self, message: str, **kwargs):
        """Log error message."""
        self.metrics["total_errors"] += 1
        self.logger.bind(**kwargs).error(message)

    def critical(self, message: str, **kwargs):
        """Log critical message."""
        self.metrics["total_errors"] += 1
        self.logger.bind(**kwargs).critical(message)


# Global logger instance
_global_logger: Optional[VoiceAgentLogger] = None


def get_logger() -> VoiceAgentLogger:
    """Get global logger instance (singleton)."""
    global _global_logger
    if _global_logger is None:
        _global_logger = VoiceAgentLogger()
    return _global_logger


def setup_logger(
    log_dir: str = "logs",
    log_level: str = "INFO",
    **kwargs
) -> VoiceAgentLogger:
    """
    Setup and return global logger instance.

    Args:
        log_dir: Log directory path
        log_level: Minimum log level
        **kwargs: Additional logger configuration

    Returns:
        Configured logger instance
    """
    global _global_logger
    _global_logger = VoiceAgentLogger(
        log_dir=log_dir,
        log_level=log_level,
        **kwargs
    )
    return _global_logger
