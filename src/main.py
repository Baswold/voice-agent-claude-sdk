"""Main entry point for the voice agent."""

import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_settings
from src.providers.claude_provider import ClaudeProvider
from src.voice.stt_manager import STTManager
from src.voice.tts_manager import TTSManager
from src.agent.core import VoiceAgent
from rich.console import Console
from rich.panel import Panel
from rich.text import Text


async def main():
    """Main entry point."""
    console = Console()

    # Print banner
    banner = Text()
    banner.append("🎙️  Voice Agent ", style="bold cyan")
    banner.append("with ", style="white")
    banner.append("Claude Agent SDK", style="bold magenta")

    console.print(Panel(banner, border_style="cyan"))

    try:
        # Load settings
        settings = get_settings()

        # Display configuration
        console.print(f"\n[bold]Configuration:[/bold]")
        console.print(f"  Provider: [cyan]{settings.provider}[/cyan]")
        console.print(f"  Model: [cyan]{settings.get_model_for_provider()}[/cyan]")
        console.print(f"  STT: [cyan]{settings.stt_provider}[/cyan]")
        console.print(f"  TTS: [cyan]{settings.tts_provider}[/cyan]")
        console.print(f"  Interruption: [cyan]{settings.interruption_enabled}[/cyan]\n")

        # Initialize provider
        console.print("[bold]Initializing provider...[/bold]")

        if settings.provider == "claude":
            provider = ClaudeProvider(
                api_key=settings.anthropic_api_key,
                model=settings.claude_model
            )
        elif settings.provider == "openai":
            try:
                from src.providers.openai_provider import OpenAIProvider
                provider = OpenAIProvider(
                    api_key=settings.openai_api_key,
                    model=settings.openai_model
                )
            except ImportError:
                console.print("[red]OpenAI provider not yet implemented. Please use Claude.[/red]")
                return
        elif settings.provider == "ollama":
            try:
                from src.providers.ollama_provider import OllamaProvider
                provider = OllamaProvider(
                    api_key="",  # Ollama doesn't need API key
                    model=settings.ollama_model
                )
            except ImportError:
                console.print("[red]Ollama provider not yet implemented. Please use Claude.[/red]")
                return
        elif settings.provider == "openrouter":
            try:
                from src.providers.openrouter_provider import OpenRouterProvider
                provider = OpenRouterProvider(
                    api_key=settings.openrouter_api_key,
                    model=settings.openrouter_model
                )
            except ImportError:
                console.print("[red]OpenRouter provider not yet implemented. Please use Claude.[/red]")
                return
        else:
            console.print(f"[red]Unknown provider: {settings.provider}[/red]")
            return

        console.print("[green]✓[/green] Provider initialized\n")

        # Initialize voice components
        console.print("[bold]Initializing voice components...[/bold]")

        stt_manager = STTManager(
            provider=settings.stt_provider,
            api_key=settings.deepgram_api_key if settings.stt_provider == "deepgram"
                   else settings.elevenlabs_api_key if settings.stt_provider == "elevenlabs"
                   else settings.openai_api_key if settings.stt_provider == "openai"
                   else None,
            sample_rate=settings.sample_rate,
            channels=settings.channels
        )
        console.print(f"[green]✓[/green] STT initialized ({settings.stt_provider})")

        tts_manager = TTSManager(
            provider=settings.tts_provider,
            api_key=settings.elevenlabs_api_key if settings.tts_provider == "elevenlabs"
                   else settings.openai_api_key,
            sample_rate=settings.sample_rate
        )
        console.print(f"[green]✓[/green] TTS initialized ({settings.tts_provider})\n")

        # Create and start agent
        console.print("[bold]Creating voice agent...[/bold]")

        agent = VoiceAgent(
            provider=provider,
            stt_manager=stt_manager,
            tts_manager=tts_manager,
            system_prompt=settings.system_prompt,
            interruption_enabled=settings.interruption_enabled
        )

        console.print("[green]✓[/green] Agent created\n")

        # Start the agent
        console.print("[bold cyan]Starting voice agent...[/bold cyan]\n")
        await agent.start()

    except ValueError as e:
        console.print(f"\n[red]Configuration Error:[/red] {e}")
        console.print("\n[yellow]Please check your .env file and ensure all required API keys are set.[/yellow]")
        console.print("[yellow]See .env.example for reference.[/yellow]")

    except KeyboardInterrupt:
        console.print("\n\n[yellow]Interrupted by user[/yellow]")

    except Exception as e:
        console.print(f"\n[red]Error:[/red] {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nGoodbye!")
