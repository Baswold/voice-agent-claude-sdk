# 🎙️ Voice Agent with Claude Agent SDK

A real-time streaming voice agent powered by the Claude Agent SDK with multi-provider support, tool calling capabilities, and natural voice interaction.

## ✨ Features

- **Real-time Voice Interaction**: Speak naturally and hear responses with < 1s latency
- **Claude Agent SDK Integration**: Full access to built-in tools (Bash, Read, Write, Edit, Glob, Grep)
- **Multi-Provider Support**: Claude (primary), OpenAI, Ollama, OpenRouter
- **Advanced Voice Options**:
  - STT: Deepgram, ElevenLabs Scribe v2, Faster-Whisper (local), OpenAI
  - TTS: ElevenLabs, OpenAI
- **Tool Calling**: Short, medium, and long-running tools with natural integration
- **Interruption Support**: Natural conversation flow with the ability to interrupt
- **Streaming Architecture**: Concurrent audio processing for minimal latency

## 🛠️ Tools Available

### Short Tools (< 100ms)
- `quit_agent`: Gracefully exit the voice agent
- `get_current_time`: Get current date and time
- `calculate`: Perform mathematical calculations

### Medium Tools (100ms - 1s)
When using **Claude provider** (via SDK):
- `Read`: Read files, images, PDFs, Jupyter notebooks
- `Glob`: Find files by pattern matching
- `Grep`: Search file contents with regex

### Long Tools (> 1s)
When using **Claude provider** (via SDK):
- `Bash`: Execute terminal commands
- `Write`: Create new files
- `Edit`: Make precise edits to existing files
- `WebSearch`: Search the web
- `WebFetch`: Fetch and parse web pages

## 📋 Requirements

- Python 3.10 or higher
- Microphone and speakers
- API keys for chosen providers

### System Dependencies (Linux/Raspberry Pi)

```bash
sudo apt-get install -y libasound2-dev portaudio19-dev ffmpeg
```

## 🚀 Quick Start

### 1. Install Claude Code (Required for SDK)

```bash
# macOS/Linux/WSL
curl -fsSL https://claude.ai/install.sh | bash

# Or via Homebrew
brew install --cask claude-code

# Or via npm
npm install -g @anthropic-ai/claude-code
```

Then run `claude` and authenticate.

### 2. Clone and Setup

```bash
cd /path/to/voice_agent_test
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 3. Configure Environment

Copy the example environment file and add your API keys:

```bash
cp .env.example .env
nano .env  # or use your preferred editor
```

**Required API keys** (depending on providers):
- `ANTHROPIC_API_KEY`: For Claude provider (https://platform.claude.com/)
- `DEEPGRAM_API_KEY`: For Deepgram STT (https://deepgram.com/)
- `ELEVENLABS_API_KEY`: For ElevenLabs TTS/STT (https://elevenlabs.io/)
- `OPENAI_API_KEY`: For OpenAI provider/TTS/STT (https://platform.openai.com/)

### 4. Run the Agent

```bash
python src/main.py
```

## ⚙️ Configuration

Edit `.env` to customize your voice agent:

### Provider Selection

```bash
# Choose your LLM provider
PROVIDER=claude  # Options: claude, openai, ollama, openrouter

# Choose your voice providers
STT_PROVIDER=deepgram  # Options: deepgram, elevenlabs, faster-whisper, openai
TTS_PROVIDER=elevenlabs  # Options: elevenlabs, openai
```

### Model Selection

```bash
CLAUDE_MODEL=claude-sonnet-4-5-20251101
OPENAI_MODEL=gpt-4-turbo-preview
OLLAMA_MODEL=llama3.2
```

### Behavior

```bash
INTERRUPTION_ENABLED=true  # Allow interrupting agent responses
SILENCE_DURATION=1.0       # Seconds of silence before processing speech
```

## 🔊 Voice Provider Options

### Speech-to-Text (STT)

| Provider | Pros | Cons | Best For |
|----------|------|------|----------|
| **Deepgram** (Default) | Fastest, excellent accuracy, real-time WebSocket | Requires API key, cloud-only | Production use, best latency |
| **ElevenLabs Scribe v2** | High quality, same provider as TTS | Requires API key, cloud-only | All-ElevenLabs setup |
| **Faster-Whisper** | Local/offline, no API key needed, privacy | Higher latency, CPU intensive | Offline use, privacy-focused |
| **OpenAI** | Good accuracy, same provider as GPT | Higher latency, requires API key | OpenAI-only setup |

### Text-to-Speech (TTS)

| Provider | Pros | Cons | Best For |
|----------|------|------|----------|
| **ElevenLabs** (Default) | Best quality, low latency streaming, natural voices | Requires API key | Premium voice experience |
| **OpenAI** | Good quality, reliable | Higher cost, slightly more latency | OpenAI-only setup |

## 🤖 Provider Comparison

### Claude (Recommended)
- ✅ Full Claude Agent SDK with built-in tools
- ✅ Best streaming performance
- ✅ Bash, Read, Write, Edit, Glob, Grep, WebSearch
- ✅ Custom MCP tools
- 🔑 Requires Anthropic API key

### OpenAI
- ✅ Good streaming support
- ✅ Custom tools (quit, time, calculate)
- ❌ No built-in file/bash tools
- 🔑 Requires OpenAI API key

### Ollama
- ✅ Local, no API costs
- ✅ Privacy-focused
- ❌ Limited tool support
- ❌ Slower performance
- 📡 Requires local Ollama installation

### OpenRouter
- ✅ Access to multiple models
- ✅ Flexible provider
- ❌ No built-in tools
- 🔑 Requires OpenRouter API key

## 📁 Project Structure

```
voice_agent_test/
├── src/
│   ├── agent/
│   │   └── core.py              # Voice agent orchestration
│   ├── providers/
│   │   ├── base.py              # Provider abstraction
│   │   ├── claude_provider.py   # Claude SDK integration
│   │   └── openai_provider.py   # OpenAI integration
│   ├── voice/
│   │   ├── stt_manager.py       # Speech-to-text
│   │   └── tts_manager.py       # Text-to-speech
│   ├── tools/
│   │   └── mcp_server.py        # Custom MCP tools
│   └── main.py                  # Entry point
├── config/
│   └── settings.py              # Configuration management
├── requirements.txt
├── pyproject.toml
└── .env                         # Your API keys (create from .env.example)
```

## 🎯 Usage Examples

### Basic Conversation
```
You: "What time is it?"
Assistant: "The current time is 2:30 PM on Saturday, January 11th, 2026."
```

### Using Tools
```
You: "Calculate 15 times 23"
Assistant: [Calling tool: calculate]
         [Result: {'result': 345}]
         "15 times 23 equals 345."
```

### File Operations (Claude Provider Only)
```
You: "Read the file example.txt"
Assistant: [Calling tool: Read]
         "The file contains: Hello, world!"

You: "Create a new file called hello.py with a simple hello world program"
Assistant: [Calling tool: Write]
         "I've created hello.py with a hello world program."
```

### Terminal Commands (Claude Provider Only)
```
You: "List all Python files in the current directory"
Assistant: [Calling tool: Bash]
         "I found 5 Python files: main.py, core.py, settings.py, ..."
```

### Exiting
```
You: "Goodbye"
Assistant: "It was great chatting with you! Take care!"
```

## 🐛 Troubleshooting

### Audio Issues

**Test your microphone:**
```bash
arecord -l  # List recording devices
aplay -l    # List playback devices
```

**Microphone not working:**
- Check that your microphone is properly connected
- Verify permissions: `sudo usermod -a -G audio $USER`
- Test with: `arecord -d 3 test.wav && aplay test.wav`

### API Key Errors

```
Configuration Error: ANTHROPIC_API_KEY is required when using Claude provider
```
- Make sure you've created `.env` from `.env.example`
- Add your API key to `.env`: `ANTHROPIC_API_KEY=your-key-here`
- Verify the key is valid at https://platform.claude.com/

### Import Errors

```
ImportError: Claude Agent SDK is required
```
Install the missing dependency:
```bash
pip install claude-agent-sdk
```

### Low Latency Tips

1. **Use Deepgram or ElevenLabs Scribe v2** for STT (fastest)
2. **Use ElevenLabs** for TTS (best streaming)
3. **Use Claude Sonnet 4.5** (fast model)
4. **Enable interruption** for more natural conversation
5. **Reduce silence duration** to 0.8s for quicker responses

## 🎨 Customization

### Add Custom Tools

Edit `src/tools/mcp_server.py`:

```python
@tool
async def my_custom_tool(argument: str) -> dict:
    """Your custom tool description."""
    # Your implementation
    return {"result": "success"}
```

### Change System Prompt

Edit `.env`:
```bash
SYSTEM_PROMPT="You are a helpful assistant that specializes in..."
```

### Adjust Audio Settings

```bash
SAMPLE_RATE=16000  # Audio sample rate in Hz
CHANNELS=1         # 1=mono, 2=stereo
CHUNK_SIZE=4096    # Audio buffer size
```

## 🔐 Privacy & Security

- **Local Option**: Use `faster-whisper` for STT to keep audio processing local
- **API Keys**: Never commit `.env` to version control (already in `.gitignore`)
- **Conversation History**: Stored in memory only, cleared on exit

## 📝 Development

### Running Tests
```bash
pytest tests/
```

### Code Formatting
```bash
black src/
ruff check src/
```

### Type Checking
```bash
mypy src/
```

## 🤝 Contributing

This is a personal project, but feel free to fork and customize for your needs!

## 📄 License

MIT License - Feel free to use and modify as needed.

## 🙏 Acknowledgments

- Built with [Claude Agent SDK](https://platform.claude.com/docs/agent-sdk)
- Powered by [Anthropic Claude](https://www.anthropic.com/)
- Voice processing by [Deepgram](https://deepgram.com/) and [ElevenLabs](https://elevenlabs.io/)

## 📧 Support

For issues with:
- **Claude Agent SDK**: https://platform.claude.com/docs/agent-sdk
- **This project**: Check troubleshooting section above

---

**Built with ❤️ using Claude Code**
