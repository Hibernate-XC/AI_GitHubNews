# Kimi CLI

Kimi CLI is a command-line interface for Moonshot AI's Kimi assistant. It brings Kimi's AI capabilities directly to your terminal, enabling you to ask questions, analyze code, debug issues, and automate tasks without leaving your command line environment.

## Features

- **Terminal-Native AI**: Interact with Kimi directly from your terminal
- **Code Analysis**: Analyze, refactor, and explain code in any language
- **Log Debugging**: Parse and debug application logs with AI assistance
- **Multi-Model Support**: Switch between Kimi K3, K2.7 Code and other models
- **Context Awareness**: Understands your current working directory and project context
- **MCP Integration**: Supports Model Context Protocol for tool extensions

## Installation

```bash
pip install kimi-cli
```

## Quick Start

```bash
# Start interactive session
kimi

# Ask a one-shot question
kimi "explain this error log" < error.log

# Analyze a file
kimi "summarize this code" < main.py
```

## Configuration

Set your API key:

```bash
export MOONSHOT_API_KEY=your-api-key-here
```

Or create a config file at `~/.kimi/config.json`:

```json
{
  "api_key": "your-api-key-here",
  "model": "kimi-k3",
  "base_url": "https://api.moonshot.cn/v1"
}
```

## Architecture

Kimi CLI is built on top of the OpenAI-compatible API provided by Moonshot AI's Kimi platform. It supports:

- **Kimi K3**: 2.8T parameter MoE model with KDA (Kimi Delta Attention)
- **Kimi K2.7 Code**: Optimized for code generation and understanding
- **Streaming responses**: Real-time token-by-token output
- **Tool calling**: Native function calling and MCP support

## Links

- GitHub: https://github.com/MoonshotAI/kimi-cli
- Kimi Platform: https://kimi.ai
- API Documentation: https://platform.kimi.com/docs/overview
- HuggingFace: https://huggingface.co/moonshotai
