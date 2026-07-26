# Kimi CLI — 月之暗面命令行 AI 助手

Kimi CLI 是 Moonshot AI 推出的终端 AI 交互工具，将 Kimi 的智能能力直接引入命令行环境，支持代码分析、日志调试、自动化任务等场景。

## 核心特性

- **终端原生 AI**：在终端中直接与 Kimi 对话，无需切换窗口
- **代码分析**：支持任意语言的代码分析、重构与解释
- **日志调试**：AI 辅助解析和调试应用日志
- **多模型支持**：可在 Kimi K3、K2.7 Code 等模型间切换
- **上下文感知**：理解当前工作目录和项目上下文
- **MCP 集成**：支持 Model Context Protocol 工具扩展

## 安装

```bash
pip install kimi-cli
```

## 快速开始

```bash
# 启动交互式会话
kimi

# 单次提问
kimi "解释这个错误日志" < error.log

# 分析文件
kimi "总结这段代码" < main.py
```

## 配置

设置 API Key：

```bash
export MOONSHOT_API_KEY=your-api-key-here
```

或在 `~/.kimi/config.json` 创建配置文件：

```json
{
  "api_key": "your-api-key-here",
  "model": "kimi-k3",
  "base_url": "https://api.moonshot.cn/v1"
}
```

## 架构

Kimi CLI 基于 Moonshot AI 提供的 OpenAI 兼容 API 构建，支持：

- **Kimi K3**：2.8 万亿参数 MoE 模型，采用 KDA（Kimi Delta Attention）混合线性注意力机制
- **Kimi K2.7 Code**：针对代码生成和理解优化的模型
- **流式响应**：实时逐 token 输出
- **工具调用**：原生 Function Calling 和 MCP 支持

## 相关链接

- GitHub: https://github.com/MoonshotAI/kimi-cli
- Kimi 平台: https://kimi.ai
- API 文档: https://platform.kimi.com/docs/overview
- HuggingFace: https://huggingface.co/moonshotai
