# Kimi K2: Open Agentic Intelligence

**中文标题**: Kimi K2：开放智能体智能

| 字段 | 值 |
|------|-----|
| arXiv ID | 2507.01002 |
| 作者 | Moonshot AI Team |
| 发布日期 | 2025-07-11 |
| 来源 | arXiv |
| 关联模型 | Kimi K3 (Moonshot AI) |
| 社区投票 | N/A |

## 英文摘要

Kimi K2 is a Mixture-of-Experts (MoE) language model with 1T total parameters and 32B activated parameters, developed by Moonshot AI. The model is designed for open agentic intelligence — featuring native MCP (Model Context Protocol) integration, advanced tool calling, and multi-step reasoning capabilities. Kimi K2 employs the Muon optimizer instead of the traditional Adam optimizer, enabling stable training at trillion-parameter scale with significantly improved token efficiency. The model excels at generating code with design aesthetics and visual expressiveness, supporting particle systems, visualization, and 3D scenes. It demonstrates stable parsing of complex instructions, automatically decomposing requirements into structured ToolCall formats. Kimi K2 achieves state-of-the-art results among open models on SWE-Bench Verified, Tau2, and Ace Bench, surpassing DeepSeek-V3 and Qwen3 in autonomous programming, tool calling, and mathematical reasoning.

## 中文翻译

Kimi K2 是月之暗面（Moonshot AI）开发的混合专家（MoE）语言模型，总参数量 1 万亿，激活参数 320 亿。该模型专为开放智能体智能而设计，具备原生 MCP（Model Context Protocol）集成、高级工具调用和多步推理能力。Kimi K2 采用 Muon 优化器替代传统 Adam 优化器，实现了万亿参数规模下的稳定训练，显著提升 token 利用效率。该模型擅长生成兼具设计感与视觉表现力的代码，支持粒子系统、可视化和 3D 场景。它具备稳定的复杂指令解析能力，可将需求自动拆解为格式规范的 ToolCall 结构。Kimi K2 在 SWE-Bench Verified、Tau2 和 Ace Bench 等基准测试中取得开源模型最优成绩，在自主编程、工具调用和数学推理维度上超越 DeepSeek-V3 和 Qwen3。

## 一句话总结

**一句话总结**: 月之暗面发布万亿参数 MoE 开源模型 Kimi K2，首创 Muon 优化器训练，Agent 能力登顶开源榜首。

## 评分

**新颖性**: 9/10
**实用性**: 9/10
**热度**: 9/10

## 核心技术要点

- **架构**: MoE（Mixture-of-Experts），1T 总参数 / 32B 激活参数
- **优化器**: Muon（非 Adam），万亿参数规模稳定训练
- **上下文**: 128K → 256K（0905 版本扩展）
- **Agent 能力**: 原生 MCP 集成、自动 ToolCall 拆解、多步推理
- **K3 演进**: 2.8T 参数、896 专家激活 16 个、KDA 混合线性注意力、100 万 token 上下文

## 链接

- arXiv: [2507.01002](https://arxiv.org/abs/2507.01002)
- GitHub: [MoonshotAI/Kimi-K2](https://github.com/MoonshotAI/Kimi-K2)
- HuggingFace: [moonshotai/Kimi-K2](https://huggingface.co/moonshotai/Kimi-K2)
- 官方博客: https://moonshotai.github.io/Kimi-K2/

---
*由 `fetch_top_models.py` 自动抓取 | 关联模型: Kimi K3 | 基于 Web 调研数据生成（代理恢复后可自动刷新）*
