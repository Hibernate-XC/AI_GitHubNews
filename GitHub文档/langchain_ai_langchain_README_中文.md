<div align="center">
  <a href="https://docs.langchain.com/oss/python/langchain/overview">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/images/logo-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset=".github/images/logo-light.svg">
      <img alt="LangChain 标志" src=".github/images/logo-dark.svg" width="50%">
    </picture>
  </a>
</div>

<div align="center">
  <h3>智能体（Agent）工程平台</h3>
</div>

<div align="center">
  <a href="https://opensource.org/licenses/MIT" target="_blank"><img src="https://img.shields.io/pypi/l/langchain" alt="PyPI - 许可证"></a>
  <a href="https://pypistats.org/packages/langchain" target="_blank"><img src="https://img.shields.io/pepy/dt/langchain" alt="PyPI - 下载量"></a>
  <a href="https://pypi.org/project/langchain/#history" target="_blank"><img src="https://img.shields.io/pypi/v/langchain?label=%20" alt="版本号"></a>
  <a href="https://x.com/langchain_oss" target="_blank"><img src="https://img.shields.io/twitter/url/https/twitter.com/langchain_oss.svg?style=social&label=关注%20%40LangChain" alt="Twitter / X"></a>
</div>

<br>

LangChain 是一个用于构建智能体（Agent）和大语言模型（LLM）驱动应用的框架。它帮助你将可互操作的组件与第三方集成无缝串联起来，从而简化 AI 应用开发流程——同时确保你的技术选型具备面向未来的适应性，以应对底层技术的持续演进。

> [!TIP]
> 刚开始上手？推荐尝试 **[Deep Agents](http://docs.langchain.com/oss/python/deepagents/)** —— 这是一个基于 LangChain 构建的高级封装库，专为支持常见使用模式（如任务规划、子智能体协作、文件系统访问等）而设计。

## 快速入门

```bash
uv add langchain
```

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-5.5")
result = model.invoke("Hello, world!")
```

如需更高级的自定义能力或智能体编排功能，请查看 [LangGraph](https://github.com/langchain-ai/langgraph) —— 我们专为构建可控、可靠智能体工作流而打造的低代码框架。

如需 JavaScript / TypeScript 版本，请访问 [LangChain.js](https://github.com/langchain-ai/langchainjs)。

> [!TIP]
> 若需开发、调试及部署 AI 智能体与 LLM 应用，欢迎使用 [LangSmith](https://docs.langchain.com/langsmith/home) —— 专为 LLM 应用提供评估、可观测性与调试能力的一站式平台。

## LangChain 生态体系

LangChain 框架本身可独立使用，同时也与所有 LangChain 官方产品深度集成，为开发者提供构建 LLM 应用所需的完整工具链。

- **[Deep Agents](http://docs.langchain.com/oss/python/deepagents/)** —— 构建具备任务规划、子智能体协同、文件系统交互等能力的高级智能体，胜任复杂任务
- **[LangGraph](https://docs.langchain.com/oss/python/langgraph/overview)** —— 基于底层智能体编排框架，构建可稳定处理复杂任务的智能体系统
- **[集成生态](https://docs.langchain.com/oss/python/integrations/providers/overview)** —— 支持各类聊天模型与嵌入模型、工具与工具包、向量数据库等丰富集成
- **[LangSmith](https://www.langchain.com/langsmith)** —— 提供智能体评估、运行时可观测性与调试能力，助力 LLM 应用高效迭代
- **[LangSmith 部署服务](https://docs.langchain.com/langsmith/deployments)** —— 专为长期运行、有状态工作流打造的平台，助你轻松部署并规模化扩展智能体

## 为什么选择 LangChain？

LangChain 通过统一接口抽象了模型、嵌入（Embedding）、向量数据库等核心能力，显著降低 LLM 应用开发门槛。

- **实时数据增强** —— 轻松将 LLM 接入多样化数据源及内外部系统；依托 LangChain 庞大的集成生态（涵盖模型提供商、工具、向量数据库、检索器等），开箱即用
- **模型互操作性** —— 在工程团队探索最优模型过程中，可自由替换不同模型；当行业前沿快速演进时，LangChain 的抽象层让你敏捷响应、持续前进，不因技术迁移而停滞
- **快速原型验证** —— 借助模块化、组件化的架构，高效搭建并迭代 LLM 应用；无需从零重构即可尝试多种方案与工作流，大幅缩短开发周期
- **生产就绪特性** —— 内置对监控、评估与调试的支持（例如通过 LangSmith 集成），助你交付高可靠性应用；结合久经考验的设计模式与最佳实践，实现安全、可扩展的规模化部署
- **活跃的社区与生态** —— 充分利用丰富的集成插件、模板及社区贡献组件；持续受益于开源社区推动的功能更新与前沿 AI 技术同步
- **灵活的抽象层级** —— 可按需选择开发粒度：既可用高层级“链（Chain）”快速启动，也可调用底层组件实现精细控制；LangChain 随着应用复杂度增长而自然演进，始终匹配你的需求

---

## 学习资源

- [官方文档](https://docs.langchain.com/oss/python/langchain/overview) —— 概念介绍与使用指南  
- [LangChain 生态全景图](https://docs.langchain.com/oss/python/concepts/products) —— 理解 LangChain、LangGraph 与 Deep Agents 的定位与协同关系  
- [API 参考手册](https://reference.langchain.com/python) —— 所有公开类、函数与类型的完整说明  
- [社区讨论区](https://forum.langchain.com/c/oss-product-help-lc-and-lg/langchain/14) —— 技术问答、创意交流与反馈收集的开放论坛  
- [LangChain 学院](https://academy.langchain.com/) —— LangChain 团队出品的免费、系统化课程，涵盖全部 LangChain 库与产品  
- [贡献指南](https://docs.langchain.com/oss/python/contributing/overview) —— 如何参与开源贡献，以及如何找到适合新手的“First Issue”  
- [行为准则](https://github.com/langchain-ai/langchain/?tab=coc-ov-file) —— 社区行为规范与协作标准