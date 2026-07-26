<!-- markdownlint-disable MD001 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-dark.png">
    <img alt="vLLM" src="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-light.png" width=55%>
  </picture>
</p>

<h3 align="center">
人人可用的易用、高速、低成本大语言模型（LLM）服务方案
</h3>

<p align="center">
| <a href="https://docs.vllm.ai"><b>文档</b></a> | <a href="https://blog.vllm.ai/"><b>博客</b></a> | <a href="https://arxiv.org/abs/2309.06180"><b>论文</b></a> | <a href="https://x.com/vllm_project"><b>Twitter/X</b></a> | <a href="https://discuss.vllm.ai"><b>用户论坛</b></a> | <a href="https://slack.vllm.ai"><b>开发者 Slack</b></a> |
</p>

🔥 我们已构建了 vLLM 官方网站，助您快速上手。欢迎访问 [vllm.ai](https://vllm.ai) 了解更多信息。  
如需参与线下或线上活动，请访问 [vllm.ai/events](https://vllm.ai/events) 加入我们。

---

## 项目简介

vLLM 是一个面向大语言模型（LLM）推理与服务的**高性能、易集成**开源库。

vLLM 最初由加州大学伯克利分校 [Sky Computing Lab](https://sky.cs.berkeley.edu) 研发，现已发展为全球最活跃的开源 AI 项目之一，由来自 **2000 多名贡献者** 的庞大社区共同维护与建设——涵盖全球数十所高校及企业，背景多元、协作开放。

vLLM 以「快」著称，具备以下核心性能优势：

- 行业领先的推理吞吐量（serving throughput）  
- 基于创新技术 [**PagedAttention**](https://blog.vllm.ai/2023/06/20/vllm.html) 的注意力键值（KV）内存高效管理  
- 支持请求连续批处理（continuous batching）、分块预填充（chunked prefill）和前缀缓存（prefix caching）  
- 借助分段 CUDA/HIP 图（piecewise and full CUDA/HIP graphs）实现快速灵活的模型执行  
- 全面支持多种量化方案：FP8、MXFP8/MXFP4、NVFP4、INT8、INT4、GPTQ/AWQ、GGUF、compressed-tensors、ModelOpt、TorchAO，以及[更多](https://docs.vllm.ai/en/latest/features/quantization/index.html)  
- 集成多种优化注意力内核：FlashAttention、FlashInfer、TRTLLM-GEN、FlashMLA、Triton  
- 基于 CUTLASS、TRTLLM-GEN 和 CuTeDSL 实现多精度 GEMM / MoE 内核优化  
- 支持多种推测解码（speculative decoding）策略：n-gram、suffix、EAGLE、DFlash  
- 利用 `torch.compile` 实现自动内核生成与图级优化变换  
- 支持解耦式预填充（prefill）、解码（decode）与编码（encode）流程

vLLM 同样以「灵活易用」见长，提供如下能力：

- 无缝兼容主流 Hugging Face 模型  
- 支持高吞吐量生成，内置多种解码算法：*并行采样（parallel sampling）*、*束搜索（beam search）* 等  
- 支持张量并行（tensor）、流水线并行（pipeline）、数据并行（data）、专家并行（expert）和上下文并行（context parallelism）等分布式推理模式  
- 支持流式输出（streaming outputs）  
- 支持使用 [xgrammar](https://github.com/xlang-ai/xgrammar) 或 [guidance](https://github.com/microsoft/guidance) 生成结构化输出  
- 支持工具调用（tool calling）与推理解析器（reasoning parsers）  
- 提供 OpenAI 兼容 API 服务端，并额外支持 Anthropic Messages API 与 gRPC 协议  
- 高效支持多 LoRA（multi-LoRA），适配稠密层与 MoE 层  
- 全面支持 NVIDIA GPU、AMD GPU、Intel GPU，以及 x86 / ARM / PowerPC CPU；同时通过插件机制扩展支持 Google TPU、Intel Gaudi、IBM Spyre、华为昇腾（Ascend）、Rebellions NPU、Apple Silicon、MetaX GPU 等多种异构硬件平台  

vLLM 原生支持 Hugging Face 上 **200+ 种模型架构**，包括：

- 仅解码器（decoder-only）大语言模型（如 Llama、Qwen、Gemma）  
- 混合专家（MoE）模型（如 Mixtral、DeepSeek-V3、Qwen-MoE、GPT-OSS）  
- 混合注意力与状态空间模型（如 Mamba、Qwen3.5）  
- 多模态模型（如 LLaVA、Qwen-VL、Pixtral）  
- 嵌入与检索模型（如 E5-Mistral、GTE、ColBERT）  
- 奖励建模与分类模型（如 Qwen-Math）

完整支持模型列表请参见：[此处](https://docs.vllm.ai/en/latest/models/supported_models.html)

## 快速开始

推荐使用 [`uv`](https://docs.astral.sh/uv/)（更快更可靠）安装 vLLM，也可使用 `pip`：

```bash
uv pip install vllm
```

如需开发调试，可参考[源码编译安装指南](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html#build-wheel-from-source)。

更多入门指引，请查阅我们的[官方文档](https://docs.vllm.ai/en/latest/)：

- [安装说明](https://docs.vllm.ai/en/latest/getting_started/installation.html)  
- [快速上手教程](https://docs.vllm.ai/en/latest/getting_started/quickstart.html)  
- [支持模型列表](https://docs.vllm.ai/en/latest/models/supported_models.html)

## 贡献指南

我们诚挚欢迎并珍视每一位贡献者与合作伙伴！  
请查阅 [vLLM 贡献指南](https://docs.vllm.ai/en/latest/contributing/index.html)，了解如何参与项目共建。

## 引用方式

若您在研究中使用了 vLLM，请引用我们的[论文](https://arxiv.org/abs/2309.06180)：

```bibtex
@inproceedings{kwon2023efficient,
  title={Efficient Memory Management for Large Language Model Serving with PagedAttention},
  author={Woosuk Kwon and Zhuohan Li and Siyuan Zhuang and Ying Sheng and Lianmin Zheng and Cody Hao Yu and Joseph E. Gonzalez and Hao Zhang and Ion Stoica},
  booktitle={Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles},
  year={2023}
}
```

## 联系我们

<!-- --8<-- [start:contact-us] -->
- 技术问题或功能需求？请提交 GitHub [Issues](https://github.com/vllm-project/vllm/issues)  
- 与其他用户交流讨论？欢迎访问 [vLLM 论坛](https://discuss.vllm.ai)  
- 协调开发与贡献？请加入 [Slack 开发者社区](https://slack.vllm.ai)  
- 安全漏洞披露？请使用 GitHub [Security Advisories](https://github.com/vllm-project/vllm/security/advisories) 功能  
- 商业合作与生态共建？请发送邮件至 [collaboration@vllm.ai](mailto:collaboration@vllm.ai)  
<!-- --8<-- [end:contact-us] -->

## 媒体资源包（Media Kit）

- 如需使用 vLLM 官方 Logo，请访问我们的 [媒体资源仓库](https://github.com/vllm-project/media-kit)