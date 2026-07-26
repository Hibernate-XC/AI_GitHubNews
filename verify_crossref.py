#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大模型与论文勾稽验证工具

功能：
  1. 模型-论文关联验证 — 校验框架文档与论文间的技术引用关系
  2. 技术主张一致性校验 — 对比论文核心主张与框架功能描述
  3. 依赖链完整性检查 — 验证技术点的来源可追溯性
  4. 博客素材可信度评估 — 按主题方向标注来源充分度与可复现等级
  5. 环境配置与部署文档生成 — 基于框架文档提取安装步骤与依赖

依赖：仅使用 Python 标准库 + 已有项目依赖

用法：
  python verify_crossref.py verify      # 执行勾稽验证，生成报告
  python verify_crossref.py credibility  # 博客素材可信度评估
  python verify_crossref.py deploy       # 生成环境配置与部署文档
  python verify_crossref.py all          # 执行全部验证并生成所有产物
"""

import os
import re
import sys
import json
import time
from datetime import datetime
from pathlib import Path

# AI 验证模式标识（全局）
_AI_MODE = True
_AI_CLIENT = None
_AI_API_KEY = ""
_AI_MODEL = "qwen-plus"

# 百炼 API 配置
BAILIAN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent.resolve()
KB_DIR = PROJECT_ROOT / "知识库"

# 内容目录
GITHUB_DOCS_DIR = PROJECT_ROOT / "GitHub文档"
PAPERS_DIR = PROJECT_ROOT / "论文库"
RSS_DIR = PROJECT_ROOT / "抓取结果"

# 输出目录
VERIFY_DIR = PROJECT_ROOT / "勾稽验证"

# 框架 → 核心技术术语映射（用于交叉验证）
FRAMEWORK_TECH_MAP = {
    "pytorch": {
        "display_name": "PyTorch",
        "tech_terms": ["tensor", "autograd", "cuda", "distributed", "ddp", "fsdp",
                        "torch.compile", "dynamo", "amp", "mixed precision", "gradient"],
        "install_hint": "pip install torch torchvision torchaudio",
        "hw_requirements": "NVIDIA GPU (CUDA 11.8+), 推荐 8GB+ 显存",
    },
    "transformers": {
        "display_name": "HuggingFace Transformers",
        "tech_terms": ["transformer", "bert", "gpt", "llama", "attention", "tokenizer",
                        "pipeline", "fine-tuning", "pre-trained", "model hub", "peft", "lora"],
        "install_hint": "pip install transformers datasets accelerate",
        "hw_requirements": "CPU 可推理；微调推荐 NVIDIA GPU 16GB+ 显存",
    },
    "langchain": {
        "display_name": "LangChain",
        "tech_terms": ["agent", "chain", "tool", "retriever", "rag", "memory",
                        "prompt template", "llm", "embedding", "vector store", "langgraph"],
        "install_hint": "pip install langchain langchain-openai langchain-community",
        "hw_requirements": "CPU 即可运行；依赖外部 LLM API",
    },
    "vllm": {
        "display_name": "vLLM",
        "tech_terms": ["pagedattention", "continuous batching", "kv cache", "speculative decoding",
                        "quantization", "fp8", "awq", "gptq", "tensor parallel", "serving",
                        "throughput", "inference", "cuda", "triton"],
        "install_hint": "pip install vllm",
        "hw_requirements": "NVIDIA GPU (CUDA 12.1+), 推荐 24GB+ 显存",
    },
    "jax": {
        "display_name": "JAX",
        "tech_terms": ["jit", "grad", "vmap", "pmap", "xla", "tpu", "functional",
                        "array", "sharding", "mesh", "spmd"],
        "install_hint": "pip install jax jaxlib",
        "hw_requirements": "CPU/GPU/TPU；大规模训练推荐 TPU v4+",
    },
    "triton": {
        "display_name": "Triton",
        "tech_terms": ["kernel", "gpu", "cuda", "flash attention", "matmul",
                        "tile", "block", "warp", "sram", "autotune"],
        "install_hint": "pip install triton",
        "hw_requirements": "NVIDIA GPU (CUDA 11.4+), 需理解 GPU 架构",
    },
}

# 技术方向 → 关键词（用于可信度评估）
TOPIC_KEYWORDS = {
    "LLM 推理与服务": ["llm", "inference", "serving", "vllm", "throughput", "latency",
                       "batching", "kv cache", "pagedattention", "speculative decoding"],
    "训练框架与分布式": ["training", "distributed", "parallel", "pytorch", "jax", "tpu",
                       "gpu", "fsdp", "ddp", "deepspeed", "megatron"],
    "智能体与 RAG": ["agent", "rag", "retrieval", "tool use", "langchain", "planning",
                    "multi-agent", "deep research", "self-improving"],
    "多模态与视觉": ["multimodal", "vision", "image", "video", "diffusion",
                    "visual", "contrastive", "distillation", "spatial"],
    "NLP 与知识图谱": ["nlp", "text", "knowledge graph", "embedding", "ner",
                      "translation", "summarization", "language model"],
    "推理优化与量化": ["quantization", "pruning", "fp8", "int4", "awq", "gptq",
                     "kernel", "triton", "flash attention", "cuda"],
}


# ─────────────────────────────────────────────
# 数据加载层
# ─────────────────────────────────────────────

def load_framework_docs() -> dict:
    """加载所有框架文档内容"""
    docs = {}
    if not GITHUB_DOCS_DIR.exists():
        return docs

    for f in GITHUB_DOCS_DIR.glob("*_README_中文.md"):
        # 提取框架名
        name = f.stem.replace("_README_中文", "")
        fw_key = name.replace("_", " ").lower().split()[0] if name else ""

        # 匹配框架映射
        matched_key = None
        for key in FRAMEWORK_TECH_MAP:
            if key in fw_key or fw_key in key:
                matched_key = key
                break

        if not matched_key:
            # 尝试更宽松的匹配
            for key in FRAMEWORK_TECH_MAP:
                if key in name.lower():
                    matched_key = key
                    break

        if not matched_key:
            continue

        try:
            content = f.read_text(encoding="utf-8", errors="ignore")
            docs[matched_key] = {
                "path": f,
                "content": content,
                "content_lower": content.lower(),
                "display_name": FRAMEWORK_TECH_MAP[matched_key]["display_name"],
            }
        except OSError:
            pass

    return docs


def load_papers() -> list:
    """
    加载所有论文内容，支持两种目录结构：
      1. 日期结构: 论文库/YYYY-MM-DD/*.md
      2. 模型结构: 论文库/{model_id}/{paper_subdir}/paper.md
    """
    papers = []
    if not PAPERS_DIR.exists():
        return papers

    for sub_dir in sorted(PAPERS_DIR.iterdir()):
        if not sub_dir.is_dir() or sub_dir.name.startswith("."):
            continue

        dir_name = sub_dir.name

        # 模式 1: 日期结构 (YYYY-MM-DD)
        if re.match(r"\d{4}-\d{2}-\d{2}", dir_name):
            for f in sorted(sub_dir.glob("*.md")):
                paper = _load_single_paper(f, dir_name, f.stem)
                if paper:
                    papers.append(paper)

        # 模式 2: 模型结构 ({model_id}/{paper_subdir}/paper.md)
        else:
            for paper_subdir in sorted(sub_dir.iterdir()):
                if not paper_subdir.is_dir() or paper_subdir.name.startswith("."):
                    continue
                paper_md = paper_subdir / "paper.md"
                if paper_md.exists():
                    paper = _load_single_paper(paper_md, "", paper_subdir.name)
                    if paper:
                        paper["model_id"] = dir_name
                        papers.append(paper)

    return papers


def _load_single_paper(filepath: Path, date_str: str, arxiv_id_hint: str) -> dict:
    """加载单篇论文内容"""
    try:
        content = filepath.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None

    # 提取元数据
    title = ""
    for line in content.split("\n")[:5]:
        if line.startswith("# "):
            title = line[2:].strip()
            break

    abstract = ""
    m = re.search(r"## 英文摘要\s*\n\n(.+?)(?:\n\n## |\Z)", content, re.DOTALL)
    if m:
        abstract = m.group(1).strip()

    translated = ""
    m = re.search(r"## 中文翻译\s*\n\n(.+)", content, re.DOTALL)
    if m:
        translated = m.group(1).strip()

    # 提取评分
    scores = None
    m = re.search(r"新颖性.*?(\d+)/10.*?实用性.*?(\d+)/10.*?热度.*?(\d+)/10", content)
    if m:
        scores = {"novelty": int(m.group(1)), "practicality": int(m.group(2)),
                  "popularity": int(m.group(3))}

    # 提取代码仓库
    github_url = ""
    m = re.search(r"代码.*?\[.*?\]\((https://github\.com/[^\)]+)\)", content)
    if m:
        github_url = m.group(1)

    # 提取 arXiv ID（从表格或文件名）
    arxiv_id = arxiv_id_hint
    m = re.search(r"arXiv ID\s*\|\s*(\S+)", content)
    if m:
        arxiv_id = m.group(1).strip()

    return {
        "path": filepath,
        "title": title,
        "abstract": abstract,
        "abstract_lower": abstract.lower(),
        "translated": translated,
        "content": content,
        "content_lower": content.lower(),
        "arxiv_id": arxiv_id,
        "date": date_str,
        "scores": scores,
        "github_url": github_url,
    }


def load_rss_reports() -> list:
    """加载 RSS 报告内容"""
    reports = []
    if not RSS_DIR.exists():
        return reports

    for f in sorted(RSS_DIR.glob("*.md")):
        try:
            content = f.read_text(encoding="utf-8", errors="ignore")
            reports.append({
                "path": f,
                "content": content,
                "content_lower": content.lower(),
            })
        except OSError:
            pass

    return reports


# ─────────────────────────────────────────────
# AI 语义验证层
# ─────────────────────────────────────────────

def _init_ai():
    """初始化 AI 客户端，返回是否可用"""
    global _AI_CLIENT, _AI_API_KEY
    _AI_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not _AI_API_KEY:
        return False
    try:
        from openai import OpenAI
        _AI_CLIENT = OpenAI(api_key=_AI_API_KEY, base_url=BAILIAN_BASE_URL)
        return True
    except ImportError:
        return False


def _call_ai_json(prompt: str, system: str, max_tokens: int = 2000) -> dict:
    """调用百炼 API，期望返回 JSON"""
    try:
        resp = _AI_CLIENT.chat.completions.create(
            model=_AI_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content.strip()
        # 提取 JSON（兼容 markdown code block）
        m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", content, re.DOTALL)
        if m:
            content = m.group(1).strip()
        return json.loads(content)
    except Exception as e:
        print(f"    [WARN] AI 调用失败: {e}")
        return {}


def ai_verify_framework_papers(fw_key: str, fw_info: dict,
                                papers: list) -> list:
    """
    对单个框架，调用大模型批量判断其与所有论文的语义关联。
    返回关联对列表（与 verify_model_paper_links 返回格式一致）。
    """
    fw_config = FRAMEWORK_TECH_MAP.get(fw_key, {})
    display_name = fw_config.get("display_name", fw_key)

    # 构建论文摘要列表
    paper_summaries = []
    for i, p in enumerate(papers):
        abstract = p.get("abstract", "") or p.get("translated", "") or ""
        abstract_short = abstract[:500] if abstract else p["content"][:500]
        paper_summaries.append(
            f"[{i}] ID={p['arxiv_id']} | 标题: {p['title']}\n"
            f"    摘要片段: {abstract_short[:300]}"
        )

    # 框架描述（取文档前 800 字符作为上下文）
    fw_excerpt = fw_info["content"][:800]

    system = (
        "你是一个专业的 AI 技术分析师。你的任务是判断研究论文与开源框架之间的技术关联关系。\n"
        "请严格以 JSON 格式输出，不要包含任何其他文字。"
    )

    prompt = f"""## 框架信息
名称: {display_name}
核心技术: {', '.join(fw_config.get('tech_terms', []))}
文档片段:
{fw_excerpt}

## 待判断论文
{chr(10).join(paper_summaries)}

## 任务
对每篇论文，判断它与 {display_name} 框架是否存在技术关联。评估维度：
1. 论文是否直接引用或实现了该框架的功能？
2. 论文提出的方法是否与该框架的核心技术密切相关？
3. 论文的实验是否依赖该框架？

请输出 JSON 数组，每个元素包含：
- "paper_index": 论文编号（整数）
- "related": 是否相关（布尔值）
- "strength": 关联强度，"强" / "中" / "弱" / "无"
- "score": 关联评分 1-10
- "reason": 关联原因（一句话，中文）
- "tech_overlap": 技术重叠点列表（字符串数组）

只输出 related=true 的条目。如果没有相关论文，输出空数组 []。
直接输出 JSON，不要包裹在代码块中。"""

    result = _call_ai_json(prompt, system, max_tokens=3000)

    associations = []
    if not isinstance(result, list):
        # 可能返回了 dict 带 "associations" key
        if isinstance(result, dict):
            result = result.get("associations", []) or result.get("links", []) or []
        else:
            result = []

    for item in result:
        idx = item.get("paper_index", -1)
        if idx < 0 or idx >= len(papers):
            continue
        paper = papers[idx]
        strength = item.get("strength", "弱")
        score = item.get("score", 3)
        stars = 5 if strength == "强" else (3 if strength == "中" else 1)

        associations.append({
            "framework": display_name,
            "framework_key": fw_key,
            "paper_title": paper["title"],
            "paper_id": paper["arxiv_id"],
            "paper_path": str(paper["path"].relative_to(PROJECT_ROOT)),
            "fw_path": str(fw_info["path"].relative_to(PROJECT_ROOT)),
            "matched_terms": item.get("tech_overlap", []),
            "paper_keywords": [],
            "score": score,
            "strength": strength,
            "stars": stars,
            "ai_reason": item.get("reason", ""),
        })

    return associations


def ai_verify_dependency_chain(framework_docs: dict, papers: list,
                                rss_reports: list) -> dict:
    """
    调用大模型对每个技术方向进行语义级的来源覆盖度评估。
    """
    # 构建所有来源摘要
    paper_list = "\n".join(
        f"- [{p['arxiv_id']}] {p['title']}: {(p.get('abstract','') or p.get('translated','') or '')[:200]}"
        for p in papers
    )
    fw_list = "\n".join(
        f"- {info['display_name']}: {info['content'][:200]}"
        for info in framework_docs.values()
    )
    rss_list = "\n".join(
        f"- RSS报告: {r['content'][:200]}" for r in rss_reports
    )

    topics_desc = "\n".join(
        f"- {t}: 关键词 {', '.join(kws[:5])}"
        for t, kws in TOPIC_KEYWORDS.items()
    )

    system = "你是一个技术知识库分析师。请评估每个技术方向的来源覆盖度。严格以 JSON 格式输出。"

    prompt = f"""## 知识库内容摘要
### 论文（{len(papers)} 篇）
{paper_list}

### 框架文档（{len(framework_docs)} 个）
{fw_list}

### RSS 报告（{len(rss_reports)} 份）
{rss_list[:500] if rss_list else '（无）'}

## 待评估技术方向
{topics_desc}

## 任务
对每个技术方向，判断知识库中论文、框架文档、RSS 报告的覆盖情况。
输出 JSON 对象，key 为技术方向名称，value 包含：
- "paper_count": 相关论文数（整数）
- "framework_count": 相关框架数（整数）
- "rss_mentions": RSS 提及次数（整数）
- "sufficiency": "充分" / "部分" / "不足"
- "analysis": 一句话分析（中文）

直接输出 JSON。"""

    result = _call_ai_json(prompt, system, max_tokens=2000)
    return result if isinstance(result, dict) else {}


# ─────────────────────────────────────────────
# 验证层（关键词模式 — 作为 AI 不可用时的回退）
# ─────────────────────────────────────────────

def verify_model_paper_links(framework_docs: dict, papers: list) -> list:
    """
    验证模型-论文关联。
    AI 模式：调用大模型进行语义判断（默认）。
    关键词模式：基于术语匹配（--no-ai 回退）。
    """
    if _AI_MODE and _AI_CLIENT:
        return _ai_verify_all(framework_docs, papers)
    return _keyword_verify(framework_docs, papers)


def _ai_verify_all(framework_docs: dict, papers: list) -> list:
    """AI 模式：逐框架调用大模型判断关联"""
    all_associations = []
    total = len(framework_docs)

    for idx, (fw_key, fw_info) in enumerate(framework_docs.items(), 1):
        display = FRAMEWORK_TECH_MAP.get(fw_key, {}).get("display_name", fw_key)
        print(f"    [{idx}/{total}] AI 验证: {display} <-> {len(papers)} 篇论文...")

        assocs = ai_verify_framework_papers(fw_key, fw_info, papers)
        all_associations.extend(assocs)
        print(f"           -> 发现 {len(assocs)} 个关联")

    all_associations.sort(key=lambda x: -x["score"])
    return all_associations


def _keyword_verify(framework_docs: dict, papers: list) -> list:
    """关键词模式：基于术语匹配（回退方案）"""
    associations = []

    for fw_key, fw_info in framework_docs.items():
        fw_config = FRAMEWORK_TECH_MAP.get(fw_key, {})
        fw_terms = fw_config.get("tech_terms", [])

        for paper in papers:
            matched_terms = []
            for term in fw_terms:
                if term.lower() in paper["content_lower"]:
                    matched_terms.append(term)

            paper_keywords = set()
            title_words = set(re.findall(r"[a-zA-Z]{4,}", paper["title"]))
            for w in title_words:
                if w.lower() in fw_info["content_lower"]:
                    paper_keywords.add(w)

            term_overlap = len(matched_terms)
            title_overlap = len(paper_keywords)
            total_score = term_overlap * 2 + title_overlap

            if total_score > 0:
                if total_score >= 8:
                    strength = "强"
                    stars = 5
                elif total_score >= 4:
                    strength = "中"
                    stars = 3
                else:
                    strength = "弱"
                    stars = 1

                associations.append({
                    "framework": fw_config["display_name"],
                    "framework_key": fw_key,
                    "paper_title": paper["title"],
                    "paper_id": paper["arxiv_id"],
                    "paper_path": str(paper["path"].relative_to(PROJECT_ROOT)),
                    "fw_path": str(fw_info["path"].relative_to(PROJECT_ROOT)),
                    "matched_terms": matched_terms,
                    "paper_keywords": list(paper_keywords),
                    "score": total_score,
                    "strength": strength,
                    "stars": stars,
                })

    associations.sort(key=lambda x: -x["score"])
    return associations


def check_dependency_chain(framework_docs: dict, papers: list, rss_reports: list) -> dict:
    """
    检查依赖链完整性。
    AI 模式：调用大模型进行语义级覆盖度评估。
    关键词模式：基于关键词统计（回退方案）。
    """
    if _AI_MODE and _AI_CLIENT:
        print(f"    AI 语义分析依赖链...")
        ai_result = ai_verify_dependency_chain(framework_docs, papers, rss_reports)
        if ai_result:
            # 合并 AI 分析结果与基础统计
            chain = _keyword_dependency_chain(framework_docs, papers, rss_reports)
            for topic, ai_info in ai_result.items():
                if topic in chain and isinstance(ai_info, dict):
                    # 用 AI 判断覆盖充分度
                    if "sufficiency" in ai_info:
                        chain[topic]["sufficiency"] = ai_info["sufficiency"]
                    if "analysis" in ai_info:
                        chain[topic]["analysis"] = ai_info["analysis"]
            return chain
    return _keyword_dependency_chain(framework_docs, papers, rss_reports)


def _keyword_dependency_chain(framework_docs: dict, papers: list, rss_reports: list) -> dict:
    """关键词模式依赖链检查（回退方案）"""
    chain = {}

    for topic, keywords in TOPIC_KEYWORDS.items():
        sources = {"papers": [], "frameworks": [], "rss_mentions": 0}

        for paper in papers:
            for kw in keywords:
                if kw.lower() in paper["content_lower"]:
                    sources["papers"].append(paper["title"][:50])
                    break

        for fw_key, fw_info in framework_docs.items():
            for kw in keywords:
                if kw.lower() in fw_info["content_lower"]:
                    sources["frameworks"].append(fw_info["display_name"])
                    break

        for report in rss_reports:
            for kw in keywords:
                if kw.lower() in report["content_lower"]:
                    sources["rss_mentions"] += 1
                    break

        total = len(sources["papers"]) + len(sources["frameworks"]) + sources["rss_mentions"]
        if total >= 5:
            sufficiency = "充分"
        elif total >= 2:
            sufficiency = "部分"
        else:
            sufficiency = "不足"

        chain[topic] = {
            "sources": sources,
            "paper_count": len(sources["papers"]),
            "framework_count": len(sources["frameworks"]),
            "rss_mentions": sources["rss_mentions"],
            "total": total,
            "sufficiency": sufficiency,
        }

    return chain


def assess_reproducibility(papers: list, framework_docs: dict) -> dict:
    """
    评估每个技术方向的可复现等级。
    """
    reproducibility = {}

    for topic, keywords in TOPIC_KEYWORDS.items():
        has_code = False
        has_paper = False
        has_concept = False
        code_repos = []
        install_hints = []

        # 检查论文是否有代码仓库
        for paper in papers:
            matched = any(kw.lower() in paper["content_lower"] for kw in keywords)
            if matched:
                if paper.get("github_url"):
                    has_code = True
                    code_repos.append(paper["github_url"])
                has_paper = True

        # 检查框架是否有安装说明
        for fw_key, fw_info in framework_docs.items():
            matched = any(kw.lower() in fw_info["content_lower"] for kw in keywords)
            if matched:
                fw_config = FRAMEWORK_TECH_MAP.get(fw_key, {})
                if fw_config.get("install_hint"):
                    install_hints.append(fw_config["install_hint"])
                has_concept = True

        # 可复现等级
        if has_code and install_hints:
            level = "可复现（有代码+安装指南）"
            grade = "A"
        elif has_code:
            level = "部分可复现（有代码仓库）"
            grade = "B"
        elif has_paper:
            level = "理论可复现（仅有论文描述）"
            grade = "C"
        elif has_concept:
            level = "概念级（仅框架文档提及）"
            grade = "D"
        else:
            level = "无来源支撑"
            grade = "F"

        reproducibility[topic] = {
            "level": level,
            "grade": grade,
            "code_repos": code_repos,
            "install_hints": install_hints,
        }

    return reproducibility


# ─────────────────────────────────────────────
# 报告生成层
# ─────────────────────────────────────────────

def generate_verify_report(associations: list, chain: dict,
                           framework_docs: dict, papers: list) -> str:
    """生成勾稽验证报告"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mode_str = "AI 语义验证" if _AI_MODE else "关键词匹配"

    lines = [
        "# 大模型与论文勾稽验证报告",
        "",
        f"> 生成时间: {now}",
        f"> 验证模式: {mode_str}",
        f"> 验证框架: {len(framework_docs)} 个",
        f"> 验证论文: {len(papers)} 篇",
        f"> 发现关联: {len(associations)} 对",
        "",
        "---",
        "",
        "## 一、模型-论文关联验证",
        "",
        "| 框架 | 论文 | 关联强度 | 评分 | 关联原因 | 来源追溯 |",
        "|------|------|:--------:|:----:|----------|----------|",
    ]

    for a in associations:
        fw = a["framework"]
        title = a["paper_title"][:40]
        strength = f"{a['strength']}（{'*' * a['stars']}）"
        score = a["score"]
        reason = a.get("ai_reason", "") or ", ".join(a["matched_terms"][:3])
        reason = reason[:40] if reason else "—"
        trace = f"论文[{a['paper_id']}] <-> 框架文档"
        lines.append(f"| {fw} | {title} | {strength} | {score}/10 | {reason} | {trace} |")

    # 统计
    strong = sum(1 for a in associations if a["strength"] == "强")
    medium = sum(1 for a in associations if a["strength"] == "中")
    weak = sum(1 for a in associations if a["strength"] == "弱")

    lines.extend([
        "",
        f"**统计**: 强关联 {strong} 对 | 中关联 {medium} 对 | 弱关联 {weak} 对",
        "",
        "---",
        "",
        "## 二、依赖链完整性检查",
        "",
        "| 技术方向 | 论文覆盖 | 框架覆盖 | RSS提及 | 充分度 |",
        "|----------|:--------:|:--------:|:------:|:------:|",
    ])

    for topic, info in chain.items():
        lines.append(f"| {topic} | {info['paper_count']} 篇 | "
                      f"{info['framework_count']} 个 | {info['rss_mentions']} 次 | "
                      f"**{info['sufficiency']}** |")

    lines.extend([
        "",
        "---",
        "",
        "## 三、关联详情与来源追溯",
        "",
    ])

    # 只展示中强关联的详情
    for a in associations:
        if a["strength"] in ("强", "中"):
            lines.append(f"### {a['framework']} <-> {a['paper_title'][:50]}")
            lines.append("")
            lines.append(f"- **关联强度**: {a['strength']}（评分 {a['score']}/10）")
            reason = a.get("ai_reason", "")
            if reason:
                lines.append(f"- **AI 分析**: {reason}")
            if a["matched_terms"]:
                lines.append(f"- **技术重叠**: {', '.join(a['matched_terms'])}")
            if a["paper_keywords"]:
                lines.append(f"- **论文中提及的框架概念**: {', '.join(a['paper_keywords'][:5])}")
            lines.append(f"- **论文路径**: [{a['paper_id']}]({a['paper_path']})")
            lines.append(f"- **框架路径**: [{a['framework']}]({a['fw_path']})")
            lines.append("")

    # 缺失关联提示
    lines.extend([
        "---",
        "",
        "## 四、缺失关联与改进建议",
        "",
    ])

    # 检查哪些框架没有与任何论文建立关联
    linked_fws = set(a["framework_key"] for a in associations)
    for fw_key, fw_info in framework_docs.items():
        if fw_key not in linked_fws:
            lines.append(f"- **{fw_info['display_name']}**: 当前无论文关联，"
                          f"建议补充相关领域论文以丰富博客素材深度")

    # 检查哪些论文没有与任何框架建立关联
    linked_papers = set(a["paper_id"] for a in associations)
    for paper in papers:
        if paper["arxiv_id"] not in linked_papers:
            lines.append(f"- **{paper['title'][:50]}**: 未与任何框架文档建立关联，"
                          f"可能属于独立研究方向或需补充对应框架文档")

    lines.extend([
        "",
        "---",
        "",
        "*本报告由 `verify_crossref.py` 自动生成。*",
    ])

    return "\n".join(lines)


def generate_credibility_report(chain: dict, reproducibility: dict,
                                 framework_docs: dict, papers: list) -> str:
    """生成博客素材可信度评估报告"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# 博客素材可信度评估",
        "",
        f"> 评估时间: {now}",
        f"> 评估维度: {len(TOPIC_KEYWORDS)} 个技术方向",
        "",
        "---",
        "",
        "## 综合评估",
        "",
        "| 技术方向 | 来源充分度 | 可复现等级 | 论文数 | 框架数 | 推荐优先级 |",
        "|----------|:----------:|:----------:|:------:|:------:|:----------:|",
    ]

    # 计算推荐优先级
    priorities = {}
    for topic in TOPIC_KEYWORDS:
        c = chain.get(topic, {})
        r = reproducibility.get(topic, {})
        sufficiency_score = {"充分": 3, "部分": 2, "不足": 1}.get(c.get("sufficiency", ""), 0)
        reproducibility_score = {"A": 4, "B": 3, "C": 2, "D": 1, "F": 0}.get(r.get("grade", "F"), 0)
        total = sufficiency_score + reproducibility_score
        if total >= 5:
            priority = "P0 — 优先撰写"
        elif total >= 3:
            priority = "P1 — 可以撰写"
        else:
            priority = "P2 — 建议补充素材"
        priorities[topic] = (priority, total)

    for topic in sorted(TOPIC_KEYWORDS.keys(), key=lambda t: -priorities[t][1]):
        c = chain.get(topic, {})
        r = reproducibility.get(topic, {})
        priority = priorities[topic][0]
        lines.append(f"| {topic} | {c.get('sufficiency', '—')} | {r.get('grade', '—')} | "
                      f"{c.get('paper_count', 0)} | {c.get('framework_count', 0)} | {priority} |")

    lines.extend([
        "",
        "---",
        "",
        "## 各方向详细评估",
        "",
    ])

    for topic in sorted(TOPIC_KEYWORDS.keys(), key=lambda t: -priorities[t][1]):
        c = chain.get(topic, {})
        r = reproducibility.get(topic, {})
        priority, score = priorities[topic]

        lines.append(f"### {topic}")
        lines.append("")
        lines.append(f"- **来源充分度**: {c.get('sufficiency', '—')}（论文 {c.get('paper_count', 0)} 篇 + "
                      f"框架 {c.get('framework_count', 0)} 个 + RSS {c.get('rss_mentions', 0)} 次）")
        lines.append(f"- **可复现等级**: {r.get('level', '—')}")
        lines.append(f"- **推荐优先级**: {priority}")

        if r.get("code_repos"):
            lines.append(f"- **可用代码仓库**:")
            for repo in r["code_repos"]:
                lines.append(f"  - {repo}")
        if r.get("install_hints"):
            lines.append(f"- **安装命令**:")
            for hint in r["install_hints"]:
                lines.append(f"  - `{hint}`")
        lines.append("")

    lines.extend([
        "---",
        "",
        "*本报告由 `verify_crossref.py` 自动生成。*",
    ])

    return "\n".join(lines)


def generate_deploy_doc(framework_docs: dict, papers: list,
                        reproducibility: dict) -> str:
    """生成环境配置与部署文档"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# 环境配置与部署指南",
        "",
        f"> 生成时间: {now}",
        f"> 覆盖框架: {len(framework_docs)} 个",
        "",
        "---",
        "",
        "## 一、通用环境准备",
        "",
        "```bash",
        "# 推荐 Python 版本",
        "python --version  # 需 >= 3.10",
        "",
        "# 创建虚拟环境",
        "python -m venv .venv",
        "source .venv/bin/activate  # Linux/Mac",
        "# .venv\\Scripts\\activate  # Windows",
        "",
        "# 升级 pip",
        "pip install --upgrade pip",
        "```",
        "",
        "---",
        "",
        "## 二、各框架安装与验证",
        "",
    ]

    for fw_key, fw_info in framework_docs.items():
        config = FRAMEWORK_TECH_MAP.get(fw_key, {})
        display = config.get("display_name", fw_key)
        install = config.get("install_hint", "pip install " + fw_key)
        hw = config.get("hw_requirements", "无特殊要求")

        lines.append(f"### {display}")
        lines.append("")
        lines.append(f"**硬件要求**: {hw}")
        lines.append("")
        lines.append("**安装命令**:")
        lines.append(f"```bash")
        lines.append(install)
        lines.append(f"```")
        lines.append("")

        # 快速验证命令
        lines.append("**验证安装**:")
        lines.append(f"```bash")
        if fw_key == "pytorch":
            lines.append("python -c \"import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')\"")
        elif fw_key == "transformers":
            lines.append("python -c \"import transformers; print(f'Transformers {transformers.__version__}')\"")
        elif fw_key == "langchain":
            lines.append("python -c \"import langchain; print(f'LangChain {langchain.__version__}')\"")
        elif fw_key == "vllm":
            lines.append("python -c \"import vllm; print(f'vLLM {vllm.__version__}')\"")
        elif fw_key == "jax":
            lines.append("python -c \"import jax; print(f'JAX {jax.__version__}, Devices: {jax.devices()}')\"")
        elif fw_key == "triton":
            lines.append("python -c \"import triton; print(f'Triton {triton.__version__}')\"")
        else:
            lines.append(f"python -c \"import {fw_key}; print('OK')\"")
        lines.append(f"```")
        lines.append("")

        # 最小复现代码片段（如果有相关论文）
        related_papers = [p for p in papers
                          if any(t.lower() in p["content_lower"]
                                 for t in config.get("tech_terms", [])[:3])]
        if related_papers:
            lines.append("**相关论文**:")
            for p in related_papers[:2]:
                lines.append(f"- [{p['title'][:50]}]({p['path'].relative_to(PROJECT_ROOT)})")
            lines.append("")

        lines.append("---")
        lines.append("")

    # 一键安装全部
    lines.extend([
        "## 三、一键安装全部依赖",
        "",
        "```bash",
        "# 安装所有框架（根据硬件条件选择性安装）",
    ])
    for fw_key in framework_docs:
        config = FRAMEWORK_TECH_MAP.get(fw_key, {})
        install = config.get("install_hint", "")
        if install:
            lines.append(f"# {config.get('display_name', fw_key)}")
            lines.append(install)
            lines.append("")
    lines.append("```")
    lines.append("")

    lines.extend([
        "---",
        "",
        "*本文档由 `verify_crossref.py` 自动生成，基于框架文档中的依赖声明与论文实验设置。*",
    ])

    return "\n".join(lines)


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

def cmd_verify():
    """执行勾稽验证"""
    print()
    print("=" * 56)
    print("  勾稽验证")
    print("=" * 56)
    start = time.time()

    # 初始化 AI
    global _AI_MODE
    if _AI_MODE:
        if _init_ai():
            print(f"\n  [AI] 大模型语义验证模式（{_AI_MODEL}）")
        else:
            _AI_MODE = False
            print(f"\n  [AI] DASHSCOPE_API_KEY 未设置，回退到关键词模式")
    else:
        print(f"\n  [AI] 关键词匹配模式（--no-ai）")

    # 加载数据
    print("\n  [加载] 知识库数据...")
    fw_docs = load_framework_docs()
    print(f"    框架文档: {len(fw_docs)} 个")
    papers = load_papers()
    print(f"    研究论文: {len(papers)} 篇")
    rss = load_rss_reports()
    print(f"    RSS 报告: {len(rss)} 份")

    # 验证关联
    print(f"\n  [验证] 模型-论文关联...")
    associations = verify_model_paper_links(fw_docs, papers)
    strong = sum(1 for a in associations if a["strength"] == "强")
    print(f"    发现关联: {len(associations)} 对（强 {strong}）")

    # 依赖链
    print(f"\n  [检查] 依赖链完整性...")
    chain = check_dependency_chain(fw_docs, papers, rss)
    for topic, info in chain.items():
        analysis = info.get("analysis", "")
        suffix = f" — {analysis}" if analysis else ""
        print(f"    {topic}: {info['sufficiency']}（{info.get('total', 0)} 个来源）{suffix}")

    # 生成报告
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    report = generate_verify_report(associations, chain, fw_docs, papers)
    report_path = VERIFY_DIR / "勾稽验证报告.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\n  [SAVED] {report_path.name}")

    elapsed = time.time() - start
    mode_str = "AI语义" if _AI_MODE else "关键词"
    print(f"\n  验证完成 | 模式: {mode_str} | 耗时: {elapsed:.1f}s")
    print()


def cmd_credibility():
    """博客素材可信度评估"""
    print()
    print("=" * 56)
    print("  博客素材可信度评估")
    print("=" * 56)
    start = time.time()

    fw_docs = load_framework_docs()
    papers = load_papers()
    rss = load_rss_reports()

    chain = check_dependency_chain(fw_docs, papers, rss)
    repro = assess_reproducibility(papers, fw_docs)

    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    report = generate_credibility_report(chain, repro, fw_docs, papers)
    report_path = VERIFY_DIR / "博客素材可信度评估.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\n  [SAVED] {report_path.name}")

    elapsed = time.time() - start
    print(f"  评估完成 | 耗时: {elapsed:.1f}s")
    print()


def cmd_deploy():
    """生成环境配置与部署文档"""
    print()
    print("=" * 56)
    print("  环境配置与部署文档生成")
    print("=" * 56)
    start = time.time()

    fw_docs = load_framework_docs()
    papers = load_papers()
    repro = assess_reproducibility(papers, fw_docs)

    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    doc = generate_deploy_doc(fw_docs, papers, repro)
    doc_path = VERIFY_DIR / "环境配置与部署指南.md"
    doc_path.write_text(doc, encoding="utf-8")
    print(f"\n  [SAVED] {doc_path.name}")

    elapsed = time.time() - start
    print(f"  生成完成 | 耗时: {elapsed:.1f}s")
    print()


def main():
    global _AI_MODE

    if len(sys.argv) < 2:
        print("用法: python verify_crossref.py <command> [选项]")
        print()
        print("命令:")
        print("  verify       勾稽验证（模型-论文关联 + 依赖链检查）")
        print("  credibility  博客素材可信度评估")
        print("  deploy       生成环境配置与部署文档")
        print("  all          执行全部验证并生成所有产物")
        print()
        print("选项:")
        print("  --no-ai      使用关键词匹配模式（不调用大模型）")
        print("  --model M    指定大模型（默认 qwen-plus）")
        return

    command = sys.argv[1].lower()

    # 解析选项
    for arg in sys.argv[2:]:
        if arg == "--no-ai":
            _AI_MODE = False
        elif arg == "--model" and len(sys.argv) > sys.argv.index(arg) + 1:
            _AI_MODEL = sys.argv[sys.argv.index(arg) + 1]

    if command == "verify":
        cmd_verify()
    elif command == "credibility":
        cmd_credibility()
    elif command == "deploy":
        cmd_deploy()
    elif command == "all":
        cmd_verify()
        cmd_credibility()
        cmd_deploy()
    else:
        print(f"未知命令: {command}")
        print("可用命令: verify, credibility, deploy, all")


if __name__ == "__main__":
    main()
