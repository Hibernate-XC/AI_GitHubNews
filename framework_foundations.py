#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
框架理论基石论文关联构建工具

功能：
  1. 为每个核心框架识别其背后的理论基石论文（如 vLLM → PagedAttention）
  2. 调用百炼 API 生成结构化的原理说明（核心方法、实现位置、性能指标）
  3. 检查论文库中高分论文是否已被框架实现，建立双向关联
  4. 输出模型-论文关联图谱（Markdown + JSON 双格式）

依赖：Python 标准库 + openai

用法：
  python framework_foundations.py build      # 构建框架-理论论文关联图谱
  python framework_foundations.py crosscheck # 双向关联检查（高分论文 ↔ 框架）
  python framework_foundations.py all        # 执行全部关联构建
"""

import os
import re
import sys
import json
import time
from datetime import datetime
from pathlib import Path

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent.resolve()
KB_DIR = PROJECT_ROOT / "知识库"
GITHUB_DOCS_DIR = PROJECT_ROOT / "GitHub文档"
PAPERS_DIR = PROJECT_ROOT / "论文库"
OUTPUT_DIR = PROJECT_ROOT / "勾稽验证"

# 百炼 API
BAILIAN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-plus"

# ─────────────────────────────────────────────
# 框架 → 理论基石论文种子映射（人工 curated）
# ─────────────────────────────────────────────

FRAMEWORK_FOUNDATION_SEEDS = {
    "pytorch": {
        "display_name": "PyTorch",
        "foundational_papers": [
            {
                "title": "PyTorch: An Imperative Style, High-Performance Deep Learning Library",
                "arxiv_id": "1912.01703",
                "year": 2019,
                "authors": "Paszke et al.",
                "seed_contribution": "定义了 PyTorch 的核心架构：动态计算图（autograd）、即时执行模式、高效 GPU 内存管理",
            },
        ],
        "extended_papers": [
            {
                "title": "Automatic Differentiation in PyTorch",
                "arxiv_id": None,
                "year": 2017,
                "authors": "Paszke et al.",
                "seed_contribution": "Autograd 自动微分引擎的原始设计",
            },
            {
                "title": "PyTorch Distributed: Experiences on Accelerating Data Parallel Training",
                "arxiv_id": "1912.01703",
                "year": 2019,
                "authors": "Li et al.",
                "seed_contribution": "DDP 数据并行训练框架的设计与优化",
            },
        ],
    },
    "transformers": {
        "display_name": "HuggingFace Transformers",
        "foundational_papers": [
            {
                "title": "Attention Is All You Need",
                "arxiv_id": "1706.03762",
                "year": 2017,
                "authors": "Vaswani et al.",
                "seed_contribution": "Transformer 架构原始论文，自注意力机制的核心设计",
            },
            {
                "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
                "arxiv_id": "1810.04805",
                "year": 2018,
                "authors": "Devlin et al.",
                "seed_contribution": "预训练语言模型范式，Transformers 库最核心的模型实现",
            },
            {
                "title": "GPT: Improving Language Understanding by Generative Pre-Training",
                "arxiv_id": None,
                "year": 2018,
                "authors": "Radford et al.",
                "seed_contribution": "生成式预训练范式，GPT 系列模型的起点",
            },
        ],
        "extended_papers": [
            {
                "title": "LoRA: Low-Rank Adaptation of Large Language Models",
                "arxiv_id": "2106.09685",
                "year": 2021,
                "authors": "Hu et al.",
                "seed_contribution": "参数高效微调方法，Transformers 库 PEFT 模块的核心理论",
            },
        ],
    },
    "vllm": {
        "display_name": "vLLM",
        "foundational_papers": [
            {
                "title": "Efficient Memory Management for Large Language Model Serving with PagedAttention",
                "arxiv_id": "2309.06180",
                "year": 2023,
                "authors": "Kwon et al.",
                "seed_contribution": "PagedAttention 核心算法：将 KV Cache 分页管理，大幅提升 GPU 内存利用率和吞吐量",
            },
        ],
        "extended_papers": [
            {
                "title": "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
                "arxiv_id": "2205.14135",
                "year": 2022,
                "authors": "Dao et al.",
                "seed_contribution": "IO 感知的注意力计算，vLLM 底层注意力加速的关键技术",
            },
            {
                "title": "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning",
                "arxiv_id": "2307.08691",
                "year": 2023,
                "authors": "Dao",
                "seed_contribution": "FlashAttention 改进版，进一步提升并行效率",
            },
            {
                "title": "Orca: A Distributed Serving System for Transformer-Based Generative Models",
                "arxiv_id": "2207.05173",
                "year": 2022,
                "authors": "Yu et al.",
                "seed_contribution": "Continuous Batching 调度策略的原始论文",
            },
        ],
    },
    "jax": {
        "display_name": "JAX",
        "foundational_papers": [
            {
                "title": "JAX: Composable Transformations of Python Programs",
                "arxiv_id": None,
                "year": 2018,
                "authors": "Frostig et al.",
                "seed_contribution": "JAX 核心设计：jit/vmap/grad/pmap 四大变换的函数式编程范式",
            },
        ],
        "extended_papers": [
            {
                "title": "XLA: Optimizing Compiler for Machine Learning",
                "arxiv_id": None,
                "year": 2017,
                "authors": "Google",
                "seed_contribution": "JAX 底层编译器 XLA 的设计原理",
            },
            {
                "title": "SPMD (Single Program Multiple Data) Multi-Array Sharding in JAX",
                "arxiv_id": None,
                "year": 2023,
                "authors": "Google",
                "seed_contribution": "JAX 分布式分片策略的理论基础",
            },
        ],
    },
    "triton": {
        "display_name": "Triton",
        "foundational_papers": [
            {
                "title": "Triton: An Intermediate Language and Compiler for Tiled and Block-Structured Computations",
                "arxiv_id": None,
                "year": 2019,
                "authors": "Tillet et al.",
                "seed_contribution": "Triton 语言与编译器原始论文：从 Python 到 GPU 代码的自动优化",
            },
        ],
        "extended_papers": [
            {
                "title": "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
                "arxiv_id": "2205.14135",
                "year": 2022,
                "authors": "Dao et al.",
                "seed_contribution": "FlashAttention 使用 Triton 实现，是 Triton 最知名的应用案例",
            },
        ],
    },
    "langchain": {
        "display_name": "LangChain",
        "foundational_papers": [
            {
                "title": "ReAct: Synergizing Reasoning and Acting in Language Models",
                "arxiv_id": "2210.03629",
                "year": 2022,
                "authors": "Yao et al.",
                "seed_contribution": "Agent 推理-行动循环范式，LangChain Agent 模块的理论基石",
            },
            {
                "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                "arxiv_id": "2005.11401",
                "year": 2020,
                "authors": "Lewis et al.",
                "seed_contribution": "RAG 架构原始论文，LangChain 检索增强生成链的理论基础",
            },
        ],
        "extended_papers": [
            {
                "title": "Toolformer: Language Models Can Teach Themselves to Use Tools",
                "arxiv_id": "2302.04761",
                "year": 2023,
                "authors": "Schick et al.",
                "seed_contribution": "工具调用范式，LangChain Tool 模块的理论支撑",
            },
            {
                "title": "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
                "arxiv_id": "2201.11903",
                "year": 2022,
                "authors": "Wei et al.",
                "seed_contribution": "思维链推理，LangChain 链式推理设计的理论基础",
            },
        ],
    },
}


# ─────────────────────────────────────────────
# AI 调用层
# ─────────────────────────────────────────────

def _get_ai_client():
    """获取 AI 客户端"""
    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        return None, None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key, base_url=BAILIAN_BASE_URL)
        return client, api_key
    except ImportError:
        return None, None


def _call_ai_json(client, prompt, system, max_tokens=3000):
    """调用百炼 API，期望返回 JSON"""
    try:
        resp = client.chat.completions.create(
            model=DEFAULT_MODEL,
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


# ─────────────────────────────────────────────
# 数据加载层
# ─────────────────────────────────────────────

def load_framework_doc_content(fw_key: str) -> str:
    """加载框架文档内容"""
    if not GITHUB_DOCS_DIR.exists():
        return ""
    for f in GITHUB_DOCS_DIR.glob(f"*{fw_key}*README*中文*.md"):
        try:
            return f.read_text(encoding="utf-8", errors="ignore")[:2000]
        except OSError:
            pass
    # 尝试原文
    for f in GITHUB_DOCS_DIR.glob(f"*{fw_key}*README*原文*.md"):
        try:
            return f.read_text(encoding="utf-8", errors="ignore")[:2000]
        except OSError:
            pass
    return ""


def load_high_score_papers() -> list:
    """
    加载论文库中高分论文（评分 >= 8），支持两种目录结构：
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
                paper = _check_high_score_paper(f, dir_name, f.stem)
                if paper:
                    papers.append(paper)

        # 模式 2: 模型结构
        else:
            for paper_subdir in sorted(sub_dir.iterdir()):
                if not paper_subdir.is_dir() or paper_subdir.name.startswith("."):
                    continue
                paper_md = paper_subdir / "paper.md"
                if paper_md.exists():
                    paper = _check_high_score_paper(paper_md, "", paper_subdir.name)
                    if paper:
                        papers.append(paper)

    return papers


def _check_high_score_paper(filepath: Path, date_str: str, arxiv_id_hint: str) -> dict:
    """检查单篇论文是否为高分论文，若是则返回论文数据"""
    try:
        content = filepath.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None

    # 提取评分
    m = re.search(r"新颖性.*?(\d+)/10.*?实用性.*?(\d+)/10.*?热度.*?(\d+)/10", content)
    if not m:
        return None
    scores = {"novelty": int(m.group(1)), "practicality": int(m.group(2)),
              "popularity": int(m.group(3))}
    avg = (scores["novelty"] + scores["practicality"] + scores["popularity"]) / 3
    if avg < 8:
        return None

    # 提取标题
    title = ""
    for line in content.split("\n")[:5]:
        if line.startswith("# "):
            title = line[2:].strip()
            break

    # 提取摘要
    abstract = ""
    m2 = re.search(r"## 英文摘要\s*\n\n(.+?)(?:\n\n## |\Z)", content, re.DOTALL)
    if m2:
        abstract = m2.group(1).strip()

    # 提取一句话总结
    summary = ""
    m3 = re.search(r"\*\*一句话总结\*\*:\s*(.+)", content)
    if m3:
        summary = m3.group(1).strip()

    # 提取 arXiv ID
    arxiv_id = arxiv_id_hint
    m4 = re.search(r"arXiv ID\s*\|\s*(\S+)", content)
    if m4:
        arxiv_id = m4.group(1).strip()

    return {
        "path": filepath,
        "title": title,
        "abstract": abstract,
        "summary": summary,
        "content": content,
        "content_lower": content.lower(),
        "arxiv_id": arxiv_id,
        "date": date_str,
        "scores": scores,
        "avg_score": avg,
    }


# ─────────────────────────────────────────────
# 核心逻辑层
# ─────────────────────────────────────────────

def build_framework_foundations(client) -> dict:
    """
    为每个框架构建理论基石论文关联。
    返回结构化数据。
    """
    results = {}

    for fw_key, seed_info in FRAMEWORK_FOUNDATION_SEEDS.items():
        display_name = seed_info["display_name"]
        print(f"\n  [{fw_key}] {display_name}")

        # 加载框架文档内容
        fw_content = load_framework_doc_content(fw_key)
        if fw_content:
            print(f"    框架文档: {len(fw_content)} 字符")
        else:
            print(f"    框架文档: 未找到")

        all_papers = []

        # 处理种子论文
        for paper in seed_info.get("foundational_papers", []):
            paper_data = dict(paper)
            paper_data["relation_type"] = "理论基石"
            all_papers.append(paper_data)

        for paper in seed_info.get("extended_papers", []):
            paper_data = dict(paper)
            paper_data["relation_type"] = "技术扩展"
            all_papers.append(paper_data)

        # AI 增强：为每篇论文生成详细的原理说明
        if client:
            for paper_data in all_papers:
                print(f"    AI 分析: {paper_data['title'][:50]}...")
                enrichment = _ai_enrich_paper(client, paper_data, display_name, fw_content)
                paper_data.update(enrichment)
        else:
            # 无 AI 时使用种子数据
            for paper_data in all_papers:
                paper_data["implementation_location"] = "—（需 AI 分析）"
                paper_data["performance_metrics"] = "—（需 AI 分析）"
                paper_data["tech_correspondence"] = paper_data.get("seed_contribution", "—")

        results[fw_key] = {
            "display_name": display_name,
            "papers": all_papers,
            "has_framework_doc": bool(fw_content),
        }

        print(f"    关联论文: {len(all_papers)} 篇")

    return results


def _ai_enrich_paper(client, paper: dict, fw_name: str, fw_content: str) -> dict:
    """调用 AI 为单篇论文生成详细原理说明"""
    system = "你是一个 AI 技术分析师。请分析论文与框架之间的技术对应关系。严格以 JSON 格式输出。"

    prompt = f"""## 框架: {fw_name}
{"框架文档片段: " + fw_content[:600] if fw_content else "（无框架文档）"}

## 论文
标题: {paper['title']}
arXiv ID: {paper.get('arxiv_id', 'N/A')}
已知贡献: {paper.get('seed_contribution', '')}

## 任务
请分析这篇论文与 {fw_name} 框架的技术对应关系，输出 JSON：
{{
    "implementation_location": "该方法在框架中的具体实现位置或功能模块（如：vLLM 的 BlockAllocator 类）",
    "performance_metrics": "关键性能指标或技术优势的量化描述（如：吞吐量提升 2-4 倍，内存占用降低 50%）",
    "tech_correspondence": "论文核心方法与框架功能的详细技术对应说明（2-3句话）",
    "blog_quote_suggestion": "博客撰写时的引用建议（一句话，说明如何引用此关联来增强可信度）"
}}

直接输出 JSON。"""

    result = _call_ai_json(client, prompt, system, max_tokens=1500)
    return result if isinstance(result, dict) else {}


def crosscheck_papers_with_frameworks(foundations: dict, high_score_papers: list,
                                       client) -> list:
    """
    双向关联检查：论文库中的高分论文是否已被某个框架实现或引用。
    """
    cross_links = []

    if not high_score_papers:
        print("    论文库中无高分论文（评分 >= 8）")
        return cross_links

    print(f"    高分论文: {len(high_score_papers)} 篇")

    for paper in high_score_papers:
        print(f"\n  检查: {paper['title'][:50]}...")

        # 先做关键词预筛
        matched_fws = []
        paper_lower = paper["content_lower"]

        for fw_key, fw_info in foundations.items():
            # 检查论文是否提及框架名称或相关术语
            fw_name_lower = fw_info["display_name"].lower()
            seed_terms = []
            for p in FRAMEWORK_FOUNDATION_SEEDS.get(fw_key, {}).get("foundational_papers", []):
                seed_terms.extend(re.findall(r"[a-zA-Z]{4,}", p.get("title", "")))
            seed_terms.extend(re.findall(r"[a-zA-Z]{4,}", fw_name_lower))

            match_count = sum(1 for t in seed_terms if t.lower() in paper_lower)
            if match_count >= 2:
                matched_fws.append(fw_key)

        if matched_fws:
            # AI 确认关联
            if client:
                for fw_key in matched_fws:
                    fw_name = foundations[fw_key]["display_name"]
                    print(f"    AI 验证: {paper['title'][:40]} <-> {fw_name}")
                    ai_result = _ai_crosscheck_paper_framework(client, paper, fw_name)
                    if ai_result.get("related", False):
                        cross_links.append({
                            "paper_title": paper["title"],
                            "paper_id": paper["arxiv_id"],
                            "paper_path": str(paper["path"].relative_to(PROJECT_ROOT)),
                            "paper_avg_score": paper["avg_score"],
                            "framework": fw_name,
                            "framework_key": fw_key,
                            "relation_desc": ai_result.get("relation_desc", ""),
                            "implementation_status": ai_result.get("implementation_status", ""),
                        })
            else:
                for fw_key in matched_fws:
                    cross_links.append({
                        "paper_title": paper["title"],
                        "paper_id": paper["arxiv_id"],
                        "paper_path": str(paper["path"].relative_to(PROJECT_ROOT)),
                        "paper_avg_score": paper["avg_score"],
                        "framework": foundations[fw_key]["display_name"],
                        "framework_key": fw_key,
                        "relation_desc": "关键词匹配（需 AI 确认）",
                        "implementation_status": "待确认",
                    })
        else:
            print(f"    无框架匹配")

    return cross_links


def _ai_crosscheck_paper_framework(client, paper: dict, fw_name: str) -> dict:
    """AI 判断论文方法是否已被框架实现"""
    system = "你是一个 AI 技术分析师。请判断论文的核心方法是否已被指定框架实现或引用。严格以 JSON 格式输出。"

    prompt = f"""## 论文
标题: {paper['title']}
摘要: {paper['abstract'][:500]}
一句话总结: {paper.get('summary', '')}

## 框架: {fw_name}

## 任务
判断这篇论文的核心方法是否已被 {fw_name} 框架实现或引用。
输出 JSON：
{{
    "related": true/false,
    "relation_desc": "关联说明（一句话，中文）",
    "implementation_status": "已实现 / 部分实现 / 理论引用 / 未实现"
}}

直接输出 JSON。"""

    result = _call_ai_json(client, prompt, system, max_tokens=800)
    return result if isinstance(result, dict) else {"related": False}


# ─────────────────────────────────────────────
# 报告生成层
# ─────────────────────────────────────────────

def generate_foundations_report(foundations: dict, cross_links: list) -> str:
    """生成模型-论文关联图谱 Markdown"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# 模型-论文关联图谱",
        "",
        f"> 生成时间: {now}",
        f"> 覆盖框架: {len(foundations)} 个",
        f"> 双向关联: {len(cross_links)} 对",
        "",
        "---",
        "",
        "## 一、框架理论基石论文",
        "",
    ]

    for fw_key, fw_info in foundations.items():
        display = fw_info["display_name"]
        papers = fw_info["papers"]

        lines.append(f"### {display}")
        lines.append("")

        # 理论基石论文
        foundational = [p for p in papers if p.get("relation_type") == "理论基石"]
        extended = [p for p in papers if p.get("relation_type") == "技术扩展"]

        if foundational:
            lines.append("**理论基石论文:**")
            lines.append("")
            for p in foundational:
                arxiv_link = f"[arXiv:{p['arxiv_id']}](https://arxiv.org/abs/{p['arxiv_id']})" if p.get("arxiv_id") else "—"
                lines.append(f"- **{p['title']}** ({p.get('authors', '')}, {p.get('year', '')})")
                lines.append(f"  - arXiv: {arxiv_link}")
                lines.append(f"  - 核心贡献: {p.get('seed_contribution', '—')}")
                if p.get("tech_correspondence"):
                    lines.append(f"  - 技术对应: {p['tech_correspondence']}")
                if p.get("implementation_location"):
                    lines.append(f"  - 实现位置: {p['implementation_location']}")
                if p.get("performance_metrics"):
                    lines.append(f"  - 性能指标: {p['performance_metrics']}")
                if p.get("blog_quote_suggestion"):
                    lines.append(f"  - 博客引用建议: {p['blog_quote_suggestion']}")
                lines.append("")

        if extended:
            lines.append("**技术扩展论文:**")
            lines.append("")
            for p in extended:
                arxiv_link = f"[arXiv:{p['arxiv_id']}](https://arxiv.org/abs/{p['arxiv_id']})" if p.get("arxiv_id") else "—"
                lines.append(f"- {p['title']} ({p.get('authors', '')}, {p.get('year', '')})")
                lines.append(f"  - arXiv: {arxiv_link}")
                lines.append(f"  - 贡献: {p.get('seed_contribution', '—')}")
                if p.get("tech_correspondence"):
                    lines.append(f"  - 技术对应: {p['tech_correspondence']}")
                lines.append("")

        lines.append("---")
        lines.append("")

    # 双向关联
    if cross_links:
        lines.extend([
            "## 二、论文库高分论文 ↔ 框架双向关联",
            "",
            "| 论文 | 均分 | 关联框架 | 实现状态 | 关联说明 |",
            "|------|:----:|----------|:--------:|----------|",
        ])
        for link in cross_links:
            title = link["paper_title"][:40]
            lines.append(f"| {title} | {link['paper_avg_score']:.1f} | "
                         f"{link['framework']} | {link['implementation_status']} | "
                         f"{link['relation_desc'][:40]} |")
        lines.extend(["", "---", ""])

    lines.append("*本报告由 `framework_foundations.py` 自动生成。*")
    return "\n".join(lines)


def generate_foundations_json(foundations: dict, cross_links: list) -> str:
    """生成 JSON 格式的关联数据"""
    data = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "frameworks": {},
        "cross_links": cross_links,
    }

    for fw_key, fw_info in foundations.items():
        data["frameworks"][fw_key] = {
            "display_name": fw_info["display_name"],
            "papers": [
                {
                    "title": p["title"],
                    "arxiv_id": p.get("arxiv_id"),
                    "year": p.get("year"),
                    "authors": p.get("authors"),
                    "relation_type": p.get("relation_type"),
                    "core_contribution": p.get("seed_contribution"),
                    "tech_correspondence": p.get("tech_correspondence"),
                    "implementation_location": p.get("implementation_location"),
                    "performance_metrics": p.get("performance_metrics"),
                    "blog_quote_suggestion": p.get("blog_quote_suggestion"),
                }
                for p in fw_info["papers"]
            ],
        }

    return json.dumps(data, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

def cmd_build():
    """构建框架-理论论文关联图谱"""
    print()
    print("=" * 56)
    print("  框架理论基石论文关联构建")
    print("=" * 56)
    start = time.time()

    client, api_key = _get_ai_client()
    if client:
        print(f"\n  [AI] 大模型增强模式（{DEFAULT_MODEL}）")
    else:
        print(f"\n  [AI] 未配置 DASHSCOPE_API_KEY，使用种子数据（无 AI 增强）")

    # 构建关联
    foundations = build_framework_foundations(client)

    # 生成报告
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = generate_foundations_report(foundations, [])
    report_path = OUTPUT_DIR / "模型-论文关联图谱.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\n  [SAVED] {report_path.name}")

    json_data = generate_foundations_json(foundations, [])
    json_path = OUTPUT_DIR / "framework_foundations.json"
    json_path.write_text(json_data, encoding="utf-8")
    print(f"  [SAVED] {json_path.name}")

    elapsed = time.time() - start
    print(f"\n  构建完成 | 耗时: {elapsed:.1f}s | 框架: {len(foundations)} 个")
    print()


def cmd_crosscheck():
    """双向关联检查"""
    print()
    print("=" * 56)
    print("  双向关联检查（高分论文 <-> 框架）")
    print("=" * 56)
    start = time.time()

    client, api_key = _get_ai_client()
    if client:
        print(f"\n  [AI] 大模型增强模式（{DEFAULT_MODEL}）")
    else:
        print(f"\n  [AI] 未配置 DASHSCOPE_API_KEY，使用关键词匹配")

    # 加载高分论文
    print(f"\n  [加载] 高分论文（评分 >= 8）...")
    high_papers = load_high_score_papers()
    print(f"    高分论文: {len(high_papers)} 篇")

    # 构建基础关联（用于交叉检查）
    foundations = {}
    for fw_key, seed_info in FRAMEWORK_FOUNDATION_SEEDS.items():
        foundations[fw_key] = {
            "display_name": seed_info["display_name"],
            "papers": seed_info.get("foundational_papers", []) + seed_info.get("extended_papers", []),
            "has_framework_doc": True,
        }

    # 双向检查
    print(f"\n  [检查] 双向关联...")
    cross_links = crosscheck_papers_with_frameworks(foundations, high_papers, client)
    print(f"\n    发现双向关联: {len(cross_links)} 对")

    # 更新报告
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 读取已有图谱并追加双向关联
    report_path = OUTPUT_DIR / "模型-论文关联图谱.md"
    if report_path.exists():
        # 重新生成完整报告
        foundations_full = build_framework_foundations(client) if not client else {}
        # 简单追加模式
        existing = report_path.read_text(encoding="utf-8")
        if cross_links:
            # 替换双向关联部分
            lines = [
                "",
                "## 二、论文库高分论文 ↔ 框架双向关联",
                "",
                "| 论文 | 均分 | 关联框架 | 实现状态 | 关联说明 |",
                "|------|:----:|----------|:--------:|----------|",
            ]
            for link in cross_links:
                title = link["paper_title"][:40]
                lines.append(f"| {title} | {link['paper_avg_score']:.1f} | "
                             f"{link['framework']} | {link['implementation_status']} | "
                             f"{link['relation_desc'][:40]} |")
            lines.extend(["", "---", "", "*本报告由 `framework_foundations.py` 自动更新。*"])
            # 截断原有第二部分
            idx = existing.find("## 二、")
            if idx > 0:
                existing = existing[:idx]
            existing += "\n".join(lines)
            report_path.write_text(existing, encoding="utf-8")
            print(f"  [UPDATED] {report_path.name}")
    else:
        print(f"  [WARN] 未找到关联图谱，请先运行 build 命令")

    # 更新 JSON
    json_path = OUTPUT_DIR / "framework_foundations.json"
    if json_path.exists():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            data["cross_links"] = cross_links
            data["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [UPDATED] {json_path.name}")
        except (json.JSONDecodeError, OSError):
            pass

    elapsed = time.time() - start
    print(f"\n  检查完成 | 耗时: {elapsed:.1f}s")
    print()


def cmd_all():
    """执行全部"""
    cmd_build()
    cmd_crosscheck()


def main():
    if len(sys.argv) < 2:
        print("用法: python framework_foundations.py <command>")
        print()
        print("命令:")
        print("  build       构建框架-理论论文关联图谱")
        print("  crosscheck  双向关联检查（高分论文 <-> 框架）")
        print("  all         执行全部关联构建")
        return

    command = sys.argv[1].lower()

    if command == "build":
        cmd_build()
    elif command == "crosscheck":
        cmd_crosscheck()
    elif command == "all":
        cmd_all()
    else:
        print(f"未知命令: {command}")
        print("可用命令: build, crosscheck, all")


if __name__ == "__main__":
    main()
