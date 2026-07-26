#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
本地知识库构建与管理工具

功能：
  1. 扫描项目所有内容目录，自动分类、打标签
  2. 构建知识条目间的交叉引用关系
  3. 生成全局知识索引（按主题/类型/时间线组织）
  4. 生成分类子索引（框架文档、论文、RSS 速报、项目规划）
  5. 系统可用性验证（脚本依赖、代理检测、API 配置）

依赖：仅使用 Python 标准库 + 已有项目依赖

用法：
  python knowledge_base.py build       # 构建知识库索引
  python knowledge_base.py verify      # 系统可用性验证
  python knowledge_base.py stats       # 知识库统计信息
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

# 项目根目录（脚本所在目录）
PROJECT_ROOT = Path(__file__).parent.resolve()

# 知识库输出目录
KB_DIR = PROJECT_ROOT / "知识库"

# 内容源目录映射
CONTENT_DIRS = {
    "github_docs": PROJECT_ROOT / "GitHub文档",
    "papers": PROJECT_ROOT / "论文库",
    "rss": PROJECT_ROOT / "抓取结果",
    "projects": PROJECT_ROOT,  # 根目录下的方案文档
}

# 技术方向标签 — 关键词映射
TAG_KEYWORDS = {
    "LLM": ["llm", "large language model", "gpt", "transformer", "attention",
             "language model", "chat", "instruction", "rlhf", "alignment",
             "tokeniz", "prompt", "in-context learning", "scaling law"],
    "多模态": ["multimodal", "vision-language", "image", "video", "audio",
                "speech", "visual", "diffusion", "stable diffusion", "text-to-image",
                "image generation", "visual grounding"],
    "推理优化": ["inference", "quantiz", "pruning", "distill", "speculative",
                  "serving", "batch", "latency", "throughput", "vllm", "triton",
                  "kernel", "gpu", "cuda", "tensor parallel", "memory efficient"],
    "训练框架": ["training", "distributed", "parallel", "deep speed", "megatron",
                  "pytorch", "jax", "tpu", "mixed precision", "gradient", "checkpoint"],
    "智能体": ["agent", "tool use", "function calling", "planning", "reasoning",
                "retrieval", "rag", "knowledge graph", "multi-agent", "deep research",
                "self-improving", "agentic"],
    "NLP": ["nlp", "natural language", "text", "sentiment", "ner", "parsing",
             "translation", "summarization", "question answering", "embedding"],
    "强化学习": ["reinforcement learning", "reward", "policy", "rlhf", "dpo",
                  "ppo", "grpo", "preference", "human feedback"],
    "数据工程": ["dataset", "data", "benchmark", "evaluation", "metric",
                  "token", "preprocessing", "synthetic data", "curriculum"],
}

# 框架名称映射（用于交叉引用）
FRAMEWORK_NAMES = {
    "pytorch": ["pytorch", "torch"],
    "transformers": ["transformers", "huggingface", "hf transformers"],
    "langchain": ["langchain", "langgraph", "agent framework"],
    "vllm": ["vllm", "vllm-project"],
    "jax": ["jax", "jax-ml", "xla"],
    "triton": ["triton", "triton-lang", "openai triton"],
    "diffusion": ["diffusion", "stable diffusion", "sd-xl"],
}

# 脚本文件清单
SCRIPT_FILES = [
    "fetch_rss.py",
    "fetch_github_docs.py",
    "fetch_papers.py",
    "call_bailian.py",
    "proxy_check.py",
]


# ─────────────────────────────────────────────
# 内容扫描层
# ─────────────────────────────────────────────

def extract_title(filepath: Path) -> str:
    """从 Markdown 文件提取标题"""
    try:
        text = filepath.read_text(encoding="utf-8", errors="ignore")
        for line in text.split("\n")[:10]:
            line = line.strip()
            if line.startswith("# "):
                return line[2:].strip()
    except (OSError, UnicodeDecodeError):
        pass
    return filepath.stem


def extract_metadata_from_paper(filepath: Path) -> dict:
    """从论文 Markdown 提取结构化元数据"""
    try:
        text = filepath.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {}

    meta = {}

    # 提取一句话总结
    m = re.search(r"\*\*一句话总结\*\*:\s*(.+)", text)
    if m:
        meta["one_line_summary"] = m.group(1).strip()

    # 提取评分
    m = re.search(r"\*\*新颖性\*\*:\s*(\d+)/10.*\*\*实用性\*\*:\s*(\d+)/10.*\*\*热度\*\*:\s*(\d+)/10", text)
    if m:
        meta["scores"] = {
            "novelty": int(m.group(1)),
            "practicality": int(m.group(2)),
            "popularity": int(m.group(3)),
        }

    # 提取 arXiv ID
    m = re.search(r"\|\s*arXiv ID\s*\|\s*(\S+)\s*\|", text)
    if m:
        meta["arxiv_id"] = m.group(1)

    # 提取来源
    m = re.search(r"\|\s*来源\s*\|\s*(.+?)\s*\|", text)
    if m:
        meta["source"] = m.group(1).strip()

    # 提取投票数
    m = re.search(r"\|\s*社区投票\s*\|\s*(\d+)\s*\|", text)
    if m:
        meta["upvotes"] = int(m.group(1))

    # 提取中文标题
    m = re.search(r"\*\*中文标题\*\*:\s*(.+)", text)
    if m:
        meta["translated_title"] = m.group(1).strip()

    return meta


def extract_metadata_from_github_doc(filepath: Path) -> dict:
    """从 GitHub 文档 Markdown 提取元数据"""
    meta = {}
    name = filepath.stem

    # 判断是原文还是翻译
    if name.endswith("_原文"):
        meta["doc_type"] = "original"
        meta["framework"] = name.replace("_README_原文", "")
    elif name.endswith("_中文"):
        meta["doc_type"] = "translated"
        meta["framework"] = name.replace("_README_中文", "")
    else:
        meta["doc_type"] = "report"
        meta["framework"] = ""

    return meta


def auto_tag(title: str, content: str = "") -> list:
    """基于关键词自动打标签"""
    text = (title + " " + content).lower()
    tags = []
    for tag, keywords in TAG_KEYWORDS.items():
        for kw in keywords:
            if kw.lower() in text:
                tags.append(tag)
                break
    return tags


def scan_github_docs() -> list:
    """扫描 GitHub文档/ 目录"""
    entries = []
    doc_dir = CONTENT_DIRS["github_docs"]
    if not doc_dir.exists():
        return entries

    # 按框架分组
    frameworks = {}
    for f in sorted(doc_dir.glob("*_README_*.md")):
        meta = extract_metadata_from_github_doc(f)
        fw = meta.get("framework", "")
        if fw not in frameworks:
            frameworks[fw] = {"original": None, "translated": None}

        if meta["doc_type"] == "original":
            frameworks[fw]["original"] = f
        elif meta["doc_type"] == "translated":
            frameworks[fw]["translated"] = f

    for fw, files in frameworks.items():
        title = fw.replace("_", " ").title() if fw else "未知框架"
        content = ""
        target_file = files.get("translated") or files.get("original")
        if target_file:
            try:
                content = target_file.read_text(encoding="utf-8", errors="ignore")[:2000]
            except OSError:
                pass

        tags = auto_tag(title, content)
        has_cn = files.get("translated") is not None
        has_en = files.get("original") is not None

        entries.append({
            "id": f"github:{fw}",
            "title": title,
            "type": "framework_doc",
            "tags": tags,
            "source": "GitHub",
            "date": "",
            "path": str(target_file.relative_to(PROJECT_ROOT)) if target_file else "",
            "has_chinese": has_cn,
            "has_english": has_en,
            "related_frameworks": [],
            "meta": {
                "original_path": str(files["original"].relative_to(PROJECT_ROOT)) if files.get("original") else None,
                "translated_path": str(files["translated"].relative_to(PROJECT_ROOT)) if files.get("translated") else None,
            },
        })

    return entries


def scan_papers() -> list:
    """
    扫描 论文库/ 目录，支持两种目录结构：
      1. 日期结构: 论文库/YYYY-MM-DD/*.md（向后兼容）
      2. 模型结构: 论文库/{model_id}/{paper_subdir}/paper.md
    """
    entries = []
    paper_dir = CONTENT_DIRS["papers"]
    if not paper_dir.exists():
        return entries

    # 加载 JSON 索引
    index_json = paper_dir / ".paper_index.json"
    paper_index = {}
    if index_json.exists():
        try:
            paper_index = json.loads(index_json.read_text(encoding="utf-8")).get("papers", {})
        except (json.JSONDecodeError, OSError):
            pass

    # 扫描子目录
    for sub_dir in sorted(paper_dir.iterdir()):
        if not sub_dir.is_dir() or sub_dir.name.startswith("."):
            continue

        dir_name = sub_dir.name

        # 模式 1: 日期结构 (YYYY-MM-DD)
        if re.match(r"\d{4}-\d{2}-\d{2}", dir_name):
            for f in sorted(sub_dir.glob("*.md")):
                entry = _build_paper_entry(f, dir_name, paper_index)
                if entry:
                    entries.append(entry)

        # 模式 2: 模型结构 ({model_id}/{paper_subdir}/paper.md)
        else:
            for paper_subdir in sorted(sub_dir.iterdir()):
                if not paper_subdir.is_dir() or paper_subdir.name.startswith("."):
                    continue
                paper_md = paper_subdir / "paper.md"
                if paper_md.exists():
                    entry = _build_paper_entry(paper_md, "", paper_index)
                    if entry:
                        # 附加模型目录信息
                        entry["model_id"] = dir_name
                        entries.append(entry)

    return entries


def _build_paper_entry(filepath: Path, date_str: str, paper_index: dict) -> dict:
    """从论文文件构建知识条目"""
    title = extract_title(filepath)
    meta = extract_metadata_from_paper(filepath)
    content = ""
    try:
        content = filepath.read_text(encoding="utf-8", errors="ignore")[:3000]
    except OSError:
        pass

    tags = auto_tag(title, content)
    arxiv_id = meta.get("arxiv_id", filepath.stem)

    # 尝试从全局索引补充信息
    idx_info = paper_index.get(arxiv_id, {})

    return {
        "id": f"paper:{arxiv_id}",
        "title": title,
        "type": "paper",
        "tags": tags,
        "source": meta.get("source", "arXiv"),
        "date": date_str or idx_info.get("date", ""),
        "path": str(filepath.relative_to(PROJECT_ROOT)),
        "one_line_summary": meta.get("one_line_summary", "") or idx_info.get("one_line_summary", ""),
        "scores": meta.get("scores") or idx_info.get("scores"),
        "translated_title": meta.get("translated_title", "") or idx_info.get("translated_title", ""),
        "upvotes": meta.get("upvotes", 0) or idx_info.get("upvotes", 0),
        "arxiv_id": arxiv_id,
        "related_papers": [],
        "related_frameworks": [],
    }


def scan_rss_reports() -> list:
    """扫描 抓取结果/ 目录"""
    entries = []
    rss_dir = CONTENT_DIRS["rss"]
    if not rss_dir.exists():
        return entries

    for f in sorted(rss_dir.glob("*.md")):
        title = extract_title(f)
        # 从文件名提取日期
        m = re.search(r"(\d{8})", f.name)
        date_str = ""
        if m:
            d = m.group(1)
            date_str = f"{d[:4]}-{d[4:6]}-{d[6:8]}"

        content = ""
        try:
            content = f.read_text(encoding="utf-8", errors="ignore")[:2000]
        except OSError:
            pass

        tags = auto_tag(title, content)

        entries.append({
            "id": f"rss:{f.stem}",
            "title": title,
            "type": "rss_report",
            "tags": tags,
            "source": "RSS",
            "date": date_str,
            "path": str(f.relative_to(PROJECT_ROOT)),
        })

    return entries


def scan_project_docs() -> list:
    """扫描根目录下的项目规划文档"""
    entries = []
    root = CONTENT_DIRS["projects"]

    # 已知的规划文档模式
    patterns = ["*方案*.md", "*规划*.md", "*设计*.md", "*指南*.md", "*核实*.md"]
    seen = set()

    for pattern in patterns:
        for f in root.glob(pattern):
            if f.name in seen or f.name.startswith("~"):
                continue
            # 排除子目录中的文件
            if f.parent != root:
                continue
            seen.add(f.name)

            title = extract_title(f)
            content = ""
            try:
                content = f.read_text(encoding="utf-8", errors="ignore")[:2000]
            except OSError:
                pass

            tags = auto_tag(title, content)
            m = re.search(r"(\d{8})", f.name)
            date_str = ""
            if m:
                d = m.group(1)
                date_str = f"{d[:4]}-{d[4:6]}-{d[6:8]}"

            entries.append({
                "id": f"project:{f.stem}",
                "title": title,
                "type": "project_doc",
                "tags": tags,
                "source": "项目规划",
                "date": date_str,
                "path": str(f.relative_to(PROJECT_ROOT)),
            })

    return entries


# ─────────────────────────────────────────────
# 交叉引用构建
# ─────────────────────────────────────────────

def build_cross_references(entries: list):
    """构建知识条目间的交叉引用关系"""
    papers = [e for e in entries if e["type"] == "paper"]
    frameworks = [e for e in entries if e["type"] == "framework_doc"]

    # 1. 论文 ↔ 框架关联
    for paper in papers:
        paper_text = ""
        try:
            paper_path = PROJECT_ROOT / paper["path"]
            paper_text = paper_path.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            continue

        for fw in frameworks:
            fw_name = fw["title"].lower()
            fw_aliases = []
            for name, aliases in FRAMEWORK_NAMES.items():
                if name in fw_name or fw_name in name:
                    fw_aliases = aliases
                    break

            # 检查论文内容是否提及该框架
            for alias in fw_aliases:
                if alias.lower() in paper_text:
                    if fw["id"] not in paper.get("related_frameworks", []):
                        paper.setdefault("related_frameworks", []).append(fw["id"])
                    if paper["id"] not in fw.get("related_papers", []):
                        fw.setdefault("related_papers", []).append(paper["id"])
                    break

    # 2. 论文 ↔ 论文关联（基于共同标签）
    for i, p1 in enumerate(papers):
        for p2 in papers[i + 1:]:
            common_tags = set(p1.get("tags", [])) & set(p2.get("tags", []))
            if len(common_tags) >= 2:  # 至少 2 个共同标签
                if p2["id"] not in p1.get("related_papers", []):
                    p1.setdefault("related_papers", []).append(p2["id"])
                if p1["id"] not in p2.get("related_papers", []):
                    p2.setdefault("related_papers", []).append(p1["id"])


# ─────────────────────────────────────────────
# 索引生成层
# ─────────────────────────────────────────────

def generate_global_index(entries: list) -> str:
    """生成全局知识索引 Markdown"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 分类统计
    by_type = {}
    by_tag = {}
    for e in entries:
        t = e["type"]
        by_type.setdefault(t, []).append(e)
        for tag in e.get("tags", []):
            by_tag.setdefault(tag, []).append(e)

    lines = [
        "# AI 前沿技术 — 知识库全局索引",
        "",
        f"> 构建时间: {now}",
        f"> 收录条目: {len(entries)} 条",
        f"> 框架文档: {len(by_type.get('framework_doc', []))} 个",
        f"> 研究论文: {len(by_type.get('paper', []))} 篇",
        f"> RSS 速报: {len(by_type.get('rss_report', []))} 份",
        f"> 项目规划: {len(by_type.get('project_doc', []))} 份",
        "",
        "---",
        "",
        "## 一、技术标签索引",
        "",
    ]

    # 标签索引
    for tag in sorted(by_tag.keys()):
        items = by_tag[tag]
        lines.append(f"### {tag}（{len(items)} 条）")
        lines.append("")
        for e in items[:10]:  # 每标签最多显示 10 条
            type_icon = {"framework_doc": "DOC", "paper": "PAP", "rss_report": "RSS", "project_doc": "PRJ"}.get(e["type"], "???")
            link = f"[{e['title'][:50]}]({e['path']})"
            lines.append(f"- [{type_icon}] {link}")
        if len(items) > 10:
            lines.append(f"- *...及其他 {len(items) - 10} 条*")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 二、框架文档",
        "",
        "| 框架 | 中文文档 | 技术方向 | 关联论文 |",
        "|------|:--------:|----------|:--------:|",
    ])

    for e in by_type.get("framework_doc", []):
        cn = "有" if e.get("has_chinese") else "—"
        tags_str = ", ".join(e.get("tags", [])[:3]) or "—"
        related = len(e.get("related_papers", []))
        related_str = f"{related} 篇" if related else "—"
        lines.append(f"| [{e['title']}]({e['path']}) | {cn} | {tags_str} | {related_str} |")

    lines.extend([
        "",
        "---",
        "",
        "## 三、研究论文",
        "",
        "| 日期 | 标题 | 总结 | 评分 | 方向 |",
        "|------|------|------|------|------|",
    ])

    papers = sorted(by_type.get("paper", []), key=lambda x: x.get("date", ""), reverse=True)
    for e in papers:
        title_link = f"[{e['title'][:45]}]({e['path']})"
        summary = e.get("one_line_summary", "—")[:35]
        scores = e.get("scores")
        if scores:
            score_str = f"新{scores['novelty']}/实{scores['practicality']}/热{scores['popularity']}"
        else:
            score_str = "—"
        tags_str = ", ".join(e.get("tags", [])[:2]) or "—"
        lines.append(f"| {e.get('date', '—')} | {title_link} | {summary} | {score_str} | {tags_str} |")

    lines.extend([
        "",
        "---",
        "",
        "## 四、RSS 技术速报",
        "",
    ])

    for e in sorted(by_type.get("rss_report", []), key=lambda x: x.get("date", ""), reverse=True):
        lines.append(f"- [{e['date']}] [{e['title']}]({e['path']})")

    lines.extend([
        "",
        "---",
        "",
        "## 五、项目规划文档",
        "",
    ])

    for e in by_type.get("project_doc", []):
        tags_str = ", ".join(e.get("tags", [])[:3]) or "通用"
        lines.append(f"- [{e['title']}]({e['path']}) — `{tags_str}`")

    lines.extend([
        "",
        "---",
        "",
        "*本索引由 `knowledge_base.py` 自动构建。*",
    ])

    return "\n".join(lines)


def generate_category_indexes(entries: list, kb_dir: Path):
    """生成分分类子索引"""
    by_type = {}
    for e in entries:
        by_type.setdefault(e["type"], []).append(e)

    # 框架文档索引
    fw_entries = by_type.get("framework_doc", [])
    if fw_entries:
        lines = [
            "# 框架文档索引",
            "",
            f"> 收录框架: {len(fw_entries)} 个",
            "",
            "| 框架 | 中文 | 技术方向 | 关联 |",
            "|------|:----:|----------|------|",
        ]
        for e in fw_entries:
            cn = "有" if e.get("has_chinese") else "—"
            tags = ", ".join(e.get("tags", [])[:3]) or "—"
            related_count = len(e.get("related_papers", []))
            related = f"{related_count} 篇论文" if related_count else "—"
            lines.append(f"| [{e['title']}]({e['path']}) | {cn} | {tags} | {related} |")
        lines.extend(["", "*由 `knowledge_base.py` 自动维护。*"])
        (kb_dir / "框架文档索引.md").write_text("\n".join(lines), encoding="utf-8")

    # 论文索引（增强版，含交叉引用）
    paper_entries = by_type.get("paper", [])
    if paper_entries:
        lines = [
            "# 研究论文索引",
            "",
            f"> 收录论文: {len(paper_entries)} 篇",
            "",
            "| 日期 | 标题 | 总结 | 评分 | 关联框架 | 关联论文 |",
            "|------|------|------|------|----------|----------|",
        ]
        for e in sorted(paper_entries, key=lambda x: x.get("date", ""), reverse=True):
            title_link = f"[{e['title'][:40]}]({e['path']})"
            summary = e.get("one_line_summary", "—")[:30]
            scores = e.get("scores")
            score_str = f"新{scores['novelty']}/实{scores['practicality']}/热{scores['popularity']}" if scores else "—"

            # 关联框架
            related_fw = e.get("related_frameworks", [])
            fw_str = f"{len(related_fw)} 个" if related_fw else "—"

            # 关联论文
            related_papers = e.get("related_papers", [])
            pap_str = f"{len(related_papers)} 篇" if related_papers else "—"

            lines.append(f"| {e.get('date', '—')} | {title_link} | {summary} | {score_str} | {fw_str} | {pap_str} |")

        # 交叉引用详情
        lines.extend(["", "---", "", "## 交叉引用详情", ""])
        has_xref = False
        for e in paper_entries:
            xrefs = []
            for fw_id in e.get("related_frameworks", []):
                fw = next((x for x in entries if x["id"] == fw_id), None)
                if fw:
                    xrefs.append(f"  - 框架 [{fw['title']}]({fw['path']})")
            for pap_id in e.get("related_papers", []):
                pap = next((x for x in entries if x["id"] == pap_id), None)
                if pap:
                    xrefs.append(f"  - 论文 [{pap['title'][:40]}]({pap['path']})")
            if xrefs:
                has_xref = True
                lines.append(f"**{e['title'][:50]}**:")
                lines.extend(xrefs)
                lines.append("")

        if not has_xref:
            lines.append("（暂无交叉引用，待论文数量增长后自动丰富）")
            lines.append("")

        lines.extend(["", "*由 `knowledge_base.py` 自动维护。*"])
        (kb_dir / "论文索引.md").write_text("\n".join(lines), encoding="utf-8")

    # RSS 索引
    rss_entries = by_type.get("rss_report", [])
    if rss_entries:
        lines = [
            "# RSS 技术速报索引",
            "",
            f"> 收录报告: {len(rss_entries)} 份",
            "",
        ]
        for e in sorted(rss_entries, key=lambda x: x.get("date", ""), reverse=True):
            tags = ", ".join(e.get("tags", [])[:3]) or "综合"
            lines.append(f"- **{e.get('date', '—')}** [{e['title']}]({e['path']}) — `{tags}`")
        lines.extend(["", "*由 `knowledge_base.py` 自动维护。*"])
        (kb_dir / "RSS速报索引.md").write_text("\n".join(lines), encoding="utf-8")


# ─────────────────────────────────────────────
# 系统验证
# ─────────────────────────────────────────────

def verify_system() -> list:
    """验证系统可用性，返回检查结果列表"""
    results = []

    # 1. 检查脚本文件存在
    for script in SCRIPT_FILES:
        path = PROJECT_ROOT / script
        exists = path.exists()
        results.append({
            "check": f"脚本文件: {script}",
            "status": "PASS" if exists else "FAIL",
            "detail": "" if exists else "文件不存在",
        })

    # 2. 检查 Python 依赖
    deps = {
        "requests": "requests",
        "openai": "openai",
        "feedparser": "feedparser",
        "bs4": "beautifulsoup4",
    }
    for module, pip_name in deps.items():
        try:
            __import__(module)
            results.append({"check": f"Python 依赖: {pip_name}", "status": "PASS", "detail": ""})
        except ImportError:
            results.append({"check": f"Python 依赖: {pip_name}", "status": "FAIL", "detail": f"pip install {pip_name}"})

    # 3. 检查代理检测模块
    try:
        from proxy_check import check_proxy
        results.append({"check": "代理检测模块: proxy_check.py", "status": "PASS", "detail": ""})
    except ImportError:
        results.append({"check": "代理检测模块: proxy_check.py", "status": "FAIL", "detail": "无法导入 check_proxy"})

    # 4. 检查百炼 API Key
    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if api_key:
        results.append({"check": "百炼 API Key", "status": "PASS", "detail": f"{api_key[:6]}...{api_key[-4:]}"})
    else:
        results.append({"check": "百炼 API Key", "status": "WARN", "detail": "DASHSCOPE_API_KEY 未设置，翻译功能不可用"})

    # 5. 检查输出目录
    output_dirs = ["GitHub文档", "论文库", "抓取结果"]
    for d in output_dirs:
        path = PROJECT_ROOT / d
        exists = path.exists()
        results.append({
            "check": f"输出目录: {d}/",
            "status": "PASS" if exists else "WARN",
            "detail": "" if exists else "目录不存在（首次运行时自动创建）",
        })

    # 6. 检查各脚本的 proxy_check 集成
    for script in ["fetch_rss.py", "fetch_github_docs.py", "fetch_papers.py"]:
        path = PROJECT_ROOT / script
        if path.exists():
            content = path.read_text(encoding="utf-8", errors="ignore")
            has_check = "check_proxy" in content
            results.append({
                "check": f"代理集成: {script}",
                "status": "PASS" if has_check else "WARN",
                "detail": "" if has_check else "未集成 proxy_check",
            })

    return results


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

def cmd_build():
    """构建知识库索引"""
    print()
    print("=" * 56)
    print("  知识库索引构建")
    print("=" * 56)
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  项目根: {PROJECT_ROOT}")
    print(f"  输出目录: {KB_DIR}")
    print()

    start = time.time()

    # 扫描各内容源
    print("  [扫描] 内容源...")
    all_entries = []

    gh = scan_github_docs()
    print(f"    GitHub 文档: {len(gh)} 个框架")
    all_entries.extend(gh)

    pp = scan_papers()
    print(f"    研究论文: {len(pp)} 篇")
    all_entries.extend(pp)

    rss = scan_rss_reports()
    print(f"    RSS 速报: {len(rss)} 份")
    all_entries.extend(rss)

    proj = scan_project_docs()
    print(f"    项目规划: {len(proj)} 份")
    all_entries.extend(proj)

    print(f"\n  [汇总] 共 {len(all_entries)} 条知识条目")

    # 自动标签统计
    tag_counts = {}
    for e in all_entries:
        for t in e.get("tags", []):
            tag_counts[t] = tag_counts.get(t, 0) + 1
    print(f"  [标签] 覆盖 {len(tag_counts)} 个技术方向")
    for tag, count in sorted(tag_counts.items(), key=lambda x: -x[1]):
        print(f"    {tag}: {count} 条")

    # 构建交叉引用
    print(f"\n  [引用] 构建交叉引用...")
    build_cross_references(all_entries)
    xref_papers = sum(1 for e in all_entries if e.get("related_frameworks") or e.get("related_papers"))
    print(f"    含交叉引用的条目: {xref_papers}")

    # 生成索引
    KB_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n  [生成] 索引文件...")

    # 全局索引
    global_index = generate_global_index(all_entries)
    (KB_DIR / "知识索引.md").write_text(global_index, encoding="utf-8")
    print(f"    [SAVED] 知识索引.md")

    # 分类索引
    generate_category_indexes(all_entries, KB_DIR)
    for f in KB_DIR.glob("*索引*.md"):
        if f.name != "知识索引.md":
            print(f"    [SAVED] {f.name}")

    elapsed = time.time() - start
    print(f"\n  构建完成 | 耗时: {elapsed:.1f}s | 条目: {len(all_entries)}")
    print(f"  输出目录: {KB_DIR}")
    print()


def cmd_verify():
    """系统可用性验证"""
    print()
    print("=" * 56)
    print("  系统可用性验证")
    print("=" * 56)
    print()

    results = verify_system()

    pass_count = 0
    warn_count = 0
    fail_count = 0

    for r in results:
        status = r["status"]
        icon = {"PASS": "[PASS]", "WARN": "[WARN]", "FAIL": "[FAIL]"}[status]
        detail = f" — {r['detail']}" if r["detail"] else ""
        print(f"  {icon} {r['check']}{detail}")

        if status == "PASS":
            pass_count += 1
        elif status == "WARN":
            warn_count += 1
        else:
            fail_count += 1

    print()
    print(f"  结果: 通过 {pass_count} | 警告 {warn_count} | 失败 {fail_count}")
    print()

    return fail_count == 0


def cmd_stats():
    """知识库统计信息"""
    print()
    print("=" * 56)
    print("  知识库统计")
    print("=" * 56)
    print()

    all_entries = []
    all_entries.extend(scan_github_docs())
    all_entries.extend(scan_papers())
    all_entries.extend(scan_rss_reports())
    all_entries.extend(scan_project_docs())

    by_type = {}
    by_tag = {}
    for e in all_entries:
        by_type.setdefault(e["type"], []).append(e)
        for tag in e.get("tags", []):
            by_tag.setdefault(tag, []).append(e)

    print(f"  总条目数: {len(all_entries)}")
    print()
    print(f"  按类型:")
    type_names = {
        "framework_doc": "框架文档",
        "paper": "研究论文",
        "rss_report": "RSS 速报",
        "project_doc": "项目规划",
    }
    for t, items in sorted(by_type.items()):
        print(f"    {type_names.get(t, t)}: {len(items)}")

    print(f"\n  按技术方向:")
    for tag, items in sorted(by_tag.items(), key=lambda x: -len(x[1])):
        print(f"    {tag}: {len(items)} 条")

    # 论文统计
    papers = by_type.get("paper", [])
    if papers:
        scored = [p for p in papers if p.get("scores")]
        if scored:
            avg_novelty = sum(p["scores"]["novelty"] for p in scored) / len(scored)
            avg_practicality = sum(p["scores"]["practicality"] for p in scored) / len(scored)
            avg_popularity = sum(p["scores"]["popularity"] for p in scored) / len(scored)
            print(f"\n  论文评分均值:")
            print(f"    新颖性: {avg_novelty:.1f}/10")
            print(f"    实用性: {avg_practicality:.1f}/10")
            print(f"    热度: {avg_popularity:.1f}/10")

    print()


def main():
    if len(sys.argv) < 2:
        print("用法: python knowledge_base.py <command>")
        print()
        print("命令:")
        print("  build    构建知识库索引")
        print("  verify   系统可用性验证")
        print("  stats    知识库统计信息")
        return

    command = sys.argv[1].lower()

    if command == "build":
        cmd_build()
    elif command == "verify":
        cmd_verify()
    elif command == "stats":
        cmd_stats()
    else:
        print(f"未知命令: {command}")
        print("可用命令: build, verify, stats")


if __name__ == "__main__":
    main()
