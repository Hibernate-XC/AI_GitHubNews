#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Top N 大模型自动化知识体系构建 — 批量抓取、翻译、存储、知识闭环

功能：
  1. 读取 top_models.json 配置，自动定位各模型的 GitHub/HuggingFace/arXiv 资源
  2. 批量抓取 GitHub README、HuggingFace 模型卡、arXiv 论文
  3. 调用百炼 API 翻译文档、总结论文
  4. 增量更新：对比本地已有索引，仅处理新增/更新内容
  5. 完成后自动触发知识库重建与勾稽验证更新

依赖：
  pip install requests beautifulsoup4 openai

环境变量：
  DASHSCOPE_API_KEY — 百炼平台 API Key（翻译/总结时必须）

用法：
  python fetch_top_models.py                       # 处理全部 Top 10 模型
  python fetch_top_models.py --top-n 5             # 仅处理前 5 个模型
  python fetch_top_models.py --model kimi_k3       # 单模型测试模式
  python fetch_top_models.py --config my_models.json  # 自定义配置文件
  python fetch_top_models.py --no-process          # 仅抓取，不调用 AI
  python fetch_top_models.py --no-rebuild          # 不触发知识库重建
  python fetch_top_models.py --github-only         # 仅抓取 GitHub 文档
  python fetch_top_models.py --arxiv-only          # 仅抓取 arXiv 论文
"""

import os
import re
import sys
import json
import time
import argparse
import subprocess
import requests
from datetime import datetime
from pathlib import Path
from bs4 import BeautifulSoup
from proxy_check import check_proxy

# 复用 fetch_papers 的全文抓取、翻译、拆分与索引能力
from fetch_papers import (
    fetch_paper_full_text,
    translate_full_text,
    split_paper_chapters,
    generate_model_index,
    sanitize_dirname,
    SPLIT_THRESHOLD,
)

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent.resolve()

# 默认配置文件
DEFAULT_CONFIG = PROJECT_ROOT / "top_models.json"

# 输出目录
GITHUB_DOCS_DIR = PROJECT_ROOT / "GitHub文档"
PAPERS_DIR = PROJECT_ROOT / "论文库"

# GitHub API
GITHUB_API_BASE = "https://api.github.com"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com"

# HuggingFace API
HF_API_BASE = "https://huggingface.co/api"
HF_RAW_BASE = "https://huggingface.co"

# arXiv API
ARXIV_API_URL = "http://export.arxiv.org/api/query"

# 百炼 API
BAILIAN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-plus"

# 请求超时（秒）
REQUEST_TIMEOUT = 30

# 代理配置（CokePLUS 代理）
PROXY = {
    "http": "http://127.0.0.1:7890",
    "https": "http://127.0.0.1:7890",
}

# 全局 Session（连接复用，代理配置）
_session = requests.Session()
_session.proxies.update(PROXY)
_session.headers.update({"User-Agent": "AIStady-TopModels/1.0"})

# 增量更新索引文件
FETCH_INDEX_FILE = PROJECT_ROOT / ".top_models_fetch_index.json"


# ─────────────────────────────────────────────
# 配置加载层
# ─────────────────────────────────────────────

def load_config(config_path: str, top_n: int = None, model_id: str = None) -> list:
    """加载模型配置列表"""
    path = Path(config_path)
    if not path.exists():
        print(f"[ERROR] 配置文件不存在: {config_path}")
        print(f"  请先创建 {DEFAULT_CONFIG.name} 或使用 --config 指定路径")
        sys.exit(1)

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        print(f"[ERROR] 配置文件解析失败: {e}")
        sys.exit(1)

    models = data.get("models", [])
    if not models:
        print("[ERROR] 配置文件中无模型定义")
        sys.exit(1)

    # 单模型测试模式
    if model_id:
        models = [m for m in models if m.get("id") == model_id or
                  model_id.lower() in m.get("name", "").lower()]
        if not models:
            print(f"[ERROR] 未找到匹配模型: {model_id}")
            print(f"  可用模型: {', '.join(m['id'] for m in data.get('models', []))}")
            sys.exit(1)

    # Top N 截断
    if top_n and top_n > 0:
        models = models[:top_n]

    return models


def load_fetch_index() -> dict:
    """加载增量更新索引"""
    if FETCH_INDEX_FILE.exists():
        try:
            return json.loads(FETCH_INDEX_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"fetched": {}}


def save_fetch_index(index: dict):
    """保存增量更新索引"""
    FETCH_INDEX_FILE.write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ─────────────────────────────────────────────
# GitHub 抓取层
# ─────────────────────────────────────────────

def fetch_github_readme(org: str, repo: str) -> dict:
    """抓取 GitHub 仓库 README"""
    url = f"{GITHUB_RAW_BASE}/{org}/{repo}/HEAD/README.md"
    try:
        resp = _session.get(url, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 200:
            return {"content": resp.text, "source": f"github:{org}/{repo}", "status": "ok"}
        elif resp.status_code == 404:
            # 尝试 master 分支
            url2 = f"{GITHUB_RAW_BASE}/{org}/{repo}/master/README.md"
            resp2 = _session.get(url2, timeout=REQUEST_TIMEOUT)
            if resp2.status_code == 200:
                return {"content": resp2.text, "source": f"github:{org}/{repo}", "status": "ok"}
        return {"content": "", "source": f"github:{org}/{repo}", "status": f"HTTP {resp.status_code}"}
    except Exception as e:
        return {"content": "", "source": f"github:{org}/{repo}", "status": f"error: {e}"}


def fetch_all_github_docs(model_config: dict, fetch_index: dict) -> list:
    """抓取单个模型的所有 GitHub 文档"""
    org = model_config.get("github_org", "")
    repos = model_config.get("github_repos", [])
    model_name = model_config.get("name", "")
    results = []

    if not org:
        return results

    # 如果未指定仓库，尝试抓取 org 下的热门仓库
    if not repos:
        repos = _discover_github_repos(org)

    for repo in repos:
        # 增量检查
        fetch_key = f"github:{org}/{repo}"
        if fetch_key in fetch_index.get("fetched", {}):
            print(f"    [SKIP] {org}/{repo} (已抓取)")
            continue

        print(f"    [FETCH] {org}/{repo}...")
        result = fetch_github_readme(org, repo)
        result["repo"] = f"{org}/{repo}"
        result["model_name"] = model_name
        results.append(result)

        if result["status"] == "ok":
            print(f"           -> {len(result['content'])} 字符")
        else:
            print(f"           -> {result['status']}")

    return results


def _discover_github_repos(org: str) -> list:
    """自动发现 GitHub 组织的热门仓库"""
    url = f"{GITHUB_API_BASE}/orgs/{org}/repos?sort=stars&per_page=5"
    try:
        resp = _session.get(url, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 200:
            repos = resp.json()
            return [r["name"] for r in repos if r.get("size", 0) > 0][:5]
    except Exception:
        pass
    return []


# ─────────────────────────────────────────────
# HuggingFace 抓取层
# ─────────────────────────────────────────────

def fetch_hf_model_card(model_id: str) -> dict:
    """抓取 HuggingFace 模型卡"""
    # 尝试 API 获取
    url = f"{HF_API_BASE}/models/{model_id}"
    try:
        resp = _session.get(url, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 200:
            data = resp.json()
            card_data = data.get("cardData", {})
            # 尝试获取 README raw 内容
            raw_url = f"{HF_RAW_BASE}/{model_id}/raw/main/README.md"
            raw_resp = _session.get(raw_url, timeout=REQUEST_TIMEOUT)
            if raw_resp.status_code == 200:
                return {"content": raw_resp.text, "source": f"hf:{model_id}", "status": "ok"}
            # 降级：使用 API 元数据构建
            desc = card_data.get("license", "") or data.get("pipeline_tag", "")
            return {
                "content": f"# {model_id}\n\nPipeline: {data.get('pipeline_tag', 'N/A')}\n"
                           f"Tags: {', '.join(data.get('tags', [])[:10])}\n",
                "source": f"hf:{model_id}",
                "status": "api_only"
            }
        return {"content": "", "source": f"hf:{model_id}", "status": f"HTTP {resp.status_code}"}
    except Exception as e:
        return {"content": "", "source": f"hf:{model_id}", "status": f"error: {e}"}


def fetch_all_hf_docs(model_config: dict, fetch_index: dict) -> list:
    """抓取单个模型的所有 HuggingFace 文档"""
    hf_ids = model_config.get("huggingface_ids", [])
    model_name = model_config.get("name", "")
    results = []

    for model_id in hf_ids:
        fetch_key = f"hf:{model_id}"
        if fetch_key in fetch_index.get("fetched", {}):
            print(f"    [SKIP] {model_id} (已抓取)")
            continue

        print(f"    [FETCH] HuggingFace: {model_id}...")
        result = fetch_hf_model_card(model_id)
        result["model_id"] = model_id
        result["model_name"] = model_name
        results.append(result)

        if result["status"] in ("ok", "api_only"):
            print(f"           -> {len(result['content'])} 字符 ({result['status']})")
        else:
            print(f"           -> {result['status']}")

    return results


# ─────────────────────────────────────────────
# arXiv 论文抓取层
# ─────────────────────────────────────────────

def search_arxiv_papers(query: str, max_results: int = 5) -> list:
    """搜索 arXiv 论文"""
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    try:
        resp = _session.get(ARXIV_API_URL, params=params, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 429:
            print(f"    [WARN] arXiv 频率限制 (429)，等待 5 秒...")
            time.sleep(5)
            resp = _session.get(ARXIV_API_URL, params=params, timeout=REQUEST_TIMEOUT)

        if resp.status_code != 200:
            return []

        soup = BeautifulSoup(resp.content, "html.parser")
        papers = []
        for entry in soup.find_all("entry"):
            title = entry.find("title")
            summary = entry.find("summary")
            arxiv_id_raw = entry.find("id")
            published = entry.find("published")

            if not all([title, summary, arxiv_id_raw]):
                continue

            # 提取 arXiv ID
            arxiv_id_full = arxiv_id_raw.text.strip()
            arxiv_id = arxiv_id_full.split("/abs/")[-1] if "/abs/" in arxiv_id_full else arxiv_id_full
            # 去除版本号后缀
            arxiv_id_clean = re.sub(r"v\d+$", "", arxiv_id)

            # 提取作者
            authors = [a.find("name").text for a in entry.find_all("author") if a.find("name")]

            papers.append({
                "arxiv_id": arxiv_id_clean,
                "title": " ".join(title.text.strip().split()),
                "abstract": " ".join(summary.text.strip().split()),
                "authors": ", ".join(authors[:5]) + (" et al." if len(authors) > 5 else ""),
                "published": published.text.strip()[:10] if published else "",
                "url": arxiv_id_full,
            })

        return papers

    except Exception as e:
        print(f"    [WARN] arXiv 搜索失败: {e}")
        return []


def fetch_all_arxiv_papers(model_config: dict, fetch_index: dict) -> list:
    """抓取单个模型的所有 arXiv 论文"""
    queries = model_config.get("arxiv_queries", [])
    model_name = model_config.get("name", "")
    all_papers = []
    seen_ids = set()

    for query in queries:
        print(f"    [SEARCH] arXiv: \"{query}\"...")
        papers = search_arxiv_papers(query, max_results=5)
        print(f"           -> {len(papers)} 篇结果")

        for p in papers:
            if p["arxiv_id"] in seen_ids:
                continue
            seen_ids.add(p["arxiv_id"])

            # 增量检查
            fetch_key = f"arxiv:{p['arxiv_id']}"
            if fetch_key in fetch_index.get("fetched", {}):
                print(f"    [SKIP] {p['arxiv_id']} (已处理)")
                continue

            p["model_name"] = model_name
            p["model_id"] = model_config.get("id", "")
            all_papers.append(p)

        # arXiv 请求间隔，避免触发频率限制
        if len(queries) > 1:
            time.sleep(3)

    return all_papers


# ─────────────────────────────────────────────
# AI 处理层
# ─────────────────────────────────────────────

def translate_document(content: str, title: str, api_key: str,
                       model: str = DEFAULT_MODEL) -> dict:
    """调用百炼 API 翻译文档"""
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=BAILIAN_BASE_URL)

    # 截取前 3000 字符进行翻译（避免超长）
    content_to_translate = content[:3000]

    system_prompt = """你是 AI 技术领域翻译专家。将以下英文技术文档翻译为中文。
要求：
1. 保留技术术语准确性（如 MoE、Attention、Token 等保留英文）
2. 专有名词如 PyTorch、CUDA、HuggingFace 等保留英文
3. 语言流畅自然，适合技术博客读者
4. 保持 Markdown 格式

严格按以下 JSON 格式输出：
{"translated_title": "...", "translated_content": "..."}"""

    user_prompt = f"文档标题：{title}\n\n文档内容：\n{content_to_translate}"

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=4000,
        )
        result_text = response.choices[0].message.content.strip()
        if result_text.startswith("```"):
            result_text = re.sub(r"^```(?:json)?\s*", "", result_text)
            result_text = re.sub(r"\s*```$", "", result_text)
        result = json.loads(result_text)
        return {
            "translated_title": result.get("translated_title", title),
            "translated_content": result.get("translated_content", ""),
        }
    except Exception as e:
        print(f"    [WARN] 翻译失败: {e}")
        return {"translated_title": title, "translated_content": ""}


def process_paper_ai(paper: dict, api_key: str, model: str = DEFAULT_MODEL) -> dict:
    """调用百炼 API 处理论文（翻译+总结+评分）"""
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=BAILIAN_BASE_URL)

    system_prompt = """你是 AI 领域论文分析专家。对以下英文论文摘要执行：
1. 将标题翻译为中文
2. 将摘要翻译为中文
3. 生成一句话中文总结（30字以内）
4. 评分（1-10）：novelty（新颖性）、practicality（实用性）、popularity（热度）

严格按 JSON 格式输出：
{"translated_title": "...", "translated_abstract": "...", "one_line_summary": "...", "scores": {"novelty": N, "practicality": N, "popularity": N}}"""

    user_prompt = f"论文标题：{paper['title']}\n\n论文摘要：\n{paper['abstract']}"

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=4000,
        )
        result_text = response.choices[0].message.content.strip()
        if result_text.startswith("```"):
            result_text = re.sub(r"^```(?:json)?\s*", "", result_text)
            result_text = re.sub(r"\s*```$", "", result_text)
        return json.loads(result_text)
    except Exception as e:
        print(f"    [WARN] 论文 AI 处理失败: {e}")
        return {}


# ─────────────────────────────────────────────
# 存储层
# ─────────────────────────────────────────────

def save_github_doc(result: dict, translated_content: str = ""):
    """保存 GitHub 文档到 GitHub文档/ 目录"""
    GITHUB_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    repo = result.get("repo", "unknown")
    safe_name = repo.replace("/", "_")

    # 保存原文
    orig_path = GITHUB_DOCS_DIR / f"{safe_name}_README_原文.md"
    orig_path.write_text(result["content"], encoding="utf-8")

    # 保存翻译
    if translated_content:
        cn_path = GITHUB_DOCS_DIR / f"{safe_name}_README_中文.md"
        cn_path.write_text(translated_content, encoding="utf-8")

    return orig_path


def save_paper(paper: dict, ai_result: dict, model_id: str = "",
               full_text_sections: list = None,
               translated_full_sections: list = None,
               split_threshold: int = SPLIT_THRESHOLD):
    """
    保存论文到 论文库/{model_id}/{paper_subdir}/ 目录。
    支持全文拆分存储与模型索引生成。
    """
    arxiv_id = paper["arxiv_id"]

    # 确定目录结构
    if model_id:
        safe_model = sanitize_dirname(model_id)
        safe_paper = sanitize_dirname(arxiv_id)[:60] or sanitize_dirname(paper.get("title", "unknown"))[:60]
        paper_root = PAPERS_DIR / safe_model / safe_paper
    else:
        today = datetime.now().strftime("%Y-%m-%d")
        paper_root = PAPERS_DIR / today
        safe_model = ""

    paper_root.mkdir(parents=True, exist_ok=True)
    filepath = paper_root / "paper.md"

    # ── 拆分全文和翻译 ──
    file_structure = "single"
    ft_files = []
    ftr_files = []

    if full_text_sections:
        total_ft = sum(len(b) for _, b in full_text_sections)
        if total_ft > split_threshold and model_id:
            ft_dir = paper_root / "full_text"
            ft_files = split_paper_chapters(full_text_sections, ft_dir, "full_text", split_threshold)
            file_structure = "split"

    if translated_full_sections:
        total_ftr = sum(len(b) for _, b in translated_full_sections)
        if total_ftr > split_threshold and model_id:
            ftr_dir = paper_root / "full_translation"
            ftr_files = split_paper_chapters(translated_full_sections, ftr_dir, "full_translation", split_threshold)
            file_structure = "split"

    # ── 构建 paper.md ──
    lines = [
        f"# {paper['title']}",
        "",
        f"**中文标题**: {ai_result.get('translated_title', '')}",
        "",
        "| 字段 | 值 |",
        "|------|-----|",
        f"| arXiv ID | {arxiv_id} |",
        f"| 作者 | {paper.get('authors', '')} |",
        f"| 发布日期 | {paper.get('published', '')} |",
        f"| 来源 | arXiv |",
        f"| 关联模型 | {paper.get('model_name', model_id)} |",
        "",
        "## 英文摘要",
        "",
        paper["abstract"],
        "",
        "## 中文翻译",
        "",
        ai_result.get("translated_abstract", ""),
        "",
        "## 一句话总结",
        "",
        f"**一句话总结**: {ai_result.get('one_line_summary', '')}",
        "",
    ]

    # 评分
    scores = ai_result.get("scores")
    if scores:
        lines.extend([
            "## 评分",
            "",
            f"**新颖性**: {scores.get('novelty', '-')}/10",
            f"**实用性**: {scores.get('practicality', '-')}/10",
            f"**热度**: {scores.get('popularity', '-')}/10",
            "",
        ])

    lines.extend([
        "## 链接",
        "",
        f"- arXiv: [{arxiv_id}](https://arxiv.org/abs/{arxiv_id})",
        "",
    ])

    # 论文全文
    if full_text_sections:
        lines.append("## 论文全文")
        lines.append("")
        if ft_files:
            lines.append("### 章节目录（全文已按章节拆分存储）")
            lines.append("")
            lines.append("| 序号 | 章节 | 文件 |")
            lines.append("|------|------|------|")
            for i, (fname, fheading) in enumerate(ft_files, 1):
                lines.append(f"| {i} | {fheading} | [查看](./full_text/{fname}) |")
            lines.append("")
        else:
            for heading, body in full_text_sections:
                lines.append(f"### {heading}")
                lines.append("")
                lines.append(body)
                lines.append("")

    # 全文翻译
    if translated_full_sections:
        lines.append("## 全文翻译")
        lines.append("")
        if ftr_files:
            lines.append("### 章节目录（翻译已按章节拆分存储）")
            lines.append("")
            lines.append("| 序号 | 章节 | 文件 |")
            lines.append("|------|------|------|")
            for i, (fname, fheading) in enumerate(ftr_files, 1):
                lines.append(f"| {i} | {fheading} | [查看](./full_translation/{fname}) |")
            lines.append("")
        else:
            for heading, body in translated_full_sections:
                lines.append(f"### {heading}")
                lines.append("")
                lines.append(body)
                lines.append("")

    lines.extend([
        "---",
        f"*由 `fetch_top_models.py` 自动抓取 | 关联模型: {paper.get('model_name', '')}*",
    ])

    filepath.write_text("\n".join(lines), encoding="utf-8")

    # 更新全局索引
    _update_paper_index(arxiv_id, paper, ai_result, model_id, file_structure,
                        str(filepath.relative_to(PROJECT_ROOT)))

    # 更新模型目录索引
    if model_id:
        generate_model_index(PAPERS_DIR / safe_model)

    return filepath


def _update_paper_index(arxiv_id: str, paper: dict, ai_result: dict,
                         model_id: str, file_structure: str, path: str):
    """更新 .paper_index.json"""
    index_file = PAPERS_DIR / ".paper_index.json"
    index = {"papers": {}}
    if index_file.exists():
        try:
            index = json.loads(index_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass

    scores = ai_result.get("scores")
    index["papers"][arxiv_id] = {
        "title": paper["title"],
        "translated_title": ai_result.get("translated_title", ""),
        "date": datetime.now().strftime("%Y-%m-%d"),
        "path": path,
        "source": "arXiv",
        "model": paper.get("model_name", ""),
        "model_id": model_id,
        "scores": scores,
        "has_full_text": full_text_sections is not None and len(full_text_sections) > 0,
        "file_structure": file_structure,
    }
    index_file.write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ─────────────────────────────────────────────
# 知识闭环层
# ─────────────────────────────────────────────

def trigger_knowledge_rebuild():
    """触发知识库重建和勾稽验证更新"""
    print("\n  [联动] 触发知识库索引重建...")
    try:
        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "knowledge_base.py"), "build"],
            cwd=str(PROJECT_ROOT), timeout=60
        )
    except Exception as e:
        print(f"    [WARN] 知识库重建失败: {e}")

    print("  [联动] 触发勾稽验证更新...")
    try:
        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "verify_crossref.py"), "verify"],
            cwd=str(PROJECT_ROOT), timeout=120
        )
    except Exception as e:
        print(f"    [WARN] 勾稽验证更新失败: {e}")


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Top N 大模型自动化知识体系构建")
    parser.add_argument("--top-n", type=int, default=0, help="处理前 N 个模型")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="配置文件路径")
    parser.add_argument("--model", type=str, default="", help="单模型测试模式（模型 ID 或名称）")
    parser.add_argument("--no-process", action="store_true", help="仅抓取，不调用 AI 翻译/总结")
    parser.add_argument("--no-rebuild", action="store_true", help="不触发知识库重建")
    parser.add_argument("--github-only", action="store_true", help="仅抓取 GitHub 文档")
    parser.add_argument("--arxiv-only", action="store_true", help="仅抓取 arXiv 论文")
    parser.add_argument("--hf-only", action="store_true", help="仅抓取 HuggingFace 文档")
    parser.add_argument("--no-proxy-check", action="store_true", help="跳过代理连通性检测")
    parser.add_argument("--full-text", action="store_true", help="启用论文全文抓取（arXiv HTML/PDF）")
    parser.add_argument("--translate-full", action="store_true", help="启用全文分章节翻译（需配合 --full-text）")
    args = parser.parse_args()

    print()
    print("=" * 56)
    print("  Top N 大模型 — 自动化知识体系构建")
    print("=" * 56)
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 代理检测
    if not args.no_proxy_check:
        print("\n  [检测] 代理连通性...")
        check_proxy()
    else:
        print("\n  [检测] 跳过代理检测（--no-proxy-check）")

    # 加载配置
    models = load_config(args.config, top_n=args.top_n, model_id=args.model)
    print(f"\n  [配置] 待处理模型: {len(models)} 个")
    for m in models:
        print(f"    - {m['name']} ({m['organization']}) [{m.get('priority', '—')}]")

    # API Key
    api_key = None
    if not args.no_process:
        api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if not api_key:
            print("\n  [WARN] 未找到 DASHSCOPE_API_KEY，将跳过 AI 处理")
        else:
            print(f"\n  [API] Key: {api_key[:6]}...{api_key[-4:]}")

    # 加载增量索引
    fetch_index = load_fetch_index()

    # 统计
    stats = {"github": 0, "hf": 0, "papers": 0, "translated": 0, "skipped": 0}
    start_time = time.time()

    # 逐模型处理
    for idx, model_config in enumerate(models, 1):
        model_name = model_config.get("name", "")
        model_id = model_config.get("id", "")
        print(f"\n{'─' * 48}")
        print(f"  [{idx}/{len(models)}] {model_name} ({model_config.get('organization', '')})")
        print(f"{'─' * 48}")

        # 1. GitHub 文档
        if not args.arxiv_only and not args.hf_only:
            print(f"\n  [GitHub] 抓取文档...")
            gh_results = fetch_all_github_docs(model_config, fetch_index)
            for r in gh_results:
                if r["status"] == "ok" and r["content"]:
                    translated = ""
                    if api_key:
                        print(f"    [AI] 翻译 {r['repo']}...")
                        tr = translate_document(r["content"], r["repo"], api_key)
                        translated = tr.get("translated_content", "")
                        if translated:
                            stats["translated"] += 1
                    save_github_doc(r, translated)
                    stats["github"] += 1
                    # 更新索引
                    fetch_index.setdefault("fetched", {})[f"github:{r['repo']}"] = {
                        "time": datetime.now().isoformat(),
                        "model": model_id,
                    }
                elif r["status"] != "ok":
                    stats["skipped"] += 1

        # 2. HuggingFace 文档
        if not args.arxiv_only and not args.github_only:
            print(f"\n  [HuggingFace] 抓取模型卡...")
            hf_results = fetch_all_hf_docs(model_config, fetch_index)
            for r in hf_results:
                if r["status"] in ("ok", "api_only") and r["content"]:
                    translated = ""
                    if api_key and r["status"] == "ok":
                        mid = r.get("model_id", "")
                        print(f"    [AI] 翻译 {mid}...")
                        tr = translate_document(r["content"], mid, api_key)
                        translated = tr.get("translated_content", "")
                        if translated:
                            stats["translated"] += 1
                    save_github_doc(r, translated)
                    stats["hf"] += 1
                    fetch_index.setdefault("fetched", {})[f"hf:{r.get('model_id', '')}"] = {
                        "time": datetime.now().isoformat(),
                        "model": model_id,
                    }
                else:
                    stats["skipped"] += 1

        # 3. arXiv 论文
        if not args.github_only and not args.hf_only:
            print(f"\n  [arXiv] 搜索论文...")
            papers = fetch_all_arxiv_papers(model_config, fetch_index)
            for p in papers:
                ai_result = {}
                full_text_sections = None
                translated_full_sections = None

                # 全文抓取
                if args.full_text and p.get("arxiv_id"):
                    print(f"    [全文] 抓取: {p['title'][:50]}...")
                    full_result = fetch_paper_full_text(p["arxiv_id"])
                    if full_result["source"]:
                        full_text_sections = full_result["sections"]
                        print(f"    [全文] 成功: {len(full_result['sections'])} 章节, "
                              f"{len(full_result['full_text'])} 字符")
                    time.sleep(1)

                # AI 处理（摘要翻译+总结+评分）
                if api_key:
                    print(f"    [AI] 处理: {p['title'][:50]}...")
                    ai_result = process_paper_ai(p, api_key)
                    if ai_result:
                        stats["translated"] += 1

                # 全文翻译
                if args.translate_full and api_key and full_text_sections:
                    print(f"    [AI] 全文翻译...")
                    translated_full_sections = translate_full_text(
                        full_text_sections, p["title"], api_key
                    )
                    print(f"    [全文翻译] 完成: {len(translated_full_sections)} 章节")

                save_paper(p, ai_result, model_id,
                           full_text_sections=full_text_sections,
                           translated_full_sections=translated_full_sections)
                stats["papers"] += 1
                fetch_index.setdefault("fetched", {})[f"arxiv:{p['arxiv_id']}"] = {
                    "time": datetime.now().isoformat(),
                    "model": model_id,
                }
                time.sleep(1)  # 避免 arXiv 频率限制

    # 保存增量索引
    save_fetch_index(fetch_index)

    # 统计
    elapsed = time.time() - start_time
    print(f"\n{'=' * 56}")
    print(f"  抓取完成")
    print(f"{'=' * 56}")
    print(f"  GitHub 文档: {stats['github']} 个")
    print(f"  HF 模型卡: {stats['hf']} 个")
    print(f"  arXiv 论文: {stats['papers']} 篇")
    print(f"  AI 翻译/总结: {stats['translated']} 次")
    print(f"  跳过(已存在): {stats['skipped']} 个")
    print(f"  耗时: {elapsed:.1f}s")

    # 知识闭环
    if not args.no_rebuild and (stats["github"] > 0 or stats["papers"] > 0):
        trigger_knowledge_rebuild()

    print()


if __name__ == "__main__":
    main()
