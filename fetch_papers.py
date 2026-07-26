#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI 论文抓取与知识库构建 — 多数据源论文聚合、翻译、结构化存储

功能：
  1. 从 HuggingFace Daily Papers 抓取社区投票筛选的高质量论文（最高优先级）
  2. 从 arXiv cs.CL / cs.AI / cs.LG 抓取最新论文（补充来源）
  3. 调用百炼大模型 API 翻译摘要 + 生成一句话中文总结 + 可选评分
  4. 结构化 Markdown 存储到 论文库/ 目录，按日期组织
  5. 维护论文索引和每日报告

依赖：
  pip install requests beautifulsoup4 openai

环境变量：
  DASHSCOPE_API_KEY — 百炼平台 API Key（翻译/总结时必须）

用法：
  python fetch_papers.py                          # 默认：HF + arXiv，翻译+总结
  python fetch_papers.py --no-process             # 仅抓取，不调用 AI
  python fetch_papers.py --scoring                # 启用新颖性/实用性/热度评分
  python fetch_papers.py --date 2026-07-24        # 指定 HF Daily Papers 日期
  python fetch_papers.py --hf-only / --arxiv-only # 限定数据源
  python fetch_papers.py --max-papers 15          # 每源最大论文数
"""

import os
import re
import sys
import json
import time
import argparse
import requests
from datetime import datetime, date
from pathlib import Path
from bs4 import BeautifulSoup
from proxy_check import check_proxy

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────

# HuggingFace Daily Papers API
HF_PAPERS_API = "https://huggingface.co/api/daily_papers"

# arXiv API
ARXIV_API_URL = "http://export.arxiv.org/api/query"

# arXiv 目标分类
ARXIV_CATEGORIES = ["cs.CL", "cs.AI", "cs.LG"]

# 代理配置（CokePLUS 代理）
PROXY = {
    "http": "http://127.0.0.1:7890",
    "https": "http://127.0.0.1:7890",
}

# 全局 Session（连接复用）
_session = requests.Session()
_session.proxies.update(PROXY)

# 输出目录
OUTPUT_DIR = "论文库"

# 索引文件名（JSON 中间格式，用于去重）
INDEX_JSON = ".paper_index.json"

# 百炼 API 配置
BAILIAN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-plus"

# 每源默认最大论文数
DEFAULT_MAX_PAPERS = 20

# 全文抓取配置
TRANSLATION_CHUNK_SIZE = 6000 # 翻译分块大小（字符），避免单次 API 超限
SPLIT_THRESHOLD = 30000       # 论文拆分字符阈值（单文件超过此值则按章节拆分）


# ─────────────────────────────────────────────
# 数据抓取层
# ─────────────────────────────────────────────

def fetch_hf_daily_papers(target_date: str = None, max_papers: int = DEFAULT_MAX_PAPERS) -> list:
    """
    从 HuggingFace Daily Papers API 抓取论文。

    Args:
        target_date: 日期字符串 YYYY-MM-DD（默认今天）
        max_papers: 最大获取数量

    Returns:
        论文列表，每篇为标准化 dict
    """
    if not target_date:
        target_date = date.today().strftime("%Y-%m-%d")

    url = f"{HF_PAPERS_API}?date={target_date}"
    print(f"\n  [HF] 抓取 Daily Papers（日期: {target_date}）...")

    try:
        resp = _session.get(url, timeout=15)
        if resp.status_code != 200:
            print(f"    [WARN] HF API 返回 {resp.status_code}，跳过")
            return []

        data = resp.json()
        if not data:
            print(f"    [INFO] 该日期无论文数据")
            return []

        papers = []
        for item in data[:max_papers]:
            paper_info = item.get("paper", item)
            arxiv_id = paper_info.get("id", "")

            # 提取 arXiv ID（去除版本号后缀）
            clean_id = arxiv_id.split("v")[0] if arxiv_id else ""

            # 提取作者列表
            authors = paper_info.get("authors", [])
            author_names = [a.get("name", "") for a in authors] if isinstance(authors, list) else []

            # 提取代码仓库链接
            github_repo = paper_info.get("githubRepo", "") or ""
            project_page = paper_info.get("projectPage", "") or ""

            # 提取机构名称（可能是 dict 或 str）
            org_raw = paper_info.get("organization", "") or ""
            if isinstance(org_raw, dict):
                org_name = org_raw.get("fullname", "") or org_raw.get("name", "") or ""
            else:
                org_name = str(org_raw)

            papers.append({
                "arxiv_id": clean_id,
                "title": paper_info.get("title", "").strip(),
                "authors": author_names,
                "abstract": paper_info.get("summary", "").strip(),
                "pdf_url": f"https://arxiv.org/pdf/{clean_id}",
                "abs_url": f"https://arxiv.org/abs/{clean_id}",
                "github_url": github_repo,
                "project_url": project_page,
                "upvotes": paper_info.get("upvotes", 0),
                "categories": [],
                "organization": org_name,
                "published_at": paper_info.get("publishedAt", "") or "",
                "source": "huggingface_daily",
                "date": target_date,
            })

        print(f"    [PASS] 获取 {len(papers)} 篇论文")
        return papers

    except requests.RequestException as e:
        print(f"    [FAIL] HF API 请求失败: {e}")
        return []


def fetch_arxiv_papers(categories: list = None, max_papers: int = DEFAULT_MAX_PAPERS) -> list:
    """
    从 arXiv API 抓取指定分类的最新论文。

    Args:
        categories: arXiv 分类列表（默认使用 ARXIV_CATEGORIES）
        max_papers: 最大获取数量

    Returns:
        论文列表，每篇为标准化 dict
    """
    if categories is None:
        categories = ARXIV_CATEGORIES

    # 构建查询：多分类 OR 组合
    cat_query = " OR ".join([f"cat:{cat}" for cat in categories])

    params = {
        "search_query": cat_query,
        "start": 0,
        "max_results": max_papers,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }

    print(f"\n  [arXiv] 抓取论文（分类: {', '.join(categories)}）...")

    try:
        resp = _session.get(ARXIV_API_URL, params=params, timeout=20)
        if resp.status_code != 200:
            print(f"    [WARN] arXiv API 返回 {resp.status_code}，跳过")
            return []

        # 解析 Atom XML
        soup = BeautifulSoup(resp.text, "xml")
        entries = soup.find_all("entry")

        if not entries:
            print(f"    [INFO] 未获取到论文")
            return []

        papers = []
        today_str = date.today().strftime("%Y-%m-%d")

        for entry in entries:
            # 提取 arXiv ID
            id_url = entry.find("id")
            if not id_url:
                continue
            full_id = id_url.text.strip()
            # 从 URL 提取 ID（如 http://arxiv.org/abs/2607.21574v1 -> 2607.21574）
            arxiv_id = full_id.split("/abs/")[-1] if "/abs/" in full_id else full_id
            clean_id = arxiv_id.split("v")[0]

            # 提取标题
            title_tag = entry.find("title")
            title = re.sub(r"\s+", " ", title_tag.text.strip()) if title_tag else ""

            # 提取摘要
            summary_tag = entry.find("summary")
            abstract = re.sub(r"\s+", " ", summary_tag.text.strip()) if summary_tag else ""

            # 提取作者
            author_tags = entry.find_all("author")
            authors = [a.find("name").text.strip() for a in author_tags if a.find("name")]

            # 提取 PDF 链接
            pdf_url = ""
            for link in entry.find_all("link"):
                if link.get("title") == "pdf":
                    pdf_url = link.get("href", "")
                    break

            # 提取分类
            primary_cat = entry.find("arxiv:primary_category")
            cat_term = primary_cat.get("term", "") if primary_cat else ""
            all_cats = [c.get("term", "") for c in entry.find_all("category")]

            # 提取发表日期
            published = entry.find("published")
            pub_date = published.text.strip()[:10] if published else today_str

            papers.append({
                "arxiv_id": clean_id,
                "title": title,
                "authors": authors,
                "abstract": abstract,
                "pdf_url": pdf_url or f"https://arxiv.org/pdf/{clean_id}",
                "abs_url": f"https://arxiv.org/abs/{clean_id}",
                "github_url": "",
                "project_url": "",
                "upvotes": 0,
                "categories": all_cats,
                "organization": "",
                "published_at": pub_date,
                "source": "arxiv",
                "date": today_str,
            })

        print(f"    [PASS] 获取 {len(papers)} 篇论文")
        return papers

    except requests.RequestException as e:
        print(f"    [FAIL] arXiv API 请求失败: {e}")
        return []


# ─────────────────────────────────────────────
# 全文抓取层
# ─────────────────────────────────────────────

def fetch_paper_full_text(arxiv_id: str) -> dict:
    """
    从 arXiv 获取论文全文内容。

    优先级：
      1. arXiv HTML 版本（结构化全文）
      2. arXiv PDF 文本提取（降级方案）

    Returns:
        {
            "full_text": str,           # 全文纯文本
            "sections": [(heading, body), ...],  # 按章节组织
            "source": "html" | "pdf" | None,
        }
    """
    result = {"full_text": "", "sections": [], "source": None}

    # 1. 尝试 arXiv HTML
    html_url = f"https://arxiv.org/html/{arxiv_id}"
    print(f"    [全文] 尝试 HTML: {html_url}")
    try:
        resp = _session.get(html_url, timeout=30)
        if resp.status_code == 200 and len(resp.text) > 500:
            sections = _parse_arxiv_html(resp.text)
            if sections:
                full_text = "\n\n".join(
                    f"### {heading}\n{body}" for heading, body in sections
                )
                result["sections"] = sections
                result["full_text"] = full_text
                result["source"] = "html"
                print(f"    [全文] HTML 获取成功: {len(sections)} 章节, {len(full_text)} 字符")
    except requests.RequestException as e:
        print(f"    [全文] HTML 请求失败: {e}")

    # 2. 降级：尝试 PDF 文本提取
    if not result["source"]:
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
        print(f"    [全文] 尝试 PDF: {pdf_url}")
        try:
            resp = _session.get(pdf_url, timeout=30)
            if resp.status_code == 200 and len(resp.content) > 1000:
                text = _extract_text_from_pdf(resp.content)
                if text and len(text) > 200:
                    sections = _split_into_sections(text)
                    result["sections"] = sections
                    result["full_text"] = "\n\n".join(
                        f"### {heading}\n{body}" for heading, body in sections
                    )
                    result["source"] = "pdf"
                    print(f"    [全文] PDF 提取成功: {len(sections)} 章节, {len(text)} 字符")
        except requests.RequestException as e:
            print(f"    [全文] PDF 请求失败: {e}")

    return result


def _parse_arxiv_html(html_content: str) -> list:
    """
    解析 arXiv HTML 页面，提取论文各章节内容。

    Returns:
        [(heading, body_text), ...] 按章节组织的列表
    """
    soup = BeautifulSoup(html_content, "html.parser")

    # arXiv HTML 论文的正文通常在 <article> 或 class="ltx_content" 内
    article = soup.find("article") or soup.find(class_="ltx_content") or soup.find("body")
    if not article:
        return []

    sections = []
    # 查找所有标题标签（h1-h6）
    current_heading = "Abstract"
    current_lines = []

    for elem in article.descendants:
        if elem.name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            # 保存前一节
            if current_lines:
                body = "\n".join(current_lines).strip()
                if body:
                    sections.append((current_heading, body))
            current_heading = elem.get_text(strip=True)
            current_lines = []
        elif elem.name == "p":
            text = elem.get_text(strip=True)
            if text:
                current_lines.append(text)
        elif elem.name in ("table", "figure", "math"):
            # 保留公式/表格的文本表示
            text = elem.get_text(strip=True)
            if text:
                current_lines.append(f"[{elem.name}] {text}")

    # 保存最后一节
    if current_lines:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_heading, body))

    return sections


def _extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """
    从 PDF 字节中提取文本（轻量级方案，不引入重量级依赖）。
    使用简单的文本流提取，适用于大部分 arXiv PDF。
    """
    # 轻量级 PDF 文本提取：查找 BT...ET 文本块中的文本
    text_parts = []
    try:
        # 将 PDF 内容按行分割，提取可读文本
        content = pdf_bytes.decode("latin-1", errors="ignore")
        # 查找 stream...endstream 之间的内容
        import re as _re
        streams = _re.findall(r'stream\r?\n(.*?)\r?\nendstream', content, _re.DOTALL)
        for stream in streams:
            # 提取 Tj 和 TJ 操作符中的文本
            # Tj: (text) Tj
            tj_matches = _re.findall(r'\(([^)]*)\)\s*Tj', stream)
            text_parts.extend(tj_matches)
            # TJ: [(text) num (text) ...] TJ
            tj_array = _re.findall(r'\[(.*?)\]\s*TJ', stream)
            for arr in tj_array:
                str_matches = _re.findall(r'\(([^)]*)\)', arr)
                text_parts.extend(str_matches)
    except Exception:
        pass

    raw_text = " ".join(text_parts)
    # 清理：去除多余空白和特殊字符
    clean = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', raw_text)
    clean = re.sub(r'\s+', ' ', clean).strip()
    return clean


def _split_into_sections(text: str) -> list:
    """
    将纯文本按论文章节标题拆分为 [(heading, body), ...] 列表。
    识别常见论文章节标题模式。
    """
    # 常见论文章节标题模式
    section_pattern = re.compile(
        r'^\s*(\d+\.?\s*)?'
        r'(Abstract|Introduction|Related Work|Background|Method|Methodology|'
        r'Approach|Model|Architecture|Experiments|Experimental Setup|'
        r'Results|Evaluation|Analysis|Discussion|Conclusion|Future Work|'
        r'Acknowledgements|References|Appendix)'
        r'[\s:]*$',
        re.IGNORECASE | re.MULTILINE
    )

    sections = []
    last_end = 0
    current_heading = "Preamble"

    for match in section_pattern.finditer(text):
        # 保存前一节
        body = text[last_end:match.start()].strip()
        if body and current_heading:
            sections.append((current_heading, body))
        current_heading = match.group(0).strip()
        last_end = match.end()

    # 保存最后一节
    body = text[last_end:].strip()
    if body:
        sections.append((current_heading, body))

    # 如果未检测到任何章节，将整段作为一个章节
    if not sections:
        sections = [("Full Text", text)]

    return sections



# ─────────────────────────────────────────────
# AI 处理层
# ─────────────────────────────────────────────

def process_paper(abstract: str, title: str, api_key: str,
                  model: str = DEFAULT_MODEL, enable_scoring: bool = False,
                  full_text: str = "") -> dict:
    """
    调用百炼 API 对论文摘要（或全文）进行翻译 + 总结 + 可选评分。
    若提供 full_text，则基于全文生成更精准的总结。

    Returns:
        {
            "translated_title": str,
            "translated_abstract": str,
            "one_line_summary": str,
            "scores": {"novelty": int, "practicality": int, "popularity": int} | None
        }
    """
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=BAILIAN_BASE_URL)

    # 构建 Prompt
    scoring_instruction = ""
    if enable_scoring:
        scoring_instruction = """
4. 对该论文进行评分（1-10分），评估维度：
   - novelty（新颖性）：研究思路/方法是否创新
   - practicality（实用性）：是否有实际应用价值
   - popularity（热度）：是否容易引起社区关注"""

    scoring_output = ""
    if enable_scoring:
        scoring_output = ', "scores": {"novelty": N, "practicality": N, "popularity": N}'

    system_prompt = f"""你是 AI 领域论文分析专家，精通英文到中文的技术翻译。
对以下英文论文摘要执行以下处理：
1. 将标题翻译为中文（保留技术术语准确性，专有名词如 PyTorch、Transformer、CUDA 等保留英文）
2. 将摘要全文翻译为中文（保留技术术语准确性，语言流畅自然）
3. 生成一句话中文总结（30字以内，概括论文核心贡献，便于快速浏览筛选）{scoring_instruction}

严格按以下 JSON 格式输出，不要添加任何其他内容：
{{"translated_title": "...", "translated_abstract": "...", "one_line_summary": "..."{scoring_output}}}"""

    # 若有全文，截取前 4000 字符作为补充上下文
    context_text = abstract
    if full_text:
        context_text = abstract + "\n\n[论文全文节选]:\n" + full_text[:4000]

    user_prompt = f"论文标题：{title}\n\n论文摘要：\n{context_text}"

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

        # 尝试解析 JSON
        # 去除可能的 markdown 代码块包裹
        if result_text.startswith("```"):
            result_text = re.sub(r"^```(?:json)?\s*", "", result_text)
            result_text = re.sub(r"\s*```$", "", result_text)

        result = json.loads(result_text)
        return {
            "translated_title": result.get("translated_title", ""),
            "translated_abstract": result.get("translated_abstract", ""),
            "one_line_summary": result.get("one_line_summary", ""),
            "scores": result.get("scores") if enable_scoring else None,
        }

    except json.JSONDecodeError:
        # JSON 解析失败，将整段文本作为翻译结果
        print(f"    [WARN] AI 返回非 JSON 格式，降级处理")
        return {
            "translated_title": "",
            "translated_abstract": result_text,
            "one_line_summary": "（总结生成失败）",
            "scores": None,
        }

    except Exception as e:
        elapsed_str = ""
        err_str = str(e)
        if "Unauthorized" in err_str or "InvalidApiKey" in err_str:
            print(f"    [FAIL] API Key 无效{elapsed_str}")
        elif "RateLimit" in err_str or "Throttling" in err_str:
            print(f"    [FAIL] API 限流{elapsed_str}，请稍后重试")
        else:
            print(f"    [FAIL] AI 处理失败: {type(e).__name__}: {e}")
        return None


def translate_full_text(sections: list, title: str, api_key: str,
                        model: str = DEFAULT_MODEL) -> list:
    """
    对论文全文进行分章节中文翻译。

    按章节逐段调用百炼 API 翻译，避免单次超限。
    保留专业术语原文，采用"中文（英文原文）"格式。
    对公式和算法伪代码保留原始格式。

    Args:
        sections: [(heading, body), ...] 章节列表
        title: 论文标题
        api_key: 百炼 API Key
        model: 模型名称

    Returns:
        [(heading, translated_body), ...] 翻译后的章节列表
    """
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=BAILIAN_BASE_URL)

    translated_sections = []

    for i, (heading, body) in enumerate(sections):
        print(f"    [翻译] 章节 {i+1}/{len(sections)}: {heading[:40]}... ({len(body)} 字符)")

        # 对超长章节分块翻译
        if len(body) > TRANSLATION_CHUNK_SIZE:
            translated_body = _translate_chunked(client, body, title, heading, model)
        else:
            translated_body = _translate_single(client, body, title, heading, model)

        translated_sections.append((heading, translated_body))
        time.sleep(0.5)  # API 调用间隔

    return translated_sections


def _translate_single(client, body: str, title: str, heading: str, model: str) -> str:
    """单章节翻译"""
    system_prompt = """你是 AI 技术领域翻译专家，精通英文到中文的技术翻译。
翻译以下论文章节内容。
要求：
1. 保留技术术语准确性，采用"中文（英文原文）"格式（如：混合专家模型（Mixture-of-Experts, MoE））
2. 专有名词如 PyTorch、CUDA、Transformer、Attention、KV Cache 等保留英文
3. 保留公式、算法伪代码、LaTeX 表达式的原始格式，仅翻译周围文字
4. 保留表格结构和数据
5. 语言流畅自然，适合技术博客读者

直接输出翻译结果，不要添加任何额外说明或标记。"""

    user_prompt = f"论文标题：{title}\n章节标题：{heading}\n\n章节内容：\n{body}"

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
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"    [WARN] 翻译失败: {e}")
        return f"[翻译失败] {body[:100]}..."


def _translate_chunked(client, body: str, title: str, heading: str, model: str) -> str:
    """分块翻译超长章节"""
    chunks = []
    for i in range(0, len(body), TRANSLATION_CHUNK_SIZE):
        chunks.append(body[i:i + TRANSLATION_CHUNK_SIZE])

    translated_parts = []
    for j, chunk in enumerate(chunks):
        print(f"      [分块] {j+1}/{len(chunks)} ({len(chunk)} 字符)")
        translated = _translate_single(client, chunk, title, f"{heading} (Part {j+1})", model)
        translated_parts.append(translated)
        time.sleep(0.5)

    return "\n\n".join(translated_parts)


# ─────────────────────────────────────────────
# 存储层
# ─────────────────────────────────────────────

def sanitize_filename(name: str, max_len: int = 80) -> str:
    """将字符串转为文件名安全的格式"""
    # 替换不安全字符
    safe = re.sub(r'[<>:"/\\|?*]', '_', name)
    safe = re.sub(r'\s+', ' ', safe).strip()
    if len(safe) > max_len:
        safe = safe[:max_len].rstrip()
    return safe


def sanitize_dirname(name: str) -> str:
    """将字符串转为目录名安全的 ASCII 标识符（小写+下划线）"""
    safe = re.sub(r'[^a-zA-Z0-9_]', '_', name)
    safe = re.sub(r'_+', '_', safe).strip('_')
    return safe.lower()


def split_paper_chapters(sections: list, output_dir: Path,
                         prefix: str = "", threshold: int = SPLIT_THRESHOLD) -> list:
    """
    将论文章节拆分为独立 Markdown 文件，写入 output_dir。

    拆分规则：
      - 以一级章节为拆分单位
      - 若单个章节超过 threshold，尝试按二级章节进一步拆分
      - 每个文件包含章节标题和完整内容，不做内容截断

    Args:
        sections: [(heading, body), ...] 章节列表
        output_dir: 章节文件输出目录
        prefix: 文件名前缀（如 "full_text" 或 "full_translation"）
        threshold: 单文件最大字符数，超过则尝试进一步拆分

    Returns:
        [(filename, heading), ...] 已生成的文件列表
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    files = []
    idx = 1

    for heading, body in sections:
        # 生成文件名
        safe_heading = sanitize_dirname(heading)[:40]
        if not safe_heading:
            safe_heading = f"section_{idx:02d}"
        filename = f"{idx:02d}_{safe_heading}.md"

        if len(body) <= threshold:
            # 单章节直接写入
            filepath = output_dir / filename
            filepath.write_text(f"# {heading}\n\n{body}\n", encoding="utf-8")
            files.append((filename, heading))
            idx += 1
        else:
            # 超长章节：尝试按二级标题进一步拆分
            sub_parts = _split_section_by_subsections(heading, body)
            if len(sub_parts) > 1:
                for j, (sub_heading, sub_body) in enumerate(sub_parts, 1):
                    safe_sub = sanitize_dirname(sub_heading)[:30]
                    if not safe_sub:
                        safe_sub = f"sub_{j:02d}"
                    sub_filename = f"{idx:02d}_{safe_sub}.md"
                    sub_filepath = output_dir / sub_filename
                    sub_filepath.write_text(
                        f"# {heading}\n\n## {sub_heading}\n\n{sub_body}\n",
                        encoding="utf-8"
                    )
                    files.append((sub_filename, f"{heading} > {sub_heading}"))
                    idx += 1
            else:
                # 无法进一步拆分，整体写入
                filepath = output_dir / filename
                filepath.write_text(f"# {heading}\n\n{body}\n", encoding="utf-8")
                files.append((filename, heading))
                idx += 1

    return files


def _split_section_by_subsections(heading: str, body: str) -> list:
    """
    将超长章节按二级标题（## 或 ### ）拆分为 [(sub_heading, sub_body), ...]。
    若未检测到二级标题，返回 [(heading, body)]（不拆分）。
    """
    # 匹配二级/三级标题
    pattern = re.compile(r'^(#{2,3})\s+(.+)$', re.MULTILINE)
    matches = list(pattern.finditer(body))

    if not matches:
        return [(heading, body)]

    parts = []
    prev_end = 0
    for i, m in enumerate(matches):
        if i > 0:
            sub_body = body[prev_end:m.start()].strip()
            parts.append((prev_heading, sub_body))
        prev_heading = m.group(2).strip()
        prev_end = m.end()

    # 最后一部分
    sub_body = body[prev_end:].strip()
    parts.append((prev_heading, sub_body))

    # 如果标题前还有内容，作为引言部分
    if matches[0].start() > 0:
        intro = body[:matches[0].start()].strip()
        if intro:
            parts.insert(0, (f"{heading} (续)", intro))

    return parts


def generate_model_index(model_dir: Path) -> None:
    """
    为模型主目录生成 index.json 和 index.md 索引文件。
    扫描所有子目录中的 paper.md，提取元信息并生成结构化索引。
    """
    if not model_dir.exists():
        return

    papers = []
    # 扫描所有子目录中的 paper.md
    for paper_dir in sorted(model_dir.iterdir()):
        if not paper_dir.is_dir() or paper_dir.name.startswith('.'):
            continue
        paper_md = paper_dir / "paper.md"
        if not paper_md.exists():
            continue

        # 从 paper.md 提取元信息
        meta = _extract_paper_meta(paper_md)
        meta["paper_dir"] = paper_dir.name
        meta["has_full_text"] = (paper_dir / "full_text").exists()
        meta["has_full_translation"] = (paper_dir / "full_translation").exists()

        # 统计拆分文件数
        ft_dir = paper_dir / "full_text"
        if ft_dir.exists():
            meta["full_text_files"] = len(list(ft_dir.glob("*.md")))
        ftr_dir = paper_dir / "full_translation"
        if ftr_dir.exists():
            meta["full_translation_files"] = len(list(ftr_dir.glob("*.md")))

        papers.append(meta)

    # 写入 index.json
    index_data = {
        "model": model_dir.name,
        "paper_count": len(papers),
        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "papers": papers,
    }
    (model_dir / "index.json").write_text(
        json.dumps(index_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 写入 index.md
    md_lines = [
        f"# {model_dir.name} — 论文索引",
        "",
        f"> 收录论文: {len(papers)} 篇",
        f"> 最后更新: {index_data['last_updated']}",
        "",
        "| 论文 | arXiv ID | 全文 | 翻译 | 章节数 |",
        "|------|----------|------|------|--------|",
    ]
    for p in papers:
        title = p.get("title", "—")
        arxiv_id = p.get("arxiv_id", "—")
        paper_link = f"[{title}](./{p['paper_dir']}/paper.md)"
        has_ft = "✅" if p.get("has_full_text") else "—"
        has_ftr = "✅" if p.get("has_full_translation") else "—"
        ft_count = p.get("full_text_files", 0)
        md_lines.append(f"| {paper_link} | {arxiv_id} | {has_ft} | {has_ftr} | {ft_count} |")

    md_lines.extend(["", "---", "", "*本索引由 `fetch_papers.py` 自动维护.*"])
    (model_dir / "index.md").write_text("\n".join(md_lines), encoding="utf-8")


def _extract_paper_meta(paper_path: Path) -> dict:
    """从 paper.md 提取基本元信息（标题、arXiv ID、日期等）"""
    meta = {"title": "", "arxiv_id": "", "date": "", "one_line_summary": ""}
    try:
        content = paper_path.read_text(encoding="utf-8", errors="ignore")
        # 提取标题（第一行 # 开头）
        title_match = re.match(r'^#\s+(.+)$', content, re.MULTILINE)
        if title_match:
            meta["title"] = title_match.group(1).strip()
        # 提取 arXiv ID
        id_match = re.search(r'arXiv ID\s*\|\s*(\S+)', content)
        if id_match:
            meta["arxiv_id"] = id_match.group(1).strip()
        # 提取发表日期
        date_match = re.search(r'发表日期\s*\|\s*(\S+)', content)
        if date_match:
            meta["date"] = date_match.group(1).strip()
        # 提取一句话总结
        summary_match = re.search(r'\*\*一句话总结\*\*:\s*(.+)', content)
        if summary_match:
            meta["one_line_summary"] = summary_match.group(1).strip()
    except OSError:
        pass
    return meta


def save_paper_markdown(paper: dict, output_dir: Path,
                        model_dir: str = "",
                        split_threshold: int = SPLIT_THRESHOLD) -> Path:
    """
    将单篇论文保存为独立 Markdown 文件。

    存储策略：
      - 若指定 model_dir：存储到 output_dir/{model_dir}/{paper_subdir}/paper.md
        并在 full_text/ 和 full_translation/ 子目录中存放拆分后的章节文件
      - 若未指定 model_dir：保持原有日期结构 output_dir/YYYY-MM-DD/{arxiv_id}.md

    Args:
        paper: 论文数据 dict
        output_dir: 论文库根目录（论文库/）
        model_dir: 模型目录名（如 "Kimi_K3"），为空则使用日期结构
        split_threshold: 全文拆分字符阈值

    Returns:
        paper.md 文件路径
    """
    full_sections = paper.get("full_text_sections", [])
    translated_sections = paper.get("translated_full_sections", [])

    # 确定存储路径
    if model_dir:
        safe_model = sanitize_dirname(model_dir)
        # 论文子目录：使用 arXiv ID 或安全化的标题
        paper_subdir = sanitize_dirname(
            paper.get("arxiv_id", "") or paper.get("title", "unknown")
        )[:60]
        if not paper_subdir:
            paper_subdir = "unknown"
        paper_root = output_dir / safe_model / paper_subdir
    else:
        paper_date = paper.get("date", date.today().strftime("%Y-%m-%d"))
        paper_root = output_dir / paper_date
        paper_subdir = ""

    paper_root.mkdir(parents=True, exist_ok=True)
    filepath = paper_root / "paper.md"

    # ── 拆分全文和翻译 ──
    file_structure = "single"
    ft_files = []  # [(filename, heading), ...]
    ftr_files = []

    if full_sections:
        total_ft = sum(len(b) for _, b in full_sections)
        if total_ft > split_threshold and model_dir:
            ft_dir = paper_root / "full_text"
            ft_files = split_paper_chapters(full_sections, ft_dir, "full_text", split_threshold)
            file_structure = "split"

    if translated_sections:
        total_ftr = sum(len(b) for _, b in translated_sections)
        if total_ftr > split_threshold and model_dir:
            ftr_dir = paper_root / "full_translation"
            ftr_files = split_paper_chapters(translated_sections, ftr_dir, "full_translation", split_threshold)
            file_structure = "split"

    # 记录到 paper 数据中，供索引使用
    paper["_file_structure"] = file_structure
    paper["_paper_root"] = str(paper_root.relative_to(output_dir.parent))

    # ── 构建 paper.md ──
    lines = []
    lines.append(f"# {paper['title']}")
    lines.append("")

    # 元信息块
    if paper.get("translated_title"):
        lines.append(f"> **中文标题**: {paper['translated_title']}")
    if paper.get("one_line_summary"):
        lines.append(f"> **一句话总结**: {paper['one_line_summary']}")
    if paper.get("scores"):
        s = paper["scores"]
        lines.append(f"> **新颖性**: {s.get('novelty', '?')}/10 | "
                      f"**实用性**: {s.get('practicality', '?')}/10 | "
                      f"**热度**: {s.get('popularity', '?')}/10")
    lines.append("")

    # 信息表格
    authors_str = ", ".join(paper.get("authors", [])[:5])
    if len(paper.get("authors", [])) > 5:
        authors_str += f" 等（共 {len(paper['authors'])} 位作者）"

    lines.append("| 字段 | 内容 |")
    lines.append("|------|------|")
    lines.append(f"| 作者 | {authors_str} |")
    if paper.get("organization"):
        lines.append(f"| 机构 | {paper['organization']} |")
    if paper.get("published_at"):
        lines.append(f"| 发表日期 | {paper['published_at'][:10]} |")
    source_label = "HuggingFace Daily Papers" if paper["source"] == "huggingface_daily" else "arXiv"
    lines.append(f"| 来源 | {source_label} |")
    lines.append(f"| arXiv ID | {paper['arxiv_id']} |")
    if paper.get("categories"):
        lines.append(f"| 分类 | {', '.join(paper['categories'][:3])} |")
    lines.append(f"| PDF | [链接]({paper['pdf_url']}) |")
    if paper.get("github_url"):
        lines.append(f"| 代码 | [仓库]({paper['github_url']}) |")
    if paper.get("project_url"):
        lines.append(f"| 项目页 | [链接]({paper['project_url']}) |")
    if paper.get("upvotes"):
        lines.append(f"| 社区投票 | {paper['upvotes']} |")
    if model_dir:
        lines.append(f"| 关联模型 | {model_dir} |")
    lines.append("")

    # 英文摘要
    lines.append("## 英文摘要")
    lines.append("")
    lines.append(paper.get("abstract", "（摘要未获取）"))
    lines.append("")

    # 中文翻译
    if paper.get("translated_abstract"):
        lines.append("## 中文翻译")
        lines.append("")
        lines.append(paper["translated_abstract"])
        lines.append("")

    # 论文全文
    if full_sections:
        lines.append("## 论文全文")
        lines.append("")
        if ft_files:
            # 拆分模式：写入章节目录索引
            lines.append("### 章节目录（全文已按章节拆分存储）")
            lines.append("")
            lines.append("| 序号 | 章节 | 文件 |")
            lines.append("|------|------|------|")
            for i, (fname, fheading) in enumerate(ft_files, 1):
                lines.append(f"| {i} | {fheading} | [查看](./full_text/{fname}) |")
            lines.append("")
        else:
            # 单文件模式：内联写入
            for heading, body in full_sections:
                lines.append(f"### {heading}")
                lines.append("")
                lines.append(body)
                lines.append("")

    # 全文翻译
    if translated_sections:
        lines.append("## 全文翻译")
        lines.append("")
        if ftr_files:
            # 拆分模式：写入章节目录索引
            lines.append("### 章节目录（翻译已按章节拆分存储）")
            lines.append("")
            lines.append("| 序号 | 章节 | 文件 |")
            lines.append("|------|------|------|")
            for i, (fname, fheading) in enumerate(ftr_files, 1):
                lines.append(f"| {i} | {fheading} | [查看](./full_translation/{fname}) |")
            lines.append("")
        else:
            # 单文件模式：内联写入
            for heading, body in translated_sections:
                lines.append(f"### {heading}")
                lines.append("")
                lines.append(body)
                lines.append("")

    content = "\n".join(lines)
    filepath.write_text(content, encoding="utf-8")

    # 若有模型目录，更新模型索引
    if model_dir:
        safe_model = sanitize_dirname(model_dir)
        generate_model_index(output_dir / safe_model)

    return filepath


def load_index(output_dir: Path) -> dict:
    """加载论文索引（JSON 中间格式）"""
    index_path = output_dir / INDEX_JSON
    if index_path.exists():
        try:
            return json.loads(index_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"papers": {}, "last_updated": ""}


def save_index(index: dict, output_dir: Path):
    """保存论文索引（JSON 中间格式）"""
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / INDEX_JSON
    index["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")


def render_index_markdown(index: dict, output_dir: Path):
    """将索引渲染为 Markdown 文件"""
    papers = index.get("papers", {})
    if not papers:
        return

    lines = [
        "# AI 论文索引",
        "",
        f"> 最后更新: {index.get('last_updated', '—')}",
        f"> 收录论文: {len(papers)} 篇",
        "",
        "| 日期 | 标题 | 一句话总结 | 来源 | 评分 |",
        "|------|------|------------|------|------|",
    ]

    # 按日期倒序排列
    sorted_papers = sorted(papers.items(), key=lambda x: x[1].get("date", ""), reverse=True)

    for arxiv_id, info in sorted_papers:
        date_str = info.get("date", "—")
        title = info.get("title", "—")
        # 根据文件组织方式生成链接
        model_id = info.get("model_id", "")
        if model_id:
            safe_model = sanitize_dirname(model_id)
            safe_id = sanitize_dirname(arxiv_id)[:60]
            title_link = f"[{title}](./{safe_model}/{safe_id}/paper.md)"
        else:
            title_link = f"[{title}](./{date_str}/{arxiv_id}.md)"
        summary = info.get("one_line_summary", "—")
        source = "HF" if info.get("source") == "huggingface_daily" else "arXiv"

        scores = info.get("scores")
        if scores:
            score_str = f"新{scores.get('novelty', '?')}/实{scores.get('practicality', '?')}/热{scores.get('popularity', '?')}"
        else:
            score_str = "—"

        lines.append(f"| {date_str} | {title_link} | {summary} | {source} | {score_str} |")

    lines.extend(["", "---", "", "*本索引由 `fetch_papers.py` 自动维护。*"])

    index_md_path = output_dir / "论文索引.md"
    index_md_path.write_text("\n".join(lines), encoding="utf-8")


def generate_daily_report(papers: list, output_dir: Path, report_date: str = None):
    """
    生成每日论文抓取报告。
    路径: output_dir/论文日报_YYYYMMDD.md
    """
    if not report_date:
        report_date = date.today().strftime("%Y-%m-%d")

    date_short = report_date.replace("-", "")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        f"# AI 论文日报 — {report_date}",
        "",
        f"> 生成时间: {now}",
        f"> 新增论文: {len(papers)} 篇",
        "",
    ]

    # 按来源分组
    hf_papers = [p for p in papers if p.get("source") == "huggingface_daily"]
    arxiv_papers = [p for p in papers if p.get("source") == "arxiv"]

    if hf_papers:
        lines.append("## HuggingFace Daily Papers")
        lines.append("")
        # 按投票数排序
        hf_sorted = sorted(hf_papers, key=lambda x: x.get("upvotes", 0), reverse=True)
        for i, p in enumerate(hf_sorted, 1):
            title = p.get("title", "无标题")
            summary = p.get("one_line_summary", "")
            upvotes = p.get("upvotes", 0)
            arxiv_id = p.get("arxiv_id", "")
            link = f"./{report_date}/{arxiv_id}.md"

            score_str = ""
            if p.get("scores"):
                s = p["scores"]
                score_str = f" | 新颖{s.get('novelty', '?')}/实用{s.get('practicality', '?')}/热度{s.get('popularity', '?')}"

            lines.append(f"### {i}. [{title}]({link})")
            lines.append(f"> {summary}")
            lines.append(f"> 投票: {upvotes}{score_str}")
            lines.append("")

    if arxiv_papers:
        lines.append("## arXiv 最新论文")
        lines.append("")
        for i, p in enumerate(arxiv_papers, 1):
            title = p.get("title", "无标题")
            summary = p.get("one_line_summary", "")
            arxiv_id = p.get("arxiv_id", "")
            cats = ", ".join(p.get("categories", [])[:2])
            link = f"./{report_date}/{arxiv_id}.md"

            score_str = ""
            if p.get("scores"):
                s = p["scores"]
                score_str = f" | 新颖{s.get('novelty', '?')}/实用{s.get('practicality', '?')}/热度{s.get('popularity', '?')}"

            lines.append(f"### {i}. [{title}]({link})")
            lines.append(f"> {summary}")
            lines.append(f"> 分类: {cats}{score_str}")
            lines.append("")

    # 统计
    translated = sum(1 for p in papers if p.get("translated_abstract"))
    scored = sum(1 for p in papers if p.get("scores"))

    lines.extend([
        "---",
        "",
        f"**统计**: 新增 {len(papers)} 篇 | 已翻译 {translated} 篇 | 已评分 {scored} 篇",
        "",
        "*本报告由 `fetch_papers.py` 自动生成。*",
    ])

    report_path = output_dir / f"论文日报_{date_short}.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

def main():
    # 前置校验：检测代理连通性
    check_proxy()

    parser = argparse.ArgumentParser(description="AI 论文抓取与知识库构建")
    parser.add_argument("--date", default=None,
                        help="HuggingFace Daily Papers 日期（YYYY-MM-DD，默认今天）")
    parser.add_argument("--max-papers", type=int, default=DEFAULT_MAX_PAPERS,
                        help=f"每源最大论文数（默认: {DEFAULT_MAX_PAPERS}）")
    parser.add_argument("--no-process", action="store_true",
                        help="仅抓取，不调用 AI 翻译/总结")
    parser.add_argument("--scoring", action="store_true",
                        help="启用新颖性/实用性/热度评分")
    parser.add_argument("--hf-only", action="store_true",
                        help="仅从 HuggingFace Daily Papers 抓取")
    parser.add_argument("--arxiv-only", action="store_true",
                        help="仅从 arXiv 抓取")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"AI 处理模型（默认: {DEFAULT_MODEL}）")
    parser.add_argument("--full-text", action="store_true",
                        help="启用论文全文抓取（arXiv HTML/PDF）")
    parser.add_argument("--translate-full", action="store_true",
                        help="启用全文分章节翻译（需配合 --full-text）")
    parser.add_argument("--model-dir", default="",
                        help="模型目录名（如 Kimi_K3），指定后论文按模型组织存储")
    parser.add_argument("--split-threshold", type=int, default=SPLIT_THRESHOLD,
                        help=f"全文拆分字符阈值（默认: {SPLIT_THRESHOLD}）")
    parser.add_argument("--output", default=OUTPUT_DIR,
                        help=f"输出目录（默认: {OUTPUT_DIR}）")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    target_date = args.date or date.today().strftime("%Y-%m-%d")
    start_time = time.time()

    # 打印头部
    print()
    print("=" * 56)
    print("  AI 论文抓取与知识库构建")
    print("=" * 56)
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  目标日期: {target_date}")
    print(f"  输出目录: {output_dir.resolve()}")
    print(f"  AI 处理: {'关闭' if args.no_process else '开启'}")
    if not args.no_process:
        print(f"  评分模式: {'开启' if args.scoring else '关闭'}")
        print(f"  处理模型: {args.model}")
    print(f"  全文抓取: {'开启' if args.full_text else '关闭'}")
    if args.full_text:
        print(f"  全文翻译: {'开启' if args.translate_full else '关闭'}")
    if args.model_dir:
        print(f"  模型目录: {args.model_dir}")
        print(f"  拆分阈值: {args.split_threshold} 字符")
    sources = []
    if not args.arxiv_only:
        sources.append("HuggingFace Daily Papers")
    if not args.hf_only:
        sources.append("arXiv")
    print(f"  数据源: {', '.join(sources)}")
    print()

    # 加载索引（去重）
    index = load_index(output_dir)
    known_ids = set(index.get("papers", {}).keys())
    print(f"[INFO] 已有索引: {len(known_ids)} 篇论文")

    # 检查 API Key
    api_key = None
    if not args.no_process:
        api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if not api_key:
            print("[WARN] 未找到 DASHSCOPE_API_KEY，将跳过 AI 处理")
            print()
        else:
            print(f"[INFO] API Key: {api_key[:6]}...{api_key[-4:]}")

    # ── 抓取阶段 ──
    all_papers = []
    hf_ids = set()

    # 1. HuggingFace Daily Papers
    if not args.arxiv_only:
        hf_papers = fetch_hf_daily_papers(target_date, args.max_papers)
        for p in hf_papers:
            if p["arxiv_id"] not in known_ids:
                all_papers.append(p)
                hf_ids.add(p["arxiv_id"])
        print(f"  [汇总] HF 新增: {len([p for p in all_papers if p['source'] == 'huggingface_daily'])} 篇（去重后）")

    # 2. arXiv
    if not args.hf_only:
        arxiv_papers = fetch_arxiv_papers(max_papers=args.max_papers)
        arxiv_new = 0
        for p in arxiv_papers:
            if p["arxiv_id"] not in known_ids and p["arxiv_id"] not in hf_ids:
                all_papers.append(p)
                arxiv_new += 1
        print(f"  [汇总] arXiv 新增: {arxiv_new} 篇（去重后）")

    print(f"\n[INFO] 本次待处理论文: {len(all_papers)} 篇")

    if not all_papers:
        print("[INFO] 无新论文，工作流结束")
        return

    # ── 全文抓取阶段 ──
    if args.full_text:
        print(f"\n{'='*56}")
        print(f"  全文抓取")
        print(f"{'='*56}")

        for i, paper in enumerate(all_papers, 1):
            print(f"\n  [{i}/{len(all_papers)}] {paper['title'][:60]}...")
            arxiv_id = paper.get("arxiv_id", "")
            if not arxiv_id:
                print(f"    [SKIP] 无 arXiv ID，跳过全文抓取")
                continue

            full_result = fetch_paper_full_text(arxiv_id)
            if full_result["source"]:
                paper["full_text_sections"] = full_result["sections"]
                paper["full_text"] = full_result["full_text"]
                paper["has_full_text"] = True
                print(f"    [PASS] 全文: {len(full_result['sections'])} 章节, "
                      f"{len(full_result['full_text'])} 字符")
            else:
                paper["has_full_text"] = False
                print(f"    [FAIL] 未获取到全文")

            time.sleep(1)  # 请求间隔

    # ── AI 处理阶段 ──
    if not args.no_process and api_key:
        print(f"\n{'='*56}")
        print(f"  AI 处理（翻译 + 总结{' + 评分' if args.scoring else ''}）")
        print(f"{'='*56}")

        for i, paper in enumerate(all_papers, 1):
            print(f"\n  [{i}/{len(all_papers)}] {paper['title'][:60]}...")
            print(f"    arXiv ID: {paper['arxiv_id']}")

            if not paper.get("abstract"):
                print(f"    [SKIP] 无摘要，跳过 AI 处理")
                continue

            result = process_paper(
                paper["abstract"], paper["title"], api_key,
                model=args.model, enable_scoring=args.scoring,
                full_text=paper.get("full_text", "")
            )

            if result:
                paper["translated_title"] = result.get("translated_title", "")
                paper["translated_abstract"] = result.get("translated_abstract", "")
                paper["one_line_summary"] = result.get("one_line_summary", "")
                paper["scores"] = result.get("scores")
                print(f"    [PASS] 翻译: {len(paper['translated_abstract'])} 字 | "
                      f"总结: {paper['one_line_summary'][:30]}")
                if paper.get("scores"):
                    s = paper["scores"]
                    print(f"    [SCORE] 新颖:{s.get('novelty', '?')}/"
                          f"实用:{s.get('practicality', '?')}/"
                          f"热度:{s.get('popularity', '?')}")
            else:
                paper["translated_title"] = ""
                paper["translated_abstract"] = ""
                paper["one_line_summary"] = ""
                paper["scores"] = None

    # ── 全文翻译阶段 ──
    if args.translate_full and api_key:
        print(f"\n{'='*56}")
        print(f"  全文翻译")
        print(f"{'='*56}")

        for i, paper in enumerate(all_papers, 1):
            sections = paper.get("full_text_sections", [])
            if not sections:
                continue

            print(f"\n  [{i}/{len(all_papers)}] {paper['title'][:60]}...")
            print(f"    待翻译章节: {len(sections)} 个")

            translated = translate_full_text(
                sections, paper["title"], api_key, model=args.model
            )
            paper["translated_full_sections"] = translated
            print(f"    [PASS] 翻译完成: {len(translated)} 章节")

    # ── 存储阶段 ──
    print(f"\n{'='*56}")
    print(f"  存储论文")
    print(f"{'='*56}")

    saved_count = 0
    for paper in all_papers:
        filepath = save_paper_markdown(
            paper, output_dir,
            model_dir=args.model_dir,
            split_threshold=args.split_threshold
        )
        print(f"    [SAVED] {paper['arxiv_id']} -> {filepath.relative_to(output_dir)}")
        saved_count += 1

        # 更新索引
        index["papers"][paper["arxiv_id"]] = {
            "title": paper["title"],
            "translated_title": paper.get("translated_title", ""),
            "date": paper.get("date", target_date),
            "source": paper["source"],
            "one_line_summary": paper.get("one_line_summary", ""),
            "scores": paper.get("scores"),
            "authors": paper.get("authors", [])[:3],
            "upvotes": paper.get("upvotes", 0),
            "has_full_text": paper.get("has_full_text", False),
            "model_id": args.model_dir or "",
            "file_structure": paper.get("_file_structure", "single"),
        }

    # 保存索引
    save_index(index, output_dir)
    render_index_markdown(index, output_dir)
    print(f"\n  [PASS] 索引已更新（共 {len(index['papers'])} 篇）")

    # 生成每日报告
    report_path = generate_daily_report(all_papers, output_dir, target_date)
    print(f"  [PASS] 日报已生成: {report_path.name}")

    # ── 总结 ──
    elapsed = time.time() - start_time
    translated = sum(1 for p in all_papers if p.get("translated_abstract"))
    scored = sum(1 for p in all_papers if p.get("scores"))

    print()
    print("=" * 56)
    print("  工作流完成！")
    print("=" * 56)
    print(f"  总耗时: {elapsed:.1f}s")
    print(f"  新增论文: {saved_count} 篇")
    print(f"  已翻译: {translated} 篇")
    print(f"  已评分: {scored} 篇")
    print(f"  索引总量: {len(index['papers'])} 篇")
    print(f"  输出目录: {output_dir.resolve()}")
    print()


if __name__ == "__main__":
    main()
