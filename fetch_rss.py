#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI前沿技术信息聚合 — RSS/Atom 抓取与 Markdown 报告生成脚本

功能：
  1. 通过代理抓取核心 GitHub Release Atom Feed 和官方博客 RSS
  2. 每个源提取最新 3 条 Entry（标题、时间、链接）
  3. 访问每条目的原文链接，提取完整正文内容（最多 1000 字）
  4. 自动生成按类别分组的结构化 Markdown 报告，存入 抓取结果/ 文件夹
  5. 完善的超时控制与异常捕获，控制台实时打印抓取状态

依赖：
  pip install feedparser requests beautifulsoup4

用法：
  python fetch_rss.py
  # 或通过环境变量指定代理：
  set HTTP_PROXY=http://127.0.0.1:7890
  set HTTPS_PROXY=http://127.0.0.1:7890
  python fetch_rss.py
"""

import os
import re
import sys
import time
from datetime import datetime
from html import unescape
from pathlib import Path

import feedparser
import requests
from bs4 import BeautifulSoup
from proxy_check import check_proxy

# ─────────────────────────────────────────────
# 代理配置
# 优先读取环境变量 HTTP_PROXY / HTTPS_PROXY
# 若未设置则使用下方默认值（CokePLUS 默认端口）
# ─────────────────────────────────────────────
DEFAULT_PROXY = "http://127.0.0.1:7890"

def get_proxy_dict():
    """构建代理字典，供 requests 和 feedparser 使用"""
    proxy_url = (
        os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("http_proxy")
        or DEFAULT_PROXY
    )
    return {"http": proxy_url, "https": proxy_url}

# ─────────────────────────────────────────────
# 信息源定义
# ─────────────────────────────────────────────
SOURCES = {
    "一、核心框架 Release 更新": [
        {
            "name": "PyTorch",
            "url": "https://github.com/pytorch/pytorch/releases.atom",
        },
        {
            "name": "HuggingFace Transformers",
            "url": "https://github.com/huggingface/transformers/releases.atom",
        },
        {
            "name": "LangChain",
            "url": "https://github.com/langchain-ai/langchain/releases.atom",
        },
        {
            "name": "vLLM",
            "url": "https://github.com/vllm-project/vllm/releases.atom",
        },
        {
            "name": "JAX",
            "url": "https://github.com/jax-ml/jax/releases.atom",
        },
        {
            "name": "Triton",
            "url": "https://github.com/triton-lang/triton/releases.atom",
        },
    ],
    "二、官方博客动态": [
        {
            "name": "Google AI Blog",
            "url": "https://blog.google/technology/ai/rss/",
        },
        {
            "name": "OpenAI Blog",
            "url": "https://openai.com/blog/rss.xml",
        },
    ],
}

# 每个源最多提取的条目数
MAX_ENTRIES = 3
# Feed 请求超时（秒）
REQUEST_TIMEOUT = 30
# 正文提取超时（秒）
ARTICLE_TIMEOUT = 15
# 摘要最大字符数
SUMMARY_MAX_LEN = 200
# 正文内容最大字符数
CONTENT_MAX_LEN = 1000
# 抓取结果存放文件夹（相对于脚本所在目录）
OUTPUT_DIR_NAME = "抓取结果"


# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────

def strip_html(text: str) -> str:
    """去除 HTML 标签，返回纯文本"""
    if not text:
        return ""
    text = unescape(text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def truncate(text: str, max_len: int = SUMMARY_MAX_LEN) -> str:
    """截断文本，超出部分用省略号替代"""
    if len(text) <= max_len:
        return text
    return text[:max_len].rsplit(" ", 1)[0] + "…"


def parse_published(entry) -> str:
    """从 entry 中提取发布时间，优先 published，回退 updated"""
    for field in ("published", "updated"):
        if field in entry and entry[field]:
            return entry[field]
    return "未知时间"


def fetch_feed(url: str, proxy: dict) -> feedparser.FeedParserDict:
    """
    通过 requests + 代理下载 Feed 内容，再交给 feedparser 解析。
    这样可以确保 feedparser 也走代理。
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/125.0.0.0 Safari/537.36",
        "Accept": "application/atom+xml, application/rss+xml, application/xml, text/xml",
    }
    resp = requests.get(url, headers=headers, proxies=proxy, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    # 将内容传给 feedparser 解析
    feed = feedparser.parse(resp.content)
    return feed


def extract_article_content(url: str, proxy: dict, entry_content: str = "") -> tuple:
    """
    访问原文链接，提取正文内容。
    对于 GitHub Release，优先使用 RSS 中已有的内容（entry_content）。
    返回: (content_text: str, content_len: int)
    如果失败返回 ("", 0)
    """
    # GitHub Release: 直接使用 RSS 中的内容（已经是完整的 Release Notes）
    if "github.com" in url and "/releases/" in url and entry_content:
        text = strip_html(entry_content)
        if len(text) > 30:
            return text, len(text)

    if not url:
        return "", 0

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/125.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }

    try:
        resp = requests.get(url, headers=headers, proxies=proxy, timeout=ARTICLE_TIMEOUT)
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or "utf-8"
    except Exception:
        # 回退到 RSS 中的摘要
        if entry_content:
            text = strip_html(entry_content)
            if len(text) > 30:
                return text, len(text)
        return "", 0

    soup = BeautifulSoup(resp.text, "html.parser")

    # 移除无关标签
    for tag in soup.find_all(["script", "style", "nav", "header", "footer",
                               "aside", "iframe", "noscript", "svg", "button",
                               "form", "input", "select", "textarea"]):
        tag.decompose()

    # 移除常见的 UI 元素（社交分享、音频播放器等）
    for tag in soup.find_all(class_=re.compile(
        r"(share|social|sidebar|menu|toolbar|audio|player|cookie|modal|popup|ad-|advert)", re.I)):
        tag.decompose()

    # 尝试定位正文容器（按优先级）
    content_el = None
    # GitHub Release 页面（备用）
    if "github.com" in url:
        content_el = soup.find("div", class_="markdown-body")
    # 通用博客文章
    if not content_el:
        content_el = (
            soup.find("article") or
            soup.find("div", class_=re.compile(r"(post-content|article-content|entry-content|blog-content|post-body)", re.I)) or
            soup.find("main") or
            soup.find("div", {"role": "main"})
        )
    # 回退到 body
    if not content_el:
        content_el = soup.find("body")

    if not content_el:
        return "", 0

    # 提取文本并清理
    text = content_el.get_text(separator="\n", strip=True)
    # 合并连续空行
    text = re.sub(r"\n{3,}", "\n\n", text)
    # 过滤掉常见的 UI 噪音行
    noise_patterns = [
        r"^(Share|Copy link|Listen to article|Your browser does not support|"
        r"Speed|Voice|\d+\.\d+X|Read AI-generated summary|"
        r"Sorry, something went wrong|Loading|Uh oh!|No results found|"
        r"View all tags|Choose a tag to compare|Filter|Assets|\d+$)",
        r"^There was an error while loading",
        r"^Please reload this page",
        r"^\|\s*$",
        r"^(x\.com|Facebook|LinkedIn|Mail)$",
    ]
    lines = text.split("\n")
    filtered_lines = []
    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            filtered_lines.append("")
            continue
        # 检查是否匹配噪音模式
        is_noise = False
        for pattern in noise_patterns:
            if re.match(pattern, line_stripped, re.I):
                is_noise = True
                break
        if not is_noise:
            filtered_lines.append(line)
    text = "\n".join(filtered_lines).strip()
    # 再次合并连续空行
    text = re.sub(r"\n{3,}", "\n\n", text)

    if len(text) < 30:  # 内容太短，可能提取失败
        if entry_content:
            text = strip_html(entry_content)
            if len(text) > 30:
                return text, len(text)
        return "", 0

    return text, len(text)


# ─────────────────────────────────────────────
# 主抓取逻辑
# ─────────────────────────────────────────────

def fetch_all_sources():
    """
    遍历所有信息源，逐一抓取并返回结构化结果。
    返回: (dict, float)
      - dict[category] -> list[dict]，每个 dict 包含:
        source_name, url, status, entries, error_msg
      - float: 抓取总耗时（秒）
    """
    proxy = get_proxy_dict()
    total = sum(len(v) for v in SOURCES.values())

    print("=" * 56)
    print("  AI前沿技术 — RSS 信息源抓取")
    print("=" * 56)
    print(f"[INFO] 使用代理 : {proxy['https']}")
    print(f"[INFO] 信息源数 : {total}")
    print(f"[INFO] 每源条目 : 最多 {MAX_ENTRIES} 条")
    print("=" * 56)
    print()

    results = {}
    done = 0
    fetch_start = time.time()

    for category, sources in SOURCES.items():
        print(f"\n── {category} {'─' * (50 - len(category))}")
        cat_results = []
        for src in sources:
            done += 1
            name = src["name"]
            url = src["url"]
            tag = f"[{done}/{total}]"
            print(f"  {tag} {name} ... ", end="", flush=True)

            record = {
                "source_name": name,
                "url": url,
                "status": "失败",
                "entries": [],
                "error_msg": "",
            }

            src_start = time.time()
            try:
                feed = fetch_feed(url, proxy)

                # feedparser 不会抛 HTTP 错误，需要检查 bozo 标志和 status
                if feed.bozo and not feed.entries:
                    bozo_exc = feed.get("bozo_exception", "")
                    raise ValueError(f"Feed 解析失败: {bozo_exc}")

                entries_data = []
                for entry in feed.entries[:MAX_ENTRIES]:
                    title = entry.get("title", "无标题")
                    link = entry.get("link", "")
                    pub_date = parse_published(entry)
                    summary_raw = entry.get("summary", "") or entry.get("description", "")
                    summary = truncate(strip_html(summary_raw))

                    # 提取正文内容
                    # 对于 GitHub Release，优先使用 RSS 中的 content 字段
                    rss_content = entry.get("content", [{}])[0].get("value", "") if entry.get("content") else ""
                    if not rss_content:
                        rss_content = entry.get("summary", "") or entry.get("description", "")

                    full_content, content_len = extract_article_content(link, proxy, rss_content)
                    if full_content:
                        # 截断到 CONTENT_MAX_LEN
                        if content_len > CONTENT_MAX_LEN:
                            display_content = full_content[:CONTENT_MAX_LEN]
                            note = f"（全文共 {content_len} 字，此处截取前 {CONTENT_MAX_LEN} 字）"
                        else:
                            display_content = full_content
                            note = f"（全文共 {content_len} 字）"
                        print(f"\n         ✅ 提取正文 {content_len} 字")
                    else:
                        display_content = summary if summary else "（正文提取失败）"
                        note = "（正文提取失败，仅保留摘要）"
                        print(f"\n         ⚠️ 正文提取失败，仅保留摘要")

                    entries_data.append({
                        "title": title,
                        "link": link,
                        "pub_date": pub_date,
                        "summary": summary,
                        "full_content": display_content,
                        "content_note": note,
                    })

                record["status"] = "成功"
                record["entries"] = entries_data
                elapsed_src = time.time() - src_start
                print(f"✅ {len(entries_data)} 条 ({elapsed_src:.1f}s)")

            except requests.exceptions.ProxyError as e:
                record["error_msg"] = f"代理连接失败: {e}"
                print(f"❌ 代理连接失败，请检查代理设置")
            except requests.exceptions.ConnectionError as e:
                record["error_msg"] = f"网络连接失败: {e}"
                print(f"❌ 网络连接失败")
            except requests.exceptions.Timeout:
                record["error_msg"] = f"请求超时（>{REQUEST_TIMEOUT}s）"
                print(f"❌ 请求超时")
            except requests.exceptions.HTTPError as e:
                record["error_msg"] = f"HTTP 错误: {e}"
                print(f"❌ HTTP 错误: {e}")
            except Exception as e:
                record["error_msg"] = str(e)
                print(f"❌ 失败: {e}")

            cat_results.append(record)

        results[category] = cat_results

    fetch_elapsed = time.time() - fetch_start
    print(f"\n{'=' * 56}")
    print(f"[INFO] 抓取完成！总耗时: {fetch_elapsed:.1f} 秒")
    print(f"{'=' * 56}")
    return results, fetch_elapsed


# ─────────────────────────────────────────────
# Markdown 报告生成
# ─────────────────────────────────────────────

def generate_markdown(results: dict, elapsed: float) -> str:
    """将抓取结果转换为结构化 Markdown 文档"""
    now = datetime.now()
    lines = []

    # 统计成功/失败/条目总数
    total = 0
    success = 0
    total_entries = 0
    for cat_results in results.values():
        for r in cat_results:
            total += 1
            if r["status"] == "成功":
                success += 1
                total_entries += len(r["entries"])

    lines.append("# AI前沿技术 — RSS 抓取报告")
    lines.append("")
    lines.append(f"> **生成时间**：{now.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"> **数据来源**：GitHub Release Atom Feed + 官方博客 RSS")
    lines.append(f"> **每源条目数**：最多 {MAX_ENTRIES} 条")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 抓取概览")
    lines.append("")
    lines.append(f"| 指标 | 数值 |")
    lines.append(f"|------|------|")
    lines.append(f"| 总信息源数 | {total} |")
    lines.append(f"| 成功 | {success} |")
    lines.append(f"| 失败 | {total - success} |")
    lines.append(f"| 抓取条目总数 | {total_entries} |")
    lines.append(f"| 抓取耗时 | {elapsed:.1f} 秒 |")
    lines.append("")
    lines.append("---")
    lines.append("")

    for category, cat_results in results.items():
        lines.append(f"## {category}")
        lines.append("")

        for r in cat_results:
            name = r["source_name"]
            status_icon = "✅" if r["status"] == "成功" else "❌"
            lines.append(f"### {status_icon} {name}")
            lines.append("")
            lines.append(f"- **源地址**：`{r['url']}`")

            if r["status"] == "失败":
                lines.append(f"- **状态**：❌ 抓取失败")
                lines.append(f"- **原因**：{r['error_msg']}")
                lines.append("")
                continue

            lines.append(f"- **状态**：✅ 抓取成功")
            lines.append("")

            for i, entry in enumerate(r["entries"], 1):
                title = entry["title"]
                link = entry["link"]
                pub_date = entry["pub_date"]
                summary = entry["summary"]
                full_content = entry.get("full_content", "")
                content_note = entry.get("content_note", "")

                lines.append(f"#### {i}. [{title}]({link})")
                lines.append("")
                lines.append(f"- **发布时间**：{pub_date}")
                lines.append(f"- **来源**：{name}")
                if summary:
                    lines.append(f"- **摘要**：{summary}")
                lines.append("")

                # 详细内容段落
                if full_content:
                    lines.append("**详细内容**：")
                    lines.append("")
                    lines.append(f"> {content_note}")
                    lines.append(">")
                    # 将正文按段落添加引用标记
                    for para in full_content.split("\n\n"):
                        para = para.strip()
                        if para:
                            # 每行前加 > 标记
                            for line in para.split("\n"):
                                lines.append(f"> {line}")
                            lines.append(">")
                    lines.append("")

        lines.append("---")
        lines.append("")

    lines.append("## 结论")
    lines.append("")
    lines.append(f"本次抓取共处理 **{total}** 个信息源，成功 **{success}** 个，"
                 f"共获取 **{total_entries}** 条内容，耗时 **{elapsed:.1f}** 秒。")
    if success == total:
        lines.append("所有源均正常工作，代码级信息获取管道已完全跑通，可直接用于后续内容生产工作流。")
    else:
        failed = total - success
        lines.append(f"有 {failed} 个源抓取失败，请检查代理设置或网络状况后重试。")
    lines.append("")

    return "\n".join(lines)


# ─────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────

def ensure_output_dir() -> Path:
    """确保抓取结果文件夹存在，返回其路径"""
    output_dir = Path(__file__).parent / OUTPUT_DIR_NAME
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] 输出目录: {output_dir}")
    except OSError as e:
        print(f"[ERROR] 无法创建输出文件夹 '{OUTPUT_DIR_NAME}': {e}")
        print(f"[ERROR] 请检查磁盘空间或文件夹权限。")
        sys.exit(1)
    return output_dir


def main():
    # 前置校验：检测代理连通性（失败时自动终止）
    check_proxy()

    overall_start = time.time()

    # 0. 确保输出文件夹存在
    output_dir = ensure_output_dir()

    # 1. 抓取所有源
    results, fetch_elapsed = fetch_all_sources()

    # 2. 生成 Markdown
    md_content = generate_markdown(results, fetch_elapsed)

    # 3. 保存文件到 抓取结果/ 文件夹
    timestamp = datetime.now().strftime("%Y%m%d")
    filename = f"RSS抓取报告_{timestamp}.md"
    output_path = output_dir / filename

    try:
        output_path.write_text(md_content, encoding="utf-8")
    except OSError as e:
        print(f"[ERROR] 写入报告文件失败: {e}")
        sys.exit(1)

    overall_elapsed = time.time() - overall_start
    print(f"\n[INFO] 报告已保存: {output_path}")
    print(f"[INFO] 抓取耗时: {fetch_elapsed:.1f}s | 总耗时: {overall_elapsed:.1f}s")
    print(f"[INFO] 完成！")


if __name__ == "__main__":
    main()
