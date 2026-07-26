#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GitHub 仓库文档抓取 + 翻译 + 存储 工作流

功能：
  1. 对每个目标仓库，按优先级查找中文文档
  2. 无中文则获取英文 README
  3. 英文文档调用百炼 API 翻译为中文
  4. 保存原文 + 翻译件到本地
  5. 生成汇总报告

依赖：
  pip install requests openai

环境变量：
  DASHSCOPE_API_KEY — 百炼平台 API Key（翻译时必须）

用法：
  python fetch_github_docs.py              # 完整流程（抓取+翻译+存储）
  python fetch_github_docs.py --no-translate  # 仅抓取，不翻译
  python fetch_github_docs.py --repos pytorch/pytorch  # 仅处理指定仓库
"""

import os
import sys
import time
import json
import argparse
import requests
from datetime import datetime
from pathlib import Path
from proxy_check import check_proxy

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────

# GitHub 目标仓库列表
DEFAULT_REPOS = [
    "pytorch/pytorch",
    "huggingface/transformers",
    "langchain-ai/langchain",
    "vllm-project/vllm",
    "jax-ml/jax",
    "triton-lang/triton",
]

# HuggingFace 目标仓库列表（热门模型/数据集）
HF_REPOS = [
    "meta-llama/Llama-3",
    "google/gemma",
    "Qwen/Qwen2",
    "stabilityai/stable-diffusion-xl",
    "openai/whisper",
    "microsoft/phi-3",
]

# 中文文档路径优先级（精简为最可能的路径，减少请求数）
CHINESE_DOC_PATHS = [
    "README_zh.md",
    "README_CN.md",
    "README.zh-CN.md",
    "docs/source/zh/index.md",
    "docs/zh/README.md",
]

# GitHub Raw 内容 URL
GITHUB_RAW_BASE = "https://raw.githubusercontent.com"
GITHUB_API_BASE = "https://api.github.com"

# HuggingFace Raw 内容 URL
HF_RAW_BASE = "https://huggingface.co"
HF_API_BASE = "https://huggingface.co/api"

# 代理配置（CokePLUS 代理，用于访问 GitHub）
PROXY = {
    "http": "http://127.0.0.1:7890",
    "https": "http://127.0.0.1:7890",
}

# 全局 Session（连接复用，提升性能）
_session = requests.Session()
_session.proxies.update(PROXY)

# 输出目录
OUTPUT_DIR = "GitHub文档"

# 百炼 API 配置
BAILIAN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-plus"


# ─────────────────────────────────────────────
# GitHub 文档抓取
# ─────────────────────────────────────────────

def fetch_raw_content(repo: str, path: str, timeout: int = 15) -> str:
    """从 GitHub Raw URL 获取文件内容"""
    url = f"{GITHUB_RAW_BASE}/{repo}/main/{path}"
    try:
        resp = _session.get(url, timeout=timeout)
        if resp.status_code == 200:
            return resp.text
        # 尝试 master 分支
        url = f"{GITHUB_RAW_BASE}/{repo}/master/{path}"
        resp = _session.get(url, timeout=timeout)
        if resp.status_code == 200:
            return resp.text
    except requests.RequestException as e:
        print(f"    [WARN] 获取 {path} 失败: {e}")
    return None


def fetch_readme_via_api(repo: str, timeout: int = 15) -> str:
    """通过 GitHub API 获取默认 README.md"""
    url = f"{GITHUB_API_BASE}/repos/{repo}/readme"
    headers = {"Accept": "application/vnd.github.raw+json"}
    try:
        resp = _session.get(url, headers=headers, timeout=timeout)
        if resp.status_code == 200:
            return resp.text
    except requests.RequestException as e:
        print(f"    [WARN] API 获取 README 失败: {e}")
    return None


def detect_chinese_doc(repo: str) -> tuple:
    """
    检测仓库中是否存在中文文档。
    返回: (found: bool, path: str, content: str)
    """
    for path in CHINESE_DOC_PATHS:
        content = fetch_raw_content(repo, path)
        if content and len(content.strip()) > 100:
            return True, path, content
    return False, None, None


def fetch_repo_docs(repo: str) -> dict:
    """
    获取仓库文档（中文优先，回退英文）。
    返回: {
        "repo": str,
        "lang": "zh" | "en",
        "source_path": str,
        "content": str,
        "status": "chinese_found" | "english_fallback" | "failed"
    }
    """
    print(f"\n{'='*56}")
    print(f"  处理仓库: {repo}")
    print(f"{'='*56}")

    # 第一步：查找中文文档
    print(f"  [1/2] 检查中文文档...")
    found, path, content = detect_chinese_doc(repo)

    if found:
        print(f"    ✅ 找到中文文档: {path}")
        print(f"    内容长度: {len(content)} 字符")
        return {
            "repo": repo,
            "lang": "zh",
            "source_path": path,
            "content": content,
            "status": "chinese_found",
        }

    print(f"    ❌ 未找到中文文档")

    # 第二步：回退到英文 README
    print(f"  [2/2] 获取英文 README.md...")
    content = fetch_readme_via_api(repo)

    if not content:
        # 尝试直接获取 README.md
        content = fetch_raw_content(repo, "README.md")

    if content and len(content.strip()) > 100:
        print(f"    ✅ 获取英文 README.md 成功")
        print(f"    内容长度: {len(content)} 字符")
        return {
            "repo": repo,
            "lang": "en",
            "source_path": "README.md",
            "content": content,
            "status": "english_fallback",
        }

    print(f"    ❌ 获取 README 失败")
    return {
        "repo": repo,
        "lang": None,
        "source_path": None,
        "content": None,
        "status": "failed",
    }


# ─────────────────────────────────────────────
# HuggingFace 文档抓取
# ─────────────────────────────────────────────

def fetch_hf_model_card(model_id: str, timeout: int = 15) -> str:
    """从 HuggingFace 获取模型卡片（README.md）"""
    url = f"{HF_RAW_BASE}/{model_id}/raw/main/README.md"
    try:
        resp = _session.get(url, timeout=timeout)
        if resp.status_code == 200 and len(resp.text.strip()) > 100:
            return resp.text
    except requests.RequestException as e:
        print(f"    [WARN] HuggingFace 获取 {model_id} 失败: {e}")
    return None


def detect_hf_chinese_doc(model_id: str) -> tuple:
    """
    检测 HuggingFace 仓库中是否存在中文文档。
    返回: (found: bool, path: str, content: str)
    """
    zh_paths = ["README_zh.md", "README_CN.md", "docs/README_zh.md"]
    for path in zh_paths:
        url = f"{HF_RAW_BASE}/{model_id}/raw/main/{path}"
        try:
            resp = _session.get(url, timeout=10)
            if resp.status_code == 200 and len(resp.text.strip()) > 100:
                return True, path, resp.text
        except requests.RequestException:
            continue
    return False, None, None


def fetch_hf_repo_docs(model_id: str) -> dict:
    """
    获取 HuggingFace 仓库文档（中文优先，回退英文模型卡片）。
    返回格式与 fetch_repo_docs 一致。
    """
    print(f"\n{'='*56}")
    print(f"  处理 HuggingFace 仓库: {model_id}")
    print(f"{'='*56}")

    # 第一步：查找中文文档
    print(f"  [1/2] 检查中文文档...")
    found, path, content = detect_hf_chinese_doc(model_id)

    if found:
        print(f"    ✅ 找到中文文档: {path}")
        print(f"    内容长度: {len(content)} 字符")
        return {
            "repo": f"hf:{model_id}",
            "lang": "zh",
            "source_path": path,
            "content": content,
            "status": "chinese_found",
        }

    print(f"    ❌ 未找到中文文档")

    # 第二步：回退到英文模型卡片
    print(f"  [2/2] 获取英文模型卡片 (README.md)...")
    content = fetch_hf_model_card(model_id)

    if content:
        print(f"    ✅ 获取英文模型卡片成功")
        print(f"    内容长度: {len(content)} 字符")
        return {
            "repo": f"hf:{model_id}",
            "lang": "en",
            "source_path": "README.md",
            "content": content,
            "status": "english_fallback",
        }

    print(f"    ❌ 获取模型卡片失败")
    return {
        "repo": f"hf:{model_id}",
        "lang": None,
        "source_path": None,
        "content": None,
        "status": "failed",
    }


# ─────────────────────────────────────────────
# 翻译（百炼 API）
# ─────────────────────────────────────────────

def translate_to_chinese(content: str, repo: str, api_key: str, model: str = DEFAULT_MODEL) -> str:
    """
    调用百炼 API 将英文内容翻译为中文。
    保留 Markdown 格式，技术术语准确。
    """
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=BAILIAN_BASE_URL)

    # 截断过长内容（模型上下文限制）
    max_input_len = 12000
    if len(content) > max_input_len:
        content_for_translate = content[:max_input_len] + "\n\n... (内容过长，已截断)"
        print(f"    [WARN] 内容过长 ({len(content)} 字)，截断为 {max_input_len} 字进行翻译")
    else:
        content_for_translate = content

    system_prompt = """你是一个专业的技术文档翻译专家，精通英文到中文的翻译。
翻译要求：
1. 保留 Markdown 格式结构（标题、列表、代码块、链接等）
2. 技术术语准确，使用中文开发者常用的表述方式
3. 语言风格面向中文开发者，通俗易懂
4. 代码示例中的注释翻译为中文，代码本身保持不变
5. 专有名词（如 PyTorch、TensorFlow、CUDA 等）保留英文原文
6. 不要添加任何额外的解释或评论，只输出翻译结果"""

    user_prompt = f"请将以下 GitHub 项目 README 从英文翻译为中文：\n\n{content_for_translate}"

    print(f"    [翻译中] 模型: {model}，输入: {len(content_for_translate)} 字")
    start = time.time()

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,  # 低温度保证翻译准确性
            max_tokens=8000,
        )
        elapsed = time.time() - start
        translated = response.choices[0].message.content
        print(f"    ✅ 翻译完成 | 耗时: {elapsed:.1f}s | 输出: {len(translated)} 字")

        # Token 统计
        if response.usage:
            print(f"    Token: 输入 {response.usage.prompt_tokens} + 输出 {response.usage.completion_tokens} = {response.usage.total_tokens}")

        return translated

    except Exception as e:
        elapsed = time.time() - start
        err_str = str(e)
        if "Unauthorized" in err_str or "InvalidApiKey" in err_str:
            print(f"    ❌ API Key 无效（{elapsed:.1f}s）")
        elif "RateLimit" in err_str or "Throttling" in err_str:
            print(f"    ❌ API 限流（{elapsed:.1f}s），请稍后重试")
        else:
            print(f"    ❌ 翻译失败（{elapsed:.1f}s）: {type(e).__name__}: {e}")
        return None


# ─────────────────────────────────────────────
# 文件存储
# ─────────────────────────────────────────────

def get_repo_short_name(repo: str) -> str:
    """将 'org/repo' 或 'hf:org/repo' 转为文件名友好的短名"""
    name = repo.replace("hf:", "hf_").replace("/", "_").replace("-", "_")
    return name


def save_docs(result: dict, translated_content: str, output_dir: Path):
    """
    保存原文和翻译件。
    返回: {"original_path": str, "translated_path": str}
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    short_name = get_repo_short_name(result["repo"])

    paths = {}

    # 保存原文
    if result["content"]:
        if result["lang"] == "zh":
            orig_filename = f"{short_name}_README_原文.md"
        else:
            orig_filename = f"{short_name}_README_原文.md"
        orig_path = output_dir / orig_filename
        orig_path.write_text(result["content"], encoding="utf-8")
        paths["original_path"] = str(orig_path)
        print(f"    📄 原文已保存: {orig_path}")

    # 保存翻译件
    if translated_content:
        trans_filename = f"{short_name}_README_中文.md"
        trans_path = output_dir / trans_filename
        trans_path.write_text(translated_content, encoding="utf-8")
        paths["translated_path"] = str(trans_path)
        print(f"    📄 中文已保存: {trans_path}")

    return paths


# ─────────────────────────────────────────────
# 汇总报告
# ─────────────────────────────────────────────

def generate_report(results: list, output_dir: Path):
    """生成 Markdown 汇总报告"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    date_str = datetime.now().strftime("%Y%m%d")

    lines = [
        f"# GitHub 仓库文档抓取与翻译报告",
        "",
        f"> 生成时间: {now}",
        f"> 处理仓库数: {len(results)}",
        "",
        "## 处理结果汇总",
        "",
        "| 仓库 | 文档语言 | 来源路径 | 处理状态 | 原文文件 | 中文文件 |",
        "|------|:--------:|----------|:--------:|----------|----------|",
    ]

    success_count = 0
    translated_count = 0
    failed_count = 0

    for r in results:
        repo = r["repo"]
        lang = "中文" if r["lang"] == "zh" else ("英文" if r["lang"] == "en" else "—")
        source = r["source_path"] or "—"

        if r["status"] == "chinese_found":
            status = "✅ 中文直接获取"
            success_count += 1
        elif r["status"] == "english_fallback":
            if r.get("translated"):
                status = "✅ 英文已翻译"
                translated_count += 1
            else:
                status = "⚠️ 英文未翻译"
        else:
            status = "❌ 获取失败"
            failed_count += 1

        orig_file = r.get("files", {}).get("original_path", "—")
        trans_file = r.get("files", {}).get("translated_path", "—")

        # 简化路径显示
        if orig_file != "—":
            orig_file = Path(orig_file).name
        if trans_file != "—":
            trans_file = Path(trans_file).name

        lines.append(f"| `{repo}` | {lang} | `{source}` | {status} | {orig_file} | {trans_file} |")

    lines.extend([
        "",
        f"**统计**: 中文直接获取 {success_count} 个，英文翻译 {translated_count} 个，英文未翻译 {len(results) - success_count - translated_count - failed_count} 个，失败 {failed_count} 个",
        "",
        "## 各仓库详细信息",
        "",
    ])

    for i, r in enumerate(results, 1):
        repo = r["repo"]
        lines.append(f"### {i}. {repo}")
        lines.append("")

        if r["status"] == "chinese_found":
            lines.append(f"- **文档语言**: 中文")
            lines.append(f"- **来源路径**: `{r['source_path']}`")
            lines.append(f"- **内容长度**: {len(r['content'])} 字符")
            lines.append(f"- **处理状态**: 中文文档直接获取，无需翻译")
        elif r["status"] == "english_fallback":
            lines.append(f"- **文档语言**: 英文")
            lines.append(f"- **来源路径**: `{r['source_path']}`")
            lines.append(f"- **内容长度**: {len(r['content'])} 字符")
            if r.get("translated"):
                lines.append(f"- **翻译状态**: 已完成")
                lines.append(f"- **翻译字数**: {len(r.get('translated_content', ''))} 字符")
            else:
                lines.append(f"- **翻译状态**: 未执行（API Key 缺失或翻译失败）")
        else:
            lines.append(f"- **处理状态**: ❌ 获取失败")

        files = r.get("files", {})
        if files.get("original_path"):
            lines.append(f"- **原文文件**: `{files['original_path']}`")
        if files.get("translated_path"):
            lines.append(f"- **中文文件**: `{files['translated_path']}`")

        lines.append("")

    lines.extend([
        "---",
        "",
        "*本报告由 `fetch_github_docs.py` 自动生成。*",
    ])

    report_content = "\n".join(lines)
    report_path = output_dir / f"GitHub文档抓取报告_{date_str}.md"
    report_path.write_text(report_content, encoding="utf-8")

    return report_path, report_content


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

def main():
    # 前置校验：检测代理连通性（失败时自动终止）
    check_proxy()

    parser = argparse.ArgumentParser(description="GitHub 仓库文档抓取 + 翻译 + 存储")
    parser.add_argument("--repos", nargs="+", default=DEFAULT_REPOS,
                        help="目标仓库列表（默认处理全部 6 个）")
    parser.add_argument("--no-translate", action="store_true",
                        help="仅抓取，不翻译")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"翻译模型（默认: {DEFAULT_MODEL}）")
    parser.add_argument("--output", default=OUTPUT_DIR,
                        help=f"输出目录（默认: {OUTPUT_DIR}）")
    args = parser.parse_args()

    output_dir = Path(args.output)
    start_time = time.time()

    # 打印头部
    print()
    print("=" * 56)
    print("  GitHub 仓库文档抓取 + 翻译 + 存储 工作流")
    print("=" * 56)
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  目标仓库: {len(args.repos)} 个")
    print(f"  输出目录: {output_dir.resolve()}")
    print(f"  翻译模式: {'关闭' if args.no_translate else '开启'}")
    if not args.no_translate:
        print(f"  翻译模型: {args.model}")
    print()

    # 检查 API Key（翻译模式）
    api_key = None
    if not args.no_translate:
        api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if not api_key:
            print("[WARN] 未找到 DASHSCOPE_API_KEY，将跳过翻译步骤")
            print("  仅获取文档原文，如需翻译请设置环境变量后重新运行")
            print()
        else:
            print(f"[INFO] API Key: {api_key[:6]}...{api_key[-4:]}")

    # 处理 GitHub 仓库
    all_results = []
    print("\n>>> 处理 GitHub 仓库 <<<")
    for repo in args.repos:
        # 1. 抓取文档
        result = fetch_repo_docs(repo)

        # 2. 翻译（如果需要）
        translated_content = None
        if result["status"] == "english_fallback" and api_key and not args.no_translate:
            print(f"  [翻译] 调用百炼 API 翻译英文 → 中文...")
            translated_content = translate_to_chinese(result["content"], repo, api_key, args.model)
            result["translated"] = translated_content is not None
            result["translated_content"] = translated_content
        elif result["status"] == "chinese_found":
            translated_content = result["content"]  # 中文文档直接使用
            result["translated"] = True
            result["translated_content"] = translated_content
        else:
            result["translated"] = False
            result["translated_content"] = None

        # 3. 保存文件
        if result["content"]:
            files = save_docs(result, translated_content, output_dir)
            result["files"] = files
        else:
            result["files"] = {}

        all_results.append(result)

    # 处理 HuggingFace 仓库
    print("\n>>> 处理 HuggingFace 仓库 <<<")
    for model_id in HF_REPOS:
        result = fetch_hf_repo_docs(model_id)

        # 翻译（如果需要）
        translated_content = None
        if result["status"] == "english_fallback" and api_key and not args.no_translate:
            print(f"  [翻译] 调用百炼 API 翻译英文 → 中文...")
            translated_content = translate_to_chinese(result["content"], model_id, api_key, args.model)
            result["translated"] = translated_content is not None
            result["translated_content"] = translated_content
        elif result["status"] == "chinese_found":
            translated_content = result["content"]
            result["translated"] = True
            result["translated_content"] = translated_content
        else:
            result["translated"] = False
            result["translated_content"] = None

        # 保存文件
        if result["content"]:
            files = save_docs(result, translated_content, output_dir)
            result["files"] = files
        else:
            result["files"] = {}

        all_results.append(result)

    results = all_results

    # 4. 生成汇总报告
    print(f"\n{'='*56}")
    print(f"  生成汇总报告...")
    print(f"{'='*56}")
    report_path, report_content = generate_report(results, output_dir)
    print(f"  📊 报告已保存: {report_path}")

    # 5. 打印总结
    elapsed = time.time() - start_time
    success = sum(1 for r in results if r["status"] != "failed")
    translated = sum(1 for r in results if r.get("translated"))
    failed = sum(1 for r in results if r["status"] == "failed")

    print()
    print("=" * 56)
    print("  工作流完成！")
    print("=" * 56)
    print(f"  总耗时: {elapsed:.1f}s")
    print(f"  成功获取: {success}/{len(results)}")
    print(f"  翻译完成: {translated}/{len(results)}")
    print(f"  获取失败: {failed}/{len(results)}")
    print(f"  输出目录: {output_dir.resolve()}")
    print()

    # 打印每个仓库状态
    print("  各仓库状态:")
    for r in results:
        repo_short = r["repo"].split("/")[-1]
        if r["status"] == "chinese_found":
            print(f"    ✅ {repo_short:<20} 中文直接获取")
        elif r["status"] == "english_fallback" and r.get("translated"):
            print(f"    ✅ {repo_short:<20} 英文已翻译")
        elif r["status"] == "english_fallback":
            print(f"    ⚠️  {repo_short:<20} 英文原文（未翻译）")
        else:
            print(f"    ❌ {repo_short:<20} 获取失败")

    print()
    return results


if __name__ == "__main__":
    main()
