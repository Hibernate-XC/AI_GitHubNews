#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阿里云百炼平台 — 大模型 API 调用脚本

支持两种调用方式：
  1. OpenAI 兼容接口（推荐，使用 openai 库）
  2. DashScope 原生接口（使用 dashscope 库）

依赖安装：
  pip install openai dashscope

环境变量：
  DASHSCOPE_API_KEY  — 百炼平台 API Key（必须）

用法：
  python call_bailian.py              # 基础测试
  python call_bailian.py --stream     # 流式输出
  python call_bailian.py --model qwen-max   # 指定模型
  python call_bailian.py --dashscope  # 使用 DashScope 原生接口
  python call_bailian.py --prompt "你的问题"  # 自定义问题
"""

import os
import sys
import time
import argparse
from datetime import datetime

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────

# 百炼平台 OpenAI 兼容接口地址
BAILIAN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 推荐模型列表（按优先级排序）
MODELS = {
    "qwen-max": {
        "name": "通义千问 Max",
        "desc": "旗舰模型，能力最强",
        "context": "32K",
        "cost": "较高",
    },
    "qwen-plus": {
        "name": "通义千问 Plus",
        "desc": "均衡模型，性价比高",
        "context": "128K",
        "cost": "中等",
    },
    "qwen-turbo": {
        "name": "通义千问 Turbo",
        "desc": "快速模型，速度最快",
        "context": "128K",
        "cost": "较低",
    },
    "qwen-long": {
        "name": "通义千问 Long",
        "desc": "长文本模型，支持超长上下文",
        "context": "1M",
        "cost": "低",
    },
    "deepseek-r1": {
        "name": "DeepSeek R1",
        "desc": "推理模型，百炼已上架",
        "context": "64K",
        "cost": "中等",
    },
    "deepseek-v3": {
        "name": "DeepSeek V3",
        "desc": "通用模型，百炼已上架",
        "context": "64K",
        "cost": "较低",
    },
}

DEFAULT_MODEL = "qwen-plus"


# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────

def get_api_key() -> str:
    """从环境变量读取 API Key"""
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        print("[ERROR] 未找到环境变量 DASHSCOPE_API_KEY")
        print()
        print("请设置 API Key：")
        print("  Windows (CMD):  set DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxxxx")
        print("  Windows (PS):   $env:DASHSCOPE_API_KEY='sk-xxxxxxxxxxxxxxxx'")
        print("  Linux/Mac:      export DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxxxx")
        print()
        print("获取 Key：https://bailian.console.aliyun.com/ → API Key 管理")
        sys.exit(1)
    return key


def print_model_list():
    """打印支持的模型列表"""
    print()
    print("=" * 64)
    print("  百炼平台推荐模型列表")
    print("=" * 64)
    print(f"  {'模型ID':<20} {'名称':<16} {'上下文':<8} {'费用':<6} 说明")
    print(f"  {'-'*20} {'-'*16} {'-'*8} {'-'*6} {'-'*20}")
    for model_id, info in MODELS.items():
        print(f"  {model_id:<20} {info['name']:<16} {info['context']:<8} {info['cost']:<6} {info['desc']}")
    print("=" * 64)
    print()


# ─────────────────────────────────────────────
# OpenAI 兼容接口调用
# ─────────────────────────────────────────────

def call_openai_compatible(api_key: str, model: str, prompt: str, stream: bool = False):
    """通过 OpenAI 兼容接口调用百炼大模型"""
    from openai import OpenAI

    client = OpenAI(
        api_key=api_key,
        base_url=BAILIAN_BASE_URL,
    )

    print(f"[INFO] 接口: OpenAI 兼容模式")
    print(f"[INFO] 模型: {model}")
    print(f"[INFO] 问题: {prompt}")
    print(f"[INFO] 流式: {'是' if stream else '否'}")
    print("-" * 56)
    print()

    start_time = time.time()

    try:
        if stream:
            # 流式输出
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "你是一个专业的AI技术分析师，擅长用通俗易懂的中文解读前沿技术。"},
                    {"role": "user", "content": prompt},
                ],
                stream=True,
                temperature=0.7,
                max_tokens=2000,
            )

            print("【模型回复】（流式输出）")
            print()
            full_content = ""
            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    text = chunk.choices[0].delta.content
                    full_content += text
                    print(text, end="", flush=True)

            elapsed = time.time() - start_time
            print()
            print()
            print("-" * 56)
            print(f"[INFO] 回复完成 | 耗时: {elapsed:.1f}s | 字数: {len(full_content)}")
            return full_content

        else:
            # 非流式输出
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "你是一个专业的AI技术分析师，擅长用通俗易懂的中文解读前沿技术。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=2000,
            )

            content = response.choices[0].message.content
            elapsed = time.time() - start_time

            print("【模型回复】")
            print()
            print(content)
            print()
            print("-" * 56)

            # Token 使用统计
            usage = response.usage
            if usage:
                print(f"[INFO] 耗时: {elapsed:.1f}s")
                print(f"[INFO] Token: 输入 {usage.prompt_tokens} + 输出 {usage.completion_tokens} = 总计 {usage.total_tokens}")
            else:
                print(f"[INFO] 耗时: {elapsed:.1f}s | 字数: {len(content)}")

            return content

    except Exception as e:
        elapsed = time.time() - start_time
        err_type = type(e).__name__

        if "Unauthorized" in str(e) or "InvalidApiKey" in str(e):
            print(f"[ERROR] API Key 无效（{elapsed:.1f}s）")
            print(f"  请检查 DASHSCOPE_API_KEY 是否正确")
            print(f"  获取 Key: https://bailian.console.aliyun.com/")
        elif "RateLimit" in str(e) or "Throttling" in str(e):
            print(f"[ERROR] API 限流（{elapsed:.1f}s）")
            print(f"  请求过于频繁，请稍后重试")
        elif "timeout" in str(e).lower():
            print(f"[ERROR] 请求超时（{elapsed:.1f}s）")
            print(f"  请检查网络连接")
        else:
            print(f"[ERROR] {err_type}（{elapsed:.1f}s）")
            print(f"  {e}")

        return None


# ─────────────────────────────────────────────
# DashScope 原生接口调用
# ─────────────────────────────────────────────

def call_dashscope_native(api_key: str, model: str, prompt: str):
    """通过 DashScope 原生 SDK 调用百炼大模型"""
    import dashscope
    from dashscope import Generation

    dashscope.api_key = api_key

    print(f"[INFO] 接口: DashScope 原生模式")
    print(f"[INFO] 模型: {model}")
    print(f"[INFO] 问题: {prompt}")
    print("-" * 56)
    print()

    start_time = time.time()

    try:
        response = Generation.call(
            model=model,
            messages=[
                {"role": "system", "content": "你是一个专业的AI技术分析师，擅长用通俗易懂的中文解读前沿技术。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_tokens=2000,
            result_format="message",
        )

        elapsed = time.time() - start_time

        if response.status_code == 200:
            content = response.output.choices[0].message.content
            print("【模型回复】")
            print()
            print(content)
            print()
            print("-" * 56)

            usage = response.usage
            if usage:
                print(f"[INFO] 耗时: {elapsed:.1f}s")
                print(f"[INFO] Token: 输入 {usage.input_tokens} + 输出 {usage.output_tokens} = 总计 {usage.total_tokens}")
            else:
                print(f"[INFO] 耗时: {elapsed:.1f}s | 字数: {len(content)}")

            return content
        else:
            print(f"[ERROR] API 返回错误（{elapsed:.1f}s）")
            print(f"  状态码: {response.status_code}")
            print(f"  错误信息: {response.message}")
            print(f"  请求ID: {response.request_id}")
            return None

    except Exception as e:
        elapsed = time.time() - start_time
        print(f"[ERROR] {type(e).__name__}（{elapsed:.1f}s）")
        print(f"  {e}")
        return None


# ─────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="阿里云百炼平台 — 大模型 API 调用脚本")
    parser.add_argument("--model", "-m", default=DEFAULT_MODEL,
                        help=f"模型名称（默认: {DEFAULT_MODEL}）")
    parser.add_argument("--prompt", "-p", default=None,
                        help="自定义问题")
    parser.add_argument("--stream", "-s", action="store_true",
                        help="启用流式输出")
    parser.add_argument("--dashscope", "-d", action="store_true",
                        help="使用 DashScope 原生接口（默认用 OpenAI 兼容接口）")
    parser.add_argument("--list-models", "-l", action="store_true",
                        help="显示支持的模型列表")
    args = parser.parse_args()

    # 打印头部
    print()
    print("=" * 56)
    print("  阿里云百炼平台 — 大模型 API 调用测试")
    print("=" * 56)
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 显示模型列表
    if args.list_models:
        print_model_list()
        return

    # 获取 API Key
    api_key = get_api_key()
    print(f"[INFO] API Key: {api_key[:6]}...{api_key[-4:]}")

    # 默认测试问题
    prompt = args.prompt or "请用 3 句话简要介绍 PyTorch 2.0 的核心改进是什么？"

    # 调用模型
    print()
    if args.dashscope:
        call_dashscope_native(api_key, args.model, prompt)
    else:
        call_openai_compatible(api_key, args.model, prompt, stream=args.stream)

    print()
    print("[INFO] 完成！")


if __name__ == "__main__":
    main()
