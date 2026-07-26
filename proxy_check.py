#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
代理连通性检测公共模块

提供 CokePLUS 代理服务的连通性检测能力，供抓取脚本在执行前进行前置校验。
检测逻辑分两层：
  1. TCP 端口检测 — 验证本地代理端口是否处于监听状态
  2. HTTP 代理检测 — 通过代理发起轻量级外网请求，验证外网访问能力

依赖：仅使用 Python 标准库（socket, urllib），无需额外安装。

用法：
  from proxy_check import check_proxy
  check_proxy()  # 检测失败时自动终止进程并输出提示
"""

import socket
import sys
from urllib.request import urlopen
from urllib.error import URLError, HTTPError

# ─────────────────────────────────────────────
# 默认配置
# ─────────────────────────────────────────────

# 代理地址（CokePLUS 默认端口）
DEFAULT_PROXY_HOST = "127.0.0.1"
DEFAULT_PROXY_PORT = 7890

# TCP 连接检测超时（秒）
TCP_CHECK_TIMEOUT = 3

# HTTP 外网连通性检测超时（秒）
HTTP_CHECK_TIMEOUT = 5

# 用于验证外网访问能力的目标地址（使用专为连通性检测设计的轻量端点）
HTTP_CHECK_URL = "https://www.gstatic.com/generate_204"


# ─────────────────────────────────────────────
# 检测函数
# ─────────────────────────────────────────────

def check_tcp_connectivity(host: str = DEFAULT_PROXY_HOST,
                           port: int = DEFAULT_PROXY_PORT,
                           timeout: int = TCP_CHECK_TIMEOUT) -> bool:
    """
    通过 TCP 连接验证代理端口是否处于监听状态。

    Args:
        host: 代理主机地址
        port: 代理端口号
        timeout: 连接超时时间（秒）

    Returns:
        True 表示端口可达，False 表示不可达
    """
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        sock.connect((host, port))
        sock.close()
        return True
    except (socket.timeout, socket.error, OSError):
        return False


def check_http_connectivity(proxy_url: str = f"http://{DEFAULT_PROXY_HOST}:{DEFAULT_PROXY_PORT}",
                            target_url: str = HTTP_CHECK_URL,
                            timeout: int = HTTP_CHECK_TIMEOUT) -> bool:
    """
    通过代理发起轻量级 HTTP 请求，验证外网访问能力。

    Args:
        proxy_url: 代理地址（如 http://127.0.0.1:7890）
        target_url: 用于检测的目标外网地址
        timeout: 请求超时时间（秒）

    Returns:
        True 表示外网可达，False 表示不可达
    """
    try:
        import urllib.request
        proxy_handler = urllib.request.ProxyHandler(
            {"http": proxy_url, "https": proxy_url}
        )
        opener = urllib.request.build_opener(proxy_handler)
        # 添加 User-Agent 避免被目标站点拦截
        req = urllib.request.Request(
            target_url,
            headers={"User-Agent": "ProxyConnectivityChecker/1.0"}
        )
        resp = opener.open(req, timeout=timeout)
        status = resp.getcode()
        # 任何有效 HTTP 响应（含 204/301/302 等）均表明代理可用
        return 200 <= status < 500
    except HTTPError as e:
        # 收到 HTTP 错误响应说明代理已正常转发请求（代理本身可用）
        return e.code < 500
    except (URLError, socket.timeout, OSError):
        return False


def check_proxy(proxy_host: str = DEFAULT_PROXY_HOST,
                proxy_port: int = DEFAULT_PROXY_PORT,
                skip_http_check: bool = False) -> None:
    """
    代理连通性完整检测（TCP 端口 + HTTP 外网）。

    检测失败时向控制台输出友好提示并终止进程（sys.exit(1)），
    避免后续抓取逻辑在无代理环境下因超时产生长时间无效等待。

    Args:
        proxy_host: 代理主机地址
        proxy_port: 代理端口号
        skip_http_check: 是否跳过 HTTP 外网检测（仅做 TCP 端口检测）
    """
    proxy_url = f"http://{proxy_host}:{proxy_port}"

    print()
    print("=" * 56)
    print("  代理连通性检测")
    print("=" * 56)
    print(f"  代理地址: {proxy_url}")
    print()

    # ── 第一层：TCP 端口检测 ──
    print(f"  [1/2] TCP 端口检测（{proxy_host}:{proxy_port}）... ", end="", flush=True)

    if not check_tcp_connectivity(proxy_host, proxy_port):
        print("[FAIL] 失败")
        print()
        print("  " + "!" * 52)
        print(f"  检测到代理工具 CokePLUS 未开启或端口 {proxy_port} 不可达。")
        print("  请先启动 CokePLUS 后再运行抓取脚本。")
        print("  " + "!" * 52)
        print()
        sys.exit(1)

    print("[PASS] 端口可达")

    # ── 第二层：HTTP 外网检测 ──
    if skip_http_check:
        print("  [2/2] HTTP 外网检测... [SKIP] 已跳过")
        print()
        print("  [PASS] 代理检测通过（仅 TCP 端口验证）")
        print("=" * 56)
        print()
        return

    print(f"  [2/2] HTTP 外网检测（通过代理访问外网）... ", end="", flush=True)

    if not check_http_connectivity(proxy_url):
        print("[FAIL] 失败")
        print()
        print("  " + "!" * 52)
        print(f"  代理端口 {proxy_port} 可达，但通过代理无法访问外网。")
        print("  请检查 CokePLUS 是否正常运行，或代理规则是否配置正确。")
        print("  " + "!" * 52)
        print()
        sys.exit(1)

    print("[PASS] 外网可达")
    print()
    print("  [PASS] 代理检测全部通过")
    print("=" * 56)
    print()


# ─────────────────────────────────────────────
# 直接运行时作为独立检测工具
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CokePLUS 代理连通性检测工具")
    parser.add_argument("--host", default=DEFAULT_PROXY_HOST,
                        help=f"代理主机地址（默认: {DEFAULT_PROXY_HOST}）")
    parser.add_argument("--port", type=int, default=DEFAULT_PROXY_PORT,
                        help=f"代理端口号（默认: {DEFAULT_PROXY_PORT}）")
    parser.add_argument("--skip-http", action="store_true",
                        help="跳过 HTTP 外网检测，仅检测 TCP 端口")
    args = parser.parse_args()

    check_proxy(proxy_host=args.host, proxy_port=args.port,
                skip_http_check=args.skip_http)
