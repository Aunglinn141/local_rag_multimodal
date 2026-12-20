"""Start the local Ollama daemon when a RAG command needs the model service."""

import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import urlsplit

import httpx


LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
DEFAULT_ORIGIN = "http://127.0.0.1:11434"


def local_origin():
    address = os.environ.get("OLLAMA_HOST") or DEFAULT_ORIGIN
    try:
        url = urlsplit(address if "://" in address else "//" + address)
        if url.scheme not in ("", "http") or url.hostname not in LOOPBACK_HOSTS:
            return None
        port = url.port or (80 if url.scheme else 11434)
        return httpx.URL(scheme="http", host=url.hostname, port=port)
    except ValueError:
        return None


def is_local_ollama(base_url):
    local = local_origin()
    return (
        local is not None
        and base_url.host in LOOPBACK_HOSTS
        and base_url.copy_with(host=local.host) == local.join("/v1/")
    )


def _installed_models(client):
    try:
        response = client.get("/api/tags")
    except httpx.ReadTimeout:
        # Ollama can open its socket before GPU discovery finishes.
        return None
    if response.status_code == 503:
        return None
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise ValueError("服务未返回 Ollama 模型列表")
    return {
        m["name"]
        for m in data["models"]
        if isinstance(m, dict) and isinstance(m.get("name"), str)
    }


def _start_server(origin, log_path):
    executable = shutil.which("ollama")
    if not executable and os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        installed = Path(os.environ["LOCALAPPDATA"]) / "Programs/Ollama/ollama.exe"
        if installed.is_file():
            executable = str(installed)
    if not executable:
        raise FileNotFoundError("未找到 Ollama 程序，请先安装 Ollama")
    with log_path.open("ab") as log:
        return subprocess.Popen(
            [executable, "serve"],
            env={**os.environ, "OLLAMA_HOST": str(origin)},
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            start_new_session=os.name != "nt",
        )


def ensure_local_ollama(base_url, model_name, log_path):
    if not is_local_ollama(base_url):
        return

    origin = base_url.copy_with(path="/")
    with httpx.Client(
        base_url=origin, timeout=httpx.Timeout(3, connect=0.6), trust_env=False
    ) as client:
        process = None
        deadline = time.monotonic() + 30
        try:
            while time.monotonic() < deadline:
                try:
                    models = _installed_models(client)
                    if models is not None:
                        break
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    if process is None:
                        print(f"正在启动本机 Ollama（{origin}）…", flush=True)
                        process = _start_server(origin, log_path)
                    elif process.poll() is not None:
                        raise OSError(f"Ollama 启动进程已退出，日志见 {log_path}")
                time.sleep(0.25)
            else:
                raise TimeoutError(f"等待 {origin} 返回模型列表超时")
        except (OSError, httpx.HTTPError, ValueError) as exc:
            print(f"本机 Ollama 暂不可用，继续以离线模式运行。{exc}", flush=True)
            return
    if process is None:
        print(f"已连接到正在运行的 Ollama（{origin}）。", flush=True)
    else:
        print("本机 Ollama 已启动。", flush=True)
    if model_name not in models and f"{model_name}:latest" not in models:
        print(
            f"本机 Ollama 缺少模型 {model_name}，请先运行 ollama pull {model_name}",
            flush=True,
        )
