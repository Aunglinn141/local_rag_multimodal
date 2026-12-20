"""Start the local scoring workbench and multimodal chat with python app.py."""

import errno
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from http.client import HTTPConnection, HTTPException
from pathlib import Path

from sma.__main__ import argument_parser, lite_model, models
from sma.rag.config import argument_parser as rag_parser
from sma.rag.config import source_paths
from sma.storage import lock_file, workspace_signature

ROOT = Path(__file__).resolve().parent


def workspace_running(port, endpoint, signature, provider=None):
    # A free port needs no HTTP probe. An occupied port must identify its workspace.
    with socket.socket() as sock:
        option = socket.SO_EXCLUSIVEADDRUSE if os.name == "nt" else socket.SO_REUSEADDR
        sock.setsockopt(socket.SOL_SOCKET, option, 1)
        try:
            sock.bind(("127.0.0.1", port))
            return False
        except OSError as exc:
            if exc.errno not in (errno.EADDRINUSE, errno.EACCES):
                raise

    connection = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        connection.request("GET", endpoint)
        response = connection.getresponse()
        if (response.status == 200 and response.getheader("X-SMA-Workspace") == signature
                and (provider is None or json.loads(response.read(4096))["provider"] == provider)):
            return True
    except (OSError, HTTPException, ValueError, KeyError, TypeError):
        pass
    finally:
        connection.close()
    raise SystemExit(f"端口 {port} 已被占用，无法确认是当前配置的服务。请查看占用端口的程序。")


def already_serving(args):
    return workspace_running(args.port, "/api/v1/status", workspace_signature(args.data, not args.api_only),
                             args.provider)


def interpreters():
    """Discover Python executables without activating or modifying any environment."""
    conda_python = Path("python.exe" if os.name == "nt" else "bin/python")
    venv_python = Path("Scripts/python.exe" if os.name == "nt" else "bin/python")
    paths = [os.environ.get("SMA_PYTHON"), sys.executable]
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix:
        paths.append(Path(prefix) / conda_python)
    paths.append(ROOT / ".venv" / venv_python)

    base_python = os.environ.get("CONDA_PYTHON_EXE")
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if base_python or conda:
        base = Path(base_python or conda).parent
        if not base_python or base.name == "bin":
            base = base.parent
        paths.extend(sorted((base / "envs").glob(f"*/{conda_python.as_posix()}")))
        paths.append(base / conda_python)
    registry = Path.home() / ".conda" / "environments.txt"
    if registry.is_file():
        for line in registry.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                paths.append(Path(line.strip()) / conda_python)
    paths.append(ROOT / ".venv-pose" / venv_python)
    return list(dict.fromkeys(Path(p).absolute() for p in paths if p and Path(p).is_file()))


def find_python(candidates, probe, failure=None):
    for python in candidates:
        try:
            check = subprocess.run(
                [str(python), "-c", probe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False
            )
        except OSError:
            continue
        if check.returncode == 0:
            return python
    if failure:
        raise SystemExit(failure)
    return None


def rag_python(*, testing=False):
    python_name = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    candidates = [os.environ.get("SMA_RAG_PYTHON"), ROOT / ".venv-rag" / python_name, *interpreters()]
    probe = "from langgraph.graph import StateGraph\nimport faiss, fastapi, httpx, multipart, numpy, PIL, uvicorn"
    requirements = "requirements-rag.txt"
    if testing:
        probe += "\nimport cv2, psutil, pytest, yaml"
        requirements = "requirements-rag-test.txt"
    return find_python(
        [p for p in candidates if p and Path(p).is_file()],
        probe, f"未找到具备问答依赖的环境。请在 .venv-rag 安装 {requirements} 或设置 SMA_RAG_PYTHON。",
    )


def rag_command(argv):
    return [str(rag_python()), "-m", "sma.rag", *argv]


def scoring_command(args, argv):
    candidates = interpreters()
    required = ["pydantic", "numpy", "psutil", "cv2", "multipart", "fastapi", "uvicorn", "yaml"]
    if args.command == "serve" and not args.api_only:
        required.append("gradio")
    if args.command == "test":
        required.extend(["pytest", "httpx"])
    application_probe = (
        "import sys\nif sys.version_info < (3, 11): sys.exit(1)\n"
        "from importlib.util import find_spec\nfrom importlib.metadata import version\n"
        f"if not (all(find_spec(name) for name in {required!r}) "
        "and int(version('pydantic').split('.')[0]) >= 2): sys.exit(1)\n"
    )
    application = None
    provider = args.provider
    if args.command in ("serve", "doctor") and provider in (None, "rtmw"):
        folder = Path(os.environ.get("SMA_MODELS", "models"))
        has_weights = all((folder / name).is_file() for name in ("rtmw.onnx", "yolox_tiny.onnx"))
        if has_weights:
            application = find_python(candidates, application_probe + "import onnxruntime, rtmlib")
        if application:
            provider = "rtmw"
        elif provider == "rtmw" and not has_weights:
            raise SystemExit(f"缺少 RTMW 权重，请运行 python app.py models。模型目录为 {folder.resolve()}")
        elif provider is None and has_weights:
            print("已有 RTMW 权重，但应用环境无法导入 rtmlib 和 ONNX Runtime，正在选择 MediaPipe CPU。", flush=True)
    if application is None:
        application = find_python(
            candidates, application_probe,
            "未找到已安装应用依赖的 Python 3.11+ 环境。请设置 SMA_PYTHON 或安装 requirements.txt。",
        )
        if provider == "rtmw":
            raise SystemExit(
                f"RTMW 需要在同一个应用解释器中导入 rtmlib 和 ONNX Runtime。请检查 {application} "
                "中的模型依赖，或运行 python app.py --provider mediapipe。"
            )
    command = [str(application), "-m", "sma", *argv]
    if args.command == "test":
        command = [str(application), "-m", "pytest", "-q"]
    elif args.command in ("serve", "doctor"):
        provider = provider or "mediapipe"
        if args.provider is None:
            command.extend(["--provider", provider])
        if provider in ("mediapipe", "mediapipe_lite") and not os.environ.get("SMA_MP_PYTHON"):
            os.environ["SMA_MP_PYTHON"] = str(
                find_python(
                    candidates,
                    ("from mediapipe.tasks.python import vision" if provider == "mediapipe_lite" else
                     "from mediapipe.python.solution_base import SolutionBase"),
                    "未找到 MediaPipe。请将 SMA_MP_PYTHON 设为安装了 mediapipe==0.10.21 的解释器。",
                )
            )
        print(f"Application {application} | Pose {provider}", flush=True)
    return command


def stop_services(processes):
    active = [p for p in processes if p.poll() is None]
    for process in active:
        try:
            if os.name == "nt":
                process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                process.terminate()
        except OSError:
            pass  # The child may already have exited.
    deadline = time.monotonic() + 15
    for process in active:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                if os.name == "nt":
                    # Windows venv executables may have a separate interpreter child.
                    try:
                        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)],
                                       capture_output=True, timeout=5, check=True)
                    except (OSError, subprocess.SubprocessError):
                        process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)


def supervise(commands):
    processes = {}
    options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
               else {"start_new_session": True})
    stop_signal = signal.SIGBREAK if os.name == "nt" else signal.SIGTERM
    previous = signal.signal(stop_signal, signal.default_int_handler)
    try:
        for name, command in commands:
            try:
                processes[name] = subprocess.Popen(command, **options)
            except OSError as exc:
                raise SystemExit(f"{name}服务启动失败。{exc}") from exc
        print("按 Ctrl+C 可停止本次启动的服务。", flush=True)
        while True:
            for name, process in processes.items():
                code = process.poll()
                if code is not None:
                    print(f"{name}服务已退出（{code}）。", flush=True)
                    return code
            time.sleep(0.25)
    except KeyboardInterrupt:
        return 0
    finally:
        try:
            stop_services(processes.values())
        finally:
            signal.signal(stop_signal, previous)


def serve_all(args):
    rag = rag_parser().parse_args([])
    print(f"评分工作台  http://127.0.0.1:{args.port}/ui/\n多模态问答  http://127.0.0.1:{rag.port}/", flush=True)
    root = Path(args.data)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "launcher.lock").open("a+b") as lock:
        another_launcher = False
        try:
            lock_file(lock)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            another_launcher = True

        score_up = already_serving(args)
        sources = source_paths(rag.corpus, rag.courseware, rag.text_library)
        rag_up = workspace_running(rag.port, "/api/rag/health", workspace_signature(rag.data, True, *sources))
        if score_up and rag_up:
            print("两个服务均已就绪。", flush=True)
            return 0
        if another_launcher:
            print("此工作区的统一入口已在运行，可在原终端查看启动进度。", flush=True)
            return 0
        commands = []
        if not score_up:
            commands.append(("评分", scoring_command(args, ["serve"])))
        if not rag_up:
            commands.append(("问答", rag_command(["serve"])))
        return supervise(commands)


def main():
    argv = sys.argv[1:]
    os.chdir(ROOT)
    if argv[:1] == ["rag"]:
        return subprocess.call(rag_command(argv[1:]), cwd=ROOT)
    parser = argument_parser(extra_commands=("test", "rag"))
    parser.epilog = "python app.py 同时启动评分和问答。serve 单独启动评分，rag 单独启动问答。"
    args = parser.parse_args(argv)
    if not argv:
        return serve_all(args)
    if args.command == "serve" and already_serving(args):
        entry = "docs" if args.api_only else "ui/"
        print(f"服务已启动，请打开 http://127.0.0.1:{args.port}/{entry}")
        return 0
    if args.command == "models":
        models()
        return 0
    if args.command == "lite-model":
        lite_model()
        return 0

    command = scoring_command(args, argv)
    if args.command == "test":
        rag_tests = ["tests/test_courseware.py", "tests/test_qwen.py",
                     *(p.as_posix() for p in sorted(Path("tests").glob("test_rag*.py")))]
        rag = [str(rag_python(testing=True)), "-m", "pytest", "-q", *rag_tests]
        score_result = subprocess.call([*command, *(f"--ignore={p}" for p in rag_tests)])
        rag_result = subprocess.call(rag)
        return score_result or rag_result

    # The child shares the console and receives Ctrl+C to shut down its workers.
    with subprocess.Popen(command) as process:
        try:
            return process.wait()
        except KeyboardInterrupt:
            return process.wait()


if __name__ == "__main__":
    raise SystemExit(main())
