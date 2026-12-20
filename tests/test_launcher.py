import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import app


@pytest.mark.parametrize(
    ("rtmw_available", "requested", "selected"),
    [(True, None, "rtmw"), (False, None, "mediapipe"), (False, "rtmw", None)],
)
def test_backend_uses_same_interpreter_as_application(work, monkeypatch, rtmw_available, requested, selected):
    for name in ("rtmw.onnx", "yolox_tiny.onnx"):
        (work / name).touch()
    monkeypatch.setenv("SMA_MODELS", str(work.resolve()))
    monkeypatch.setenv("SMA_MP_PYTHON", "pose-python")
    monkeypatch.setattr(app.sys, "argv", ["app.py", "doctor"] + (["--provider", requested] if requested else []))
    candidates = [Path("app-only"), Path("app-with-rtmw")]
    monkeypatch.setattr(app, "interpreters", lambda: candidates)

    def probe(command, **kwargs):
        needs_rtmw = "import onnxruntime, rtmlib" in command[-1]
        available = not needs_rtmw or (rtmw_available and command[0] == str(candidates[1]))
        return app.subprocess.CompletedProcess(command, 0 if available else 1)

    monkeypatch.setattr(app.subprocess, "run", probe)
    popen = MagicMock()
    popen.return_value.__enter__.return_value.wait.return_value = 0
    monkeypatch.setattr(app.subprocess, "Popen", popen)
    if selected is None:
        with pytest.raises(SystemExit, match="rtmlib"):
            app.main()
        popen.assert_not_called()
    else:
        assert app.main() == 0
        interpreter = candidates[1] if rtmw_available else candidates[0]
        popen.assert_called_once_with([str(interpreter), "-m", "sma", "doctor", "--provider", selected])


@pytest.mark.parametrize(("score_up", "rag_up"), [(False, False), (False, True), (True, False), (True, True)])
def test_default_launches_only_missing_services(work, monkeypatch, score_up, rag_up):
    monkeypatch.setattr(app.sys, "argv", ["app.py"])
    monkeypatch.setenv("SMA_DATA", str(work.resolve()))
    probes = MagicMock(side_effect=[score_up, rag_up])
    monkeypatch.setattr(app, "workspace_running", probes)
    score = MagicMock(return_value=["score-python", "-m", "sma", "serve"])
    rag = MagicMock(return_value=["rag-python", "-m", "sma.rag", "serve"])
    supervise = MagicMock(return_value=0)
    monkeypatch.setattr(app, "scoring_command", score)
    monkeypatch.setattr(app, "rag_command", rag)
    monkeypatch.setattr(app, "supervise", supervise)

    assert app.main() == 0
    assert [call.args[:2] for call in probes.call_args_list] == [
        (7860, "/api/v1/status"), (7861, "/api/rag/health"),
    ]
    expected = []
    if not score_up:
        expected.append(("评分", score.return_value))
    if not rag_up:
        expected.append(("问答", rag.return_value))
    assert score.called == (not score_up) and rag.called == (not rag_up)
    if expected:
        supervise.assert_called_once_with(expected)
    else:
        supervise.assert_not_called()


def test_repeat_during_warmup_reuses_launcher(work, monkeypatch):
    monkeypatch.setenv("SMA_DATA", str(work.resolve()))
    monkeypatch.setattr(app, "workspace_running", lambda *args: False)
    supervise = MagicMock()
    monkeypatch.setattr(app, "supervise", supervise)
    with (work / "launcher.lock").open("a+b") as owner:
        app.lock_file(owner)
        assert app.serve_all(app.argument_parser().parse_args([])) == 0
    supervise.assert_not_called()


def test_occupied_port_must_identify_expected_workspace():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("X-SMA-Workspace", "known")
            self.end_headers()

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            assert app.workspace_running(port, "/api/rag/health", "known")
            with pytest.raises(SystemExit, match=str(port)):
                app.workspace_running(port, "/api/rag/health", "wrong")
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("failure", ["spawn", "exit"])
def test_failed_service_stops_its_sibling(monkeypatch, failure):
    first = MagicMock()
    first.poll.return_value = None
    second = MagicMock()
    second.poll.return_value = 3
    outcomes = [first, OSError("spawn failed") if failure == "spawn" else second]
    monkeypatch.setattr(app.subprocess, "Popen", MagicMock(side_effect=outcomes))
    commands = [("评分", ["score"]), ("问答", ["rag"])]
    if failure == "spawn":
        with pytest.raises(SystemExit, match="问答服务启动失败"):
            app.supervise(commands)
    else:
        assert app.supervise(commands) == 3
    first.wait.assert_called_once()
    if app.os.name == "nt":
        first.send_signal.assert_called_once_with(app.signal.CTRL_BREAK_EVENT)
    else:
        first.terminate.assert_called_once()


def test_test_command_runs_both_suites_and_reports_failure(monkeypatch):
    monkeypatch.setattr(app.sys, "argv", ["app.py", "test"])
    monkeypatch.setattr(app, "scoring_command", lambda *args: ["score-python", "-m", "pytest", "-q"])
    monkeypatch.setattr(app, "rag_python", lambda *, testing: "rag-test-python" if testing else "rag-python")
    run = MagicMock(side_effect=[1, 0])
    monkeypatch.setattr(app.subprocess, "call", run)
    assert app.main() == 1
    score, rag = (call.args[0] for call in run.call_args_list)
    assert score[0] == "score-python" and rag[0] == "rag-test-python"
    assert "tests/test_rag_ollama.py" in rag[4:]
    assert score[4:] == [f"--ignore={path}" for path in rag[4:]]
