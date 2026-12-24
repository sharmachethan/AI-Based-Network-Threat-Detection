"""Supervise local Threat Desk services from one foreground terminal."""
import argparse
import hashlib
import importlib.metadata as packages
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
API = f"http://{HOST}:8000"
UI = f"http://{HOST}:8501"
MODEL = "models/logistic_regression_baseline.joblib"
SPEC = "reports/psi_reference_training_v1.json"
MODEL_SHA = "7e5dad8c88634a3935c009c1818acca9c8c39b117acd69fa8c8405093516e061"
SPEC_SHA = "1c90c9693fd4c968699f6588f974d31049ef02b5d8b440dcbbfaa8ab7233cdb6"
HTTP = build_opener(ProxyHandler({}))


def dependencies(root):
    issues = []
    for line in (root / "requirements.txt").read_text(encoding="utf-8-sig").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, pin = line.split("==", 1)
        try:
            actual = packages.version(name)
        except packages.PackageNotFoundError:
            actual = "missing"
        if actual != pin:
            issues.append(f"{line} (found {actual})")
    if issues:
        raise RuntimeError("Environment differs from requirements.txt: " + ", ".join(issues)
                           + "\nReview the environment before installing dependencies.")
    subprocess.run([sys.executable, "-m", "pip", "check"], cwd=root, check=True)


def artifacts(root):
    for file in ("src/api.py", "src/dashboard.py", "web/index.html",
                 "src/pages/1_Drift_Monitor.py", "src/pages/2_Drift_History.py", MODEL, SPEC):
        if not (root/file).is_file():
            raise RuntimeError(f"Missing {file}. Restore the original local file.")
    override = os.environ.get("NETWORK_MODEL_PATH")
    if override is not None and (root/override).resolve() != (root/MODEL).resolve():
        raise RuntimeError("NETWORK_MODEL_PATH overrides the evaluated model. Check your shell.")
    for file, expected in ((MODEL, MODEL_SHA), (SPEC, SPEC_SHA)):
        with (root/file).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise RuntimeError(f"{file} differs from the evaluated copy. Check your local backup.")
    spec = json.loads((root/SPEC).read_bytes())
    if len(spec["features"]) != 78 or spec["smoothing"]["pseudocount_per_category"] != 0.5:
        raise RuntimeError("Unexpected reference schema.")
    if spec["provenance"]["model_sha256"] != MODEL_SHA:
        raise RuntimeError("The reference belongs to a different model.")


def free_port(port):
    with socket.socket() as sock:
        if os.name == "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        elif hasattr(socket, "SO_REUSEADDR"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((HOST, port))
        except OSError as exc:
            raise RuntimeError(f"Port {port} unavailable. Stop any previous server you started.") from exc


def ready(url, kind):
    try:
        with HTTP.open(url, timeout=1) as resp:
            if resp.status != 200 or resp.geturl() != url:
                return False
            if kind == "api":
                data = json.load(resp)
                return isinstance(data, dict) and data.get("status") == "healthy"
            if kind == "ui":
                return resp.read(16).strip() == b"ok"
            return bool(resp.read(1))
    except (OSError, ValueError):
        return False


def check_alive(children):
    for name, process in children:
        if process.poll() is not None:
            raise RuntimeError(f"{name} exited with code {process.returncode}. Check its log above.")


def wait_ready(children, url, kind, timeout=75):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        check_alive(children)
        if ready(url, kind):
            check_alive(children)
            return
        time.sleep(.4)
    raise RuntimeError(f"Readiness timeout at {url}")


def shutdown(children):
    for _, p in reversed(children):
        if p.poll() is None:
            try:
                p.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            except OSError:
                pass
    for name, p in reversed(children):
        try:
            p.wait(timeout=6)
        except subprocess.TimeoutExpired:
            print(f"{name} did not exit within six seconds. Stopping its process.")
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def open_interfaces(demo=False, no_browser=False):
    if no_browser:
        return
    urls = (UI, API + "/console/", API + "/docs") if demo else (UI,)
    for url in urls:
        try:
            opened = webbrowser.open_new_tab(url) if demo else webbrowser.open(url)
        except (OSError, webbrowser.Error):
            opened = False
        if not opened:
            print(f"Open manually: {url}")


def run(no_browser=False, demo=False):
    children = []
    env = dict(os.environ, NETWORK_MODEL_PATH=str(ROOT/MODEL), PYTHONUNBUFFERED="1")
    def start(name, args):
        print(f"Starting {name}...", flush=True)
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        proc = subprocess.Popen([sys.executable, "-m", "src.launch_threatdesk", "--child", *args],
                                env=env, cwd=ROOT, creationflags=flags, start_new_session=os.name!="nt")
        children.append((name, proc))

    try:
        start("FastAPI", ["uvicorn", "src.api:app", "--host", HOST, "--port", "8000"])
        wait_ready(children, API+"/health", "api")
        wait_ready(children, API+"/console/", "page")
        start("Streamlit", ["streamlit", "run", "src/dashboard.py", "--server.address", HOST,
                            "--server.port", "8501", "--server.headless", "true",
                            "--browser.gatherUsageStats", "false"])
        wait_ready(children, UI+"/_stcore/health", "ui")
        wait_ready(children, API+"/health", "api")
        if demo:
            wait_ready(children, API+"/docs", "page")
            wait_ready(children, API+"/openapi.json", "page")
        print(f"Dashboard  {UI}\nConsole    {API}/console/\nAPI docs   {API}/docs"
              "\nKeep this terminal open. Press Ctrl+C once to stop both services.", flush=True)
        open_interfaces(demo=demo, no_browser=no_browser)
        while True:
            check_alive(children)
            time.sleep(.5)
    finally:
        shutdown(children)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--demo", action="store_true", help="Request dashboard, console and Swagger tabs")
    args = parser.parse_args()
    if sys.version_info[:2] != (3,12):
        raise RuntimeError("Use the project Python 3.12 environment.")
    dependencies(ROOT)
    artifacts(ROOT)
    for port in (8000,8501):
        free_port(port)
    print("Preflight passed. Dependencies, model, PSI reference and ports are ready.", flush=True)
    if not args.check:
        run(no_browser=args.no_browser, demo=args.demo)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        import runpy
        sys.argv = sys.argv[2:]
        if sys.argv[0] not in ("uvicorn","streamlit"):
            raise SystemExit(2)
        if os.name == "nt":
            signal.signal(signal.SIGBREAK, lambda *_: signal.raise_signal(signal.SIGINT))
        runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
    else:
        try:
            main()
        except KeyboardInterrupt:
            print("Threat Desk stopped.")
        except (OSError, RuntimeError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
            print(f"Startup stopped: {exc}", file=sys.stderr)
            raise SystemExit(1)
