"""Verify a committed checkout without using the project's virtual environment."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def verify(root, patch=None):
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use Python 3.12.")
    env = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "NETWORK_MODEL_PATH",
                 "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PIP_TARGET", "PIP_PREFIX", "PIP_USER"):
        env.pop(name, None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["MPLBACKEND"] = "Agg"

    def call(folder, *cmd):
        subprocess.run(cmd, cwd=folder, env=env, check=True)

    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    print("Clean checkout of", revision, flush=True)
    with tempfile.TemporaryDirectory(prefix="td-check-") as tmp:
        repo = Path(tmp)/"repo"
        venv = Path(tmp)/"env"
        call(root, "git", "clone", "--no-hardlinks", "--no-checkout", str(root), str(repo))
        call(repo, "git", "checkout", "--detach", revision)
        if patch:
            print("Applying candidate patch only in the temporary checkout.", flush=True)
            call(repo, "git", "apply", "--check", str(patch))
            call(repo, "git", "apply", str(patch))
        call(repo, sys.executable, "-I", "-m", "venv", str(venv))
        py = venv/("Scripts/python.exe" if os.name == "nt" else "bin/python")
        env["PATH"] = str(py.parent) + os.pathsep + env.get("PATH", "")
        env["VIRTUAL_ENV"] = str(venv)
        call(repo, str(py), "-m", "pip", "install", "-r", "requirements.txt")
        call(repo, str(py), "-m", "pip", "check")
        call(repo, str(py), "-m", "pytest", "-q")
    print("Clean installation passed. Temporary checkout removed.")


if __name__ == "__main__":
    verify(ROOT)
