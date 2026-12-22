"""CLI import smoke test: module invocation must work from repository root."""
import subprocess
import sys
from pathlib import Path


def test_psi_module_cli_help_smoke():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "src.psi_monitor", "--help"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--output" in result.stdout
    assert "--smoothing" in result.stdout
    assert "--bins" in result.stdout
