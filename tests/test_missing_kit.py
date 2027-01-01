"""Commands should explain how to supply missing organiser inputs."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("args", [
    ["-m", "twoclocks.practice", "--device", "cpu", "--out", "out.json"],
    ["-m", "twoclocks.oracle", "--device", "cpu", "--out", "out.json"],
    ["-m", "twoclocks.stress", "--device", "cpu", "--out", "out"],
    ["-m", "twoclocks.workloads"],
    ["scripts/check_public_canary.py"],
])
def test_missing_kit_file_message(tmp_path, args):
    for name in ("twoclocks", "scripts"):
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "submission.py", tmp_path / "submission.py")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable] + args, cwd=tmp_path, env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    assert p.returncode != 0
    assert "Missing input file:" in p.stderr
    assert "Official kit files" in p.stderr
    assert "Traceback" not in p.stderr
