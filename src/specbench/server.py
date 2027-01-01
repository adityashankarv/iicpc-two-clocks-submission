"""Start/stop a llama-server process for one benchmark config."""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


class LlamaServer:
    def __init__(self, binary: Path, models_dir: Path, config: dict, *, threads: int,
                 port: int, extra_args: list[str], log_path: Path):
        self.binary = Path(binary)
        self.models_dir = Path(models_dir)
        self.config = config
        self.threads = threads
        self.port = port
        self.extra_args = extra_args
        self.log_path = Path(log_path)
        self.proc: subprocess.Popen | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def command(self) -> list[str]:
        cfg = self.config
        cmd = [str(self.binary), "-m", str(self.models_dir / cfg["target"]),
               "--host", "127.0.0.1", "--port", str(self.port),
               "-t", str(self.threads), "-tb", str(self.threads)]
        if cfg.get("draft"):
            cmd += ["-md", str(self.models_dir / cfg["draft"]),
                    "-td", str(self.threads), "-tbd", str(self.threads)]
        cmd += list(cfg.get("spec_args", []))
        cmd += list(cfg.get("server_args", []))
        cmd += list(self.extra_args)
        return cmd

    def __enter__(self) -> "LlamaServer":
        for name in [self.config["target"], self.config.get("draft")]:
            if name and not (self.models_dir / name).is_file():
                raise FileNotFoundError(f"missing model {self.models_dir / name}; run scripts/download_models.sh")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("w")
        self.proc = subprocess.Popen(self.command(), stdout=self._log, stderr=subprocess.STDOUT,
                                     env={**os.environ})
        self._wait_healthy(timeout=300)
        return self

    def _wait_healthy(self, timeout: float) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early (code {self.proc.returncode}); see {self.log_path}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(0.5)
        raise TimeoutError(f"llama-server not healthy after {timeout}s; see {self.log_path}")

    def chat(self, prompt: str, *, max_tokens: int, seed: int, timeout: float = 900) -> tuple[dict, float]:
        """Send one greedy chat request; return (response json, client wall seconds)."""
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "seed": seed,
            "cache_prompt": False,
            "stream": False,
        }
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
        return data, time.perf_counter() - t0

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._log.close()
