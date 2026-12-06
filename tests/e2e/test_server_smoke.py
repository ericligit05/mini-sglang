"""
End-to-end smoke test: start the server the way the README does and talk to it over HTTP.

Needs a GPU and the model weights, so it skips on CPU-only machines. Run it with
`pytest tests/e2e`; set MINISGL_TEST_MODEL to use another model and MINISGL_TEST_ARGS to
pass extra server flags (for example "--attn fi").
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest
import torch

MODEL = os.environ.get("MINISGL_TEST_MODEL", "Qwen/Qwen3-0.6B")
PORT = int(os.environ.get("MINISGL_TEST_PORT", "19190"))
BASE = f"http://127.0.0.1:{PORT}"

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _post(path: str, body: dict, timeout: float = 120) -> str:
    req = urllib.request.Request(
        BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode()


@pytest.fixture(scope="module")
def server():
    cmd = [sys.executable, "-m", "minisgl", "--model", MODEL, "--port", str(PORT)]
    cmd += shlex.split(os.environ.get("MINISGL_TEST_ARGS", ""))
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        deadline = time.time() + 900  # the first start JIT-compiles kernels
        while True:
            assert proc.poll() is None, f"server exited with code {proc.returncode}"
            assert time.time() < deadline, "server did not become ready"
            try:
                urllib.request.urlopen(BASE + "/v1/models", timeout=5)
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(2)
        yield proc
    finally:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)


def _chat(**kwargs) -> dict:
    body = {"model": MODEL, "messages": [{"role": "user", "content": "Count from 1 to 100."}]}
    return {**body, "temperature": 0, **kwargs}


def test_chat_completion(server):
    # The first request runs the prefill attention backend for the first time; a backend that
    # cannot run on this GPU fails here, while the server itself looks healthy.
    reply = json.loads(_post("/v1/chat/completions", _chat(max_tokens=16)))
    assert reply["choices"][0]["message"]["content"]


def test_chat_completion_stream(server):
    events = [
        e for e in _post("/v1/chat/completions", _chat(max_tokens=16, stream=True)).split("\n") if e
    ]
    assert events[-1] == "data: [DONE]"
    text = "".join(json.loads(e[6:])["choices"][0]["delta"].get("content", "") for e in events[:-1])
    assert text


@pytest.mark.parametrize("max_tokens", [1, 2, 16])
def test_max_tokens_is_exact(server, max_tokens):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    reply = json.loads(_post("/v1/chat/completions", _chat(max_tokens=max_tokens, ignore_eos=True)))
    text = reply["choices"][0]["message"]["content"]
    assert len(tokenizer.encode(text, add_special_tokens=False)) == max_tokens, repr(text)
