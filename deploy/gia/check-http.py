"""Smoke-test the built FastWan adapter locally without weights or cloud calls."""
import base64
import json
from pathlib import Path
import secrets
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

binary = Path(sys.argv[1] if len(sys.argv)>1 else "target/release/fastwan").resolve(strict=True)
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = str(sock.getsockname()[1])
url = "http://127.0.0.1:" + port
credential = secrets.token_urlsafe(24)
missing = subprocess.run([binary, "gia"], env={}, capture_output=True, timeout=3)
assert missing.returncode and "missing worker credential" in missing.stderr.decode()
empty = tempfile.TemporaryDirectory()
worker = subprocess.Popen([binary,"gia"], env={"GIA_WORKER_TOKEN":credential, "PORT":port,
    "FASTWAN_UMT5_DIR":empty.name}, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
fixture = base64.b64encode(b"EMB1\1\1"+struct.pack(">II",1,4096)+bytes(8192)).decode()


def hit(path, payload=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Gia-Token"] = token
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url+path, body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=3) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        if path == "/embeddings":
            assert exc.headers["Cache-Control"] == "no-store"
            if exc.code == 503:
                assert exc.read() == b"embedding unavailable"
        return exc.code


try:
    for _ in range(15):
        try:
            if hit("/ping") == 200:
                break
        except urllib.error.URLError:
            time.sleep(.1)
    assert hit("/ping") == 200
    assert hit("/health") == 200
    assert hit("/unknown") == 404
    assert hit("/generate", {}) == 401
    assert hit("/generate", {}, "wrong-token") == 401
    assert hit("/generate", {}, credential) == 400
    for bad in [
        {"model":"../something"},
        {"model":"self-forcing", "frames":961},
        {"model":"fastwan", "frames":82},
        {"model":"fastwan-int8", "args":[]},
    ]:
        assert hit("/generate", {**bad,"emb1_b64":fixture}, credential) == 400
    text = {"prompt":"do-not-log-this-unique-prompt"}
    assert hit("/embeddings", text) == 401
    assert hit("/embeddings", text, "wrong-token") == 401
    assert hit("/embeddings", {}, credential) == 400
    assert hit("/embeddings", {"prompt":"  "}, credential) == 400
    assert hit("/embeddings", {**text,"path":"/tmp"}, credential) == 400
    assert hit("/embeddings", {"prompt":"x"*65536}, credential) == 413
    assert hit("/embeddings", text, credential) == 503
    assert hit("/generate", {}, credential) == 400
    print("19 HTTP/worker boundary checks passed")
finally:
    worker.terminate()
    stdout, stderr = worker.communicate(timeout=3)
    empty.cleanup()
    assert b"do-not-log-this-unique-prompt" not in stdout+stderr
