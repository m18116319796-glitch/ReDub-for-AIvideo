import sys
import io
import os
import json
import zipfile
import subprocess
import socket
import time
import requests
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_SERVER = "http://127.0.0.1:8000"
SERVER = os.getenv("TTS_SERVER", DEFAULT_SERVER).rstrip("/")
SSH_HOST = "autodl"
REMOTE_DIR = "/root/autodl-tmp/dub_zyx/index-tts-main"


def ensure_connection():
    def healthy():
        try:
            return requests.get(f"{SERVER}/health", timeout=2).ok
        except requests.RequestException:
            return False

    if healthy():
        print("[Connection] Reusing existing service")
        return

    # 自定义服务地址不使用 AutoDL 自动连接
    if SERVER != DEFAULT_SERVER:
        raise RuntimeError(f"TTS service unavailable: {SERVER}")

    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]

    print("[Connection] Checking remote service...")
    remote_cmd = f"""
cd '{REMOTE_DIR}' || exit 1
test -x .venv/bin/python || exit 1
if ! curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    nohup flock -n .server.lock .venv/bin/python -u server.py >>server.log 2>&1 </dev/null &
fi
"""
    subprocess.run(ssh + [SSH_HOST, remote_cmd], check=True, timeout=30)

    # 复用已有的本地端口转发，否则建立新的隧道
    with socket.socket() as sock:
        sock.settimeout(1)
        port_open = sock.connect_ex(("127.0.0.1", 8000)) == 0

    if not port_open:
        print("[Connection] Creating SSH tunnel...")
        subprocess.run(ssh + [
            "-fNT", "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3",
            "-L", "127.0.0.1:8000:127.0.0.1:8000", SSH_HOST
        ], check=True, timeout=30)

    print("[Connection] Waiting for model...")
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if healthy():
            print("[Connection] Service ready")
            return
        time.sleep(2)

    raise RuntimeError(
        f"TTS service not ready. Check: ssh {SSH_HOST} "
        f"'tail -n 50 {REMOTE_DIR}/server.log' "
        "and verify that local port 8000 is the correct SSH tunnel."
    )


def ask(json_path, output_dir=ROOT / "voice"):
    plan = json.loads(
        Path(json_path).read_text(encoding="utf-8")
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 自动建立连接并检查远程服务
    ensure_connection()
    response = requests.get(f"{SERVER}/health", timeout=10)
    response.raise_for_status()
    print("[Server]", response.json())

    # 发送配音任务
    print("[TTS] Sending request...")

    response = requests.post(
        f"{SERVER}/dub",
        json=plan,
        timeout=3600
    )

    if not response.ok:
        raise RuntimeError(response.text)

    # 检查并保存返回的音频
    expected = {
        f"{line['line_id']+1:03d}.wav"
        for line in plan
    }

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        if set(archive.namelist()) != expected:
            raise ValueError("Unexpected audio files")

        for name in sorted(expected):
            path = output_dir / name
            path.write_bytes(archive.read(name))
            print("[Saved]", path)

    print("[TTS] Completed")

    return output_dir


if __name__ == "__main__":
    ask(*sys.argv[1:])
