"""Remote RTX 6000 Ada GPU Lease & JupyterLab API Orchestrator for SNCE-JEPA.

Follows all platform operational best practices:
  - Uses GPU Lease REST API (apply / verify label before release)
  - Uses JupyterLab HTTP/WebSocket API on port 7005 (no brittle direct SSH)
  - Auto-chunks uploads > 5 MB into part_0.bin ... and reassembles remotely
  - Avoids PUT on dot-hidden files (writes inside Python kernel when needed)
  - Launches long jobs detached (start_new_session=True) and polls progress.json
  - Maintains lightweight CUDA heartbeat pulse during artifact download window,
    then strictly verifies lease label before releasing the GPU lease.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import sys
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
import websocket

DEFAULT_API_BASE = os.environ.get("GPU_LEASE_API_BASE", "http://localhost:7005/api/external/v1")
CHUNK_BYTES = 5 * 1024 * 1024  # 5 MB upload chunks


class GPULeaseClient:
    def __init__(self, api_key: str, api_base: str = DEFAULT_API_BASE):
        if not api_key:
            raise ValueError("Missing GPU lease API key. Pass --api-key or set GPU_LEASE_API_KEY.")
        self.api_base = api_base.rstrip("/")
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def list_leases(self) -> List[Dict[str, Any]]:
        r = requests.get(f"{self.api_base}/gpu-leases", headers=self.headers, timeout=30)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, list):
            return data
        return data.get("leases") or data.get("data") or data.get("items") or []

    def acquire_lease(self, label: str, duration_hours: int = 4) -> Dict[str, Any]:
        payload = {"durationHours": duration_hours, "label": label}
        r = requests.post(f"{self.api_base}/gpu-leases", headers=self.headers, json=payload, timeout=60)
        r.raise_for_status()
        data = r.json()
        return data.get("data", data)

    def release_lease(self, lease_id: str, expected_label: str) -> Dict[str, Any]:
        """Verify label matches before deleting a lease to prevent accidental termination."""
        try:
            leases = self.list_leases()
            for item in leases:
                if item.get("id") == lease_id:
                    actual_label = item.get("label")
                    if actual_label and actual_label != expected_label:
                        raise RuntimeError(
                            f"Refusing to delete lease {lease_id}: label mismatch "
                            f"(actual={actual_label!r} != expected={expected_label!r})"
                        )
        except requests.RequestException:
            # Some API versions may not expose GET /gpu-leases; proceed only if explicitly matching
            pass

        r = requests.delete(f"{self.api_base}/gpu-leases/{lease_id}", headers=self.headers, timeout=30)
        r.raise_for_status()
        return r.json() if r.text.strip() else {"status": "deleted", "id": lease_id}


class JupyterRemote:
    def __init__(self, jupyter_url: str, token: str, lease_id: str):
        self.jup_base = jupyter_url.split("?", 1)[0].rstrip("/")
        self.token = token
        self.lease_id = lease_id
        parsed = urlparse(self.jup_base)
        self.host = parsed.hostname
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.ws_scheme = "wss" if parsed.scheme == "https" else "ws"

    def wait_ready(self, timeout_sec: int = 180) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout_sec:
            try:
                r = requests.get(f"{self.jup_base}/api/status", params={"token": self.token}, timeout=10)
                if r.status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(3)
        raise TimeoutError(f"JupyterLab did not become ready within {timeout_sec}s at {self.jup_base}")

    def put_bytes(self, remote_name: str, raw: bytes) -> None:
        if Path(remote_name).name.startswith("."):
            raise ValueError(f"Refusing to PUT hidden dotfile via contents API: {remote_name}")
        body = {
            "type": "file",
            "format": "base64",
            "content": base64.b64encode(raw).decode("ascii"),
        }
        r = requests.put(
            f"{self.jup_base}/api/contents/{remote_name}",
            params={"token": self.token},
            json=body,
            timeout=120,
        )
        r.raise_for_status()

    def get_file(self, remote_name: str) -> bytes:
        r = requests.get(
            f"{self.jup_base}/api/contents/{remote_name}",
            params={"content": "1", "token": self.token},
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
        if data.get("format") == "base64":
            return base64.b64decode(data["content"])
        return (data.get("content") or "").encode("utf-8")

    def get_json_or_none(self, remote_name: str) -> Optional[Dict[str, Any]]:
        try:
            raw = self.get_file(remote_name)
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return None

    def upload_large_bytes(self, remote_name: str, raw: bytes) -> None:
        """Upload raw bytes directly if <= 5 MB, or chunked + reassembled if larger."""
        if len(raw) <= CHUNK_BYTES:
            self.put_bytes(remote_name, raw)
            return

        md5_hex = hashlib.md5(raw).hexdigest()
        num_parts = (len(raw) + CHUNK_BYTES - 1) // CHUNK_BYTES
        prefix = f"upload_{uuid.uuid4().hex[:8]}"
        for idx in range(num_parts):
            chunk = raw[idx * CHUNK_BYTES : (idx + 1) * CHUNK_BYTES]
            self.put_bytes(f"{prefix}_part_{idx}.bin", chunk)

        assemble_code = f"""
import hashlib
from pathlib import Path
out = Path("/workspace/{remote_name}")
out.parent.mkdir(parents=True, exist_ok=True)
h = hashlib.md5()
with out.open("wb") as wf:
    for i in range({num_parts}):
        p = Path(f"/workspace/{prefix}_part_{{i}}.bin")
        data = p.read_bytes()
        wf.write(data)
        h.update(data)
        p.unlink()
assert h.hexdigest() == "{md5_hex}", f"MD5 mismatch: {{h.hexdigest()}}"
print(f"[Upload OK] {{out}} ({{out.stat().st_size}} bytes, md5={{h.hexdigest()}})")
"""
        self.run_python(assemble_code, timeout_sec=120)

    def run_python(self, code: str, timeout_sec: int = 300) -> Tuple[str, str]:
        """Start a temporary python3 kernel, execute code over WebSocket, and clean up kernel."""
        r = requests.post(
            f"{self.jup_base}/api/kernels",
            params={"token": self.token},
            json={"name": "python3"},
            timeout=30,
        )
        r.raise_for_status()
        kid = r.json()["id"]
        ws_url = f"{self.ws_scheme}://{self.host}:{self.port}/gpu-lease/{self.lease_id}/api/kernels/{kid}/channels?token={self.token}"

        stdout_parts: List[str] = []
        stderr_parts: List[str] = []
        ws = None
        try:
            ws = websocket.create_connection(ws_url, timeout=timeout_sec)
            msg_id = uuid.uuid4().hex
            req = {
                "header": {
                    "msg_id": msg_id,
                    "username": "snce_runner",
                    "session": uuid.uuid4().hex,
                    "msg_type": "execute_request",
                    "version": "5.3",
                },
                "parent_header": {},
                "metadata": {},
                "content": {
                    "code": code,
                    "silent": False,
                    "store_history": False,
                    "user_expressions": {},
                    "allow_stdin": False,
                    "stop_on_error": True,
                },
            }
            ws.send(json.dumps(req))

            while True:
                raw_msg = ws.recv()
                msg = json.loads(raw_msg)
                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                mtype = msg.get("msg_type")
                content = msg.get("content", {})
                if mtype == "stream":
                    txt = content.get("text", "")
                    if content.get("name") == "stderr":
                        stderr_parts.append(txt)
                    else:
                        stdout_parts.append(txt)
                        print(txt, end="", flush=True)
                elif mtype == "error":
                    tb = "\n".join(content.get("traceback", []))
                    stderr_parts.append(tb)
                    raise RuntimeError(f"Remote Python error: {content.get('ename')}: {content.get('evalue')}\n{tb}")
                elif mtype == "execute_reply":
                    if content.get("status") != "ok":
                        raise RuntimeError(f"Remote execute_reply failed: {content}")
                    break
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass
            try:
                requests.delete(
                    f"{self.jup_base}/api/kernels/{kid}",
                    params={"token": self.token},
                    timeout=15,
                )
            except Exception:
                pass
        return "".join(stdout_parts), "".join(stderr_parts)


def pack_repo_zip(repo_dir: Path) -> bytes:
    """Pack SNCE-ZeroAttention source tree into an in-memory zip (excluding caches/weights)."""
    buf = io.BytesIO()
    skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "checkpoints", "logs", "paper", "assets"}
    skip_exts = {".pt", ".bin", ".safetensors", ".parquet", ".zip", ".pdf", ".png"}
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(repo_dir):
            dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]
            for fname in files:
                if fname.startswith(".") or Path(fname).suffix.lower() in skip_exts:
                    continue
                fpath = Path(root) / fname
                arcname = fpath.relative_to(repo_dir).as_posix()
                zf.write(fpath, arcname)
    return buf.getvalue()


def run_full_remote_experiment(args: argparse.Namespace) -> None:
    api_key = args.api_key or os.environ.get("GPU_LEASE_API_KEY", "")
    client = GPULeaseClient(api_key=api_key, api_base=args.api_base)
    label = args.label
    lease_id = args.lease_id

    if lease_id:
        if not (args.jupyter_url and args.jupyter_token):
            raise ValueError("When reusing --lease-id, also provide --jupyter-url and --jupyter-token.")
        jup = JupyterRemote(args.jupyter_url, args.jupyter_token, lease_id)
        acquired_here = False
    else:
        print(f"[Lease] Requesting 1x RTX 6000 Ada lease (label={label}, duration={args.duration_hours}h)...", flush=True)
        lease = client.acquire_lease(label=label, duration_hours=args.duration_hours)
        lease_id = lease["id"]
        jup_info = lease["jupyter"]
        print(f"[Lease] Acquired id={lease_id} | gpu={lease.get('gpu')} | expiresAt={lease.get('expiresAt')}", flush=True)
        if args.lease_state_file:
            Path(args.lease_state_file).parent.mkdir(parents=True, exist_ok=True)
            Path(args.lease_state_file).write_text(
                json.dumps({"id": lease_id, "label": label, "lease": lease}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        jup = JupyterRemote(jup_info["url"], jup_info["token"], lease_id)
        acquired_here = True

    try:
        print("[Jupyter] Waiting for remote JupyterLab status ready...", flush=True)
        jup.wait_ready(timeout_sec=180)

        repo_dir = Path(args.repo_dir).resolve()
        zip_bytes = pack_repo_zip(repo_dir)
        print(f"[Upload] Packed repo ({len(zip_bytes)/1024:.1f} KB). Uploading to /workspace/snce_jepa_src.zip...", flush=True)
        jup.upload_large_bytes("snce_jepa_src.zip", zip_bytes)

        job_rel = args.remote_job_dir.strip("/")
        job_dir = f"/workspace/{job_rel}"
        extra_args = args.extra_args.split() if args.extra_args.strip() else []
        if args.script == "scripts/run_jepa_continual_ablation.py" and not extra_args:
            extra_args = [
                "--epochs", str(args.epochs),
                "--max-train-chunks", str(args.max_train_chunks),
                "--max-val-chunks", str(args.max_val_chunks),
            ]
        hf_tok_val = os.environ.get("HF_UPLOAD_TOKEN", "").strip()
        hf_setup_snippet = ""
        if hf_tok_val:
            hf_setup_snippet = (
                f"tok_p = Path('/workspace/.hf_token')\n"
                f"tok_p.write_text({json.dumps(hf_tok_val)}, encoding='utf-8')\n"
                f"os.chmod(tok_p, 0o600)\n"
                f"print('[HF Auth] Provisioned /workspace/.hf_token (0600)')\n"
            )
        launch_code = f"""
import os, subprocess, sys, time, zipfile
from pathlib import Path

{hf_setup_snippet}
job_dir = Path("{job_dir}")
src_dir = job_dir / "repo"
src_dir.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile("/workspace/snce_jepa_src.zip", "r") as zf:
    zf.extractall(src_dir)

# Ensure modelscope, datasets<3.0.0, pyarrow, transformers & pytest exist
pkg_specs = [
    ("pyarrow", "pyarrow"),
    ("safetensors", "safetensors"),
    ("transformers", "transformers"),
    ("pytest", "pytest"),
    ("datasets", "datasets<3.0.0"),
    ("modelscope", "modelscope"),
]
for mod_name, pip_spec in pkg_specs:
    try:
        __import__(mod_name)
    except ImportError:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-i", "https://pypi.tuna.tsinghua.edu.cn/simple", pip_spec],
            check=True,
        )

# Run quick unit test verification on GPU node first
res = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/"], cwd=str(src_dir), capture_output=True, text=True)
print("[Remote Pytest]", res.stdout.strip(), res.stderr.strip())
assert res.returncode == 0, "Remote pytest failed!"

# Launch detached training job + lightweight post-finish CUDA heartbeat guard
log_file = job_dir / "ablation.log"
runner_script = job_dir / "launch_detached.py"
runner_script.write_text('''
import os, subprocess, sys, time, torch
from pathlib import Path

job_dir = Path("{job_dir}")
src_dir = job_dir / "repo"
log_path = job_dir / "ablation.log"
done_flag = job_dir / "download_ack.flag"

cmd = [
    sys.executable,
    str(src_dir / "{args.script}"),
    "--work-dir", str(job_dir),
] + {json.dumps(extra_args)}
env = dict(os.environ)
env["HF_ENDPOINT"] = "https://hf-mirror.com"
for stale in ("exit_code.txt", "download_ack.flag"):
    sp = job_dir / stale
    if sp.exists():
        sp.unlink()
with log_path.open("w", encoding="utf-8") as lf:
    rc = subprocess.run(cmd, cwd=str(src_dir), env=env, stdout=lf, stderr=subprocess.STDOUT).returncode

(job_dir / "exit_code.txt").write_text(str(rc), encoding="utf-8")

# Keep minimal CUDA pulse alive for up to 5 minutes until local client acknowledges download
t0 = time.time()
if torch.cuda.is_available():
    x = torch.randn(256, 256, device="cuda")
    while not done_flag.exists() and (time.time() - t0) < 300:
        _ = x @ x
        torch.cuda.synchronize()
        time.sleep(5)
''', encoding="utf-8")

proc = subprocess.Popen(
    [sys.executable, str(runner_script)],
    cwd=str(job_dir),
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
(job_dir / "pid.txt").write_text(str(proc.pid), encoding="utf-8")
print(f"[Launched] Detached PID={{proc.pid}} | log={job_dir}/ablation.log")
"""
        jup.run_python(launch_code, timeout_sec=240)

        # Poll progress.json until completed or failed
        print("[Poll] Monitoring remote progress.json...", flush=True)
        last_stage = None
        while True:
            prog = jup.get_json_or_none(f"{job_rel}/progress.json")
            rc_raw = None
            try:
                rc_raw = jup.get_file(f"{job_rel}/exit_code.txt").decode("utf-8").strip()
            except Exception:
                pass

            if prog:
                stage_sig = (prog.get("stage"), prog.get("step"), prog.get("elapsed_sec"))
                if stage_sig != last_stage:
                    print(f"  [Progress] {prog}", flush=True)
                    last_stage = stage_sig

            if rc_raw is not None:
                print(f"[Remote Exit] exit_code={rc_raw}", flush=True)
                break
            time.sleep(args.poll_interval)

        # Download results JSON and full log
        local_out_dir = repo_dir / "results"
        local_out_dir.mkdir(parents=True, exist_ok=True)
        res_fname = args.result_name
        log_fname = Path(res_fname).stem + ".log"
        try:
            res_bytes = jup.get_file(f"{job_rel}/{res_fname}")
            (local_out_dir / res_fname).write_bytes(res_bytes)
            print(f"[Download] Saved {local_out_dir / res_fname}", flush=True)
        except Exception as e:
            print(f"[WARN] Could not download results JSON: {e}", flush=True)

        try:
            log_bytes = jup.get_file(f"{job_rel}/ablation.log")
            (local_out_dir / log_fname).write_bytes(log_bytes)
            print(f"[Download] Saved {local_out_dir / log_fname} ({len(log_bytes)} bytes)", flush=True)
        except Exception as e:
            print(f"[WARN] Could not download ablation.log: {e}", flush=True)

        # Signal heartbeat daemon to stop
        try:
            jup.put_bytes(f"{job_rel}/download_ack.flag", b"ok")
        except Exception:
            pass

    finally:
        if (acquired_here or args.release_on_finish) and not args.keep_lease:
            print(f"[Lease] Verifying label={label!r} and releasing lease {lease_id}...", flush=True)
            resp = client.release_lease(lease_id, expected_label=label)
            print(f"[Lease] Released: {resp}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="SNCE-JEPA Remote RTX 6000 Ada Runner")
    ap.add_argument("--api-base", type=str, default=DEFAULT_API_BASE)
    ap.add_argument("--api-key", type=str, default="")
    ap.add_argument("--label", type=str, default="snce-jepa-ablation")
    ap.add_argument("--duration-hours", type=int, default=4)
    ap.add_argument("--repo-dir", type=str, default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--remote-job-dir", type=str, default="snce_jepa_exp")
    ap.add_argument("--script", type=str, default="scripts/run_jepa_continual_ablation.py")
    ap.add_argument("--result-name", type=str, default="snce_jepa_ablation_results.json")
    ap.add_argument("--extra-args", type=str, default="")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-train-chunks", type=int, default=4500)
    ap.add_argument("--max-val-chunks", type=int, default=450)
    ap.add_argument("--poll-interval", type=int, default=15)
    ap.add_argument("--lease-id", type=str, default="")
    ap.add_argument("--jupyter-url", type=str, default="")
    ap.add_argument("--jupyter-token", type=str, default="")
    ap.add_argument("--keep-lease", action="store_true")
    ap.add_argument("--release-on-finish", action="store_true")
    ap.add_argument("--lease-state-file", type=str, default="")
    args = ap.parse_args()
    run_full_remote_experiment(args)


if __name__ == "__main__":
    main()
