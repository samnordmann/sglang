"""One real SGLang server per host. Only the HTTP client measures request latency."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


def wait_for(condition, child=None, timeout=600):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if child is not None and child.poll() is not None:
            raise RuntimeError(f"server stopped with status {child.returncode}")
        if condition():
            return
        time.sleep(0.3)
    raise TimeoutError("timed out waiting for peer or service")


def healthy(ip, port):
    try:
        with urllib.request.urlopen(f"http://{ip}:{port}/health", timeout=2) as res:
            return res.status == 200
    except (OSError, urllib.error.URLError):
        return False


def terminate_own_server(child):
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=15)


def main():
    rank, harness, model, root, run, host_a, host_b = sys.argv[1:]
    out = Path(root) / run
    out.mkdir(exist_ok=True)
    ip_a, ip_b = map(socket.gethostbyname, (host_a, host_b))
    prefill = rank == "0"
    role, ip, port, gpus = ("prefill", ip_a, 19101, [0]) if prefill else ("decode", ip_b, 19102, [1, 2])
    for variable in ("no_proxy", "NO_PROXY"):
        os.environ[variable] = ",".join((os.environ.get(variable, ""), ip_a, ip_b))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)),
               SGLANG_DISAGGREGATION_NIXL_BACKEND="UCX", SGLANG_ENABLE_NIXL_KV_PACKING="0",
               SGLANG_DISAGG_STAGING_BUFFER=str(int(not run.endswith("-direct"))),
               SGLANG_DISAGG_STAGING_POOL_SIZE_MB="512")
    cmd = [sys.executable, "-m", "sglang.launch_server", "--host", ip, "--model-path", model,
           "--port", str(port), "--tp", str(len(gpus)), "--mem-fraction-static", "0.50",
           "--chunked-prefill-size", "2048", "--max-total-tokens", "16384", "--disable-radix-cache",
           "--page-size", "16", "--skip-server-warmup", "--cuda-graph-max-bs-decode", "4",
           "--disaggregation-mode", role, "--disaggregation-transfer-backend", "nixl",
           "--disaggregation-bootstrap-port", "19898", "--nccl-port", str(port + 500)]
    settings = {k: v for k, v in env.items() if k.startswith(("UCX_", "SGLANG_", "CUDA_VISIBLE"))}
    (out / f"{role}-cmd.json").write_text(json.dumps({"argv": cmd, "env": settings}, indent=2))
    with (out / f"{role}.log").open("w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_for(lambda: healthy(ip, port), proc)
            (out / f"{role}.ready").touch()
            if prefill:
                wait_for((out / "decode.ready").is_file, proc)
                invocation = [sys.executable, str(Path(harness) / "client.py"), "--plan", str(Path(harness) / "plan.json"),
                              "--prefill", ip_a, "--decode", ip_b, "--out", str(out),
                              "--rates", "4", "12", "--seed", (Path(root) / "seed.txt").read_text().strip(), "--limit", "96"]
                (out / "client-cmd.json").write_text(json.dumps(invocation))
                with (out / "client.log").open("w") as client_log:
                    result = subprocess.run(invocation, stdout=client_log, stderr=subprocess.STDOUT, timeout=720)
                (out / "client-exit.txt").write_text(str(result.returncode) + "\n")
                result.check_returncode()
                (out / "traffic.done").touch()
            else:
                wait_for((out / "traffic.done").is_file, proc, timeout=750)
        finally:
            terminate_own_server(proc)
    (out / f"{role}.done").touch()
    wait_for((out / ("decode.done" if prefill else "prefill.done")).is_file, timeout=90)


if __name__ == "__main__":
    main()
