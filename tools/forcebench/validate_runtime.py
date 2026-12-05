"""Record a bounded real-GPU and WebSocket check, never a benchmark score."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "third_party/forcebench"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    assets = os.environ["FORCEBENCH_ASSET_DIR"]
    report = {
        "scope": "environment_and_transport_smoke_only", "learned_policy": False,
        "benchmark_success_rate": None, "passed": False,
        "time": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "source_revision": subprocess.check_output(["git", "-C", str(BENCH), "rev-parse", "HEAD"], text=True).strip(),
        "source_diff": subprocess.check_output(["git", "-C", str(BENCH), "diff", "HEAD"], text=True),
        "python": sys.version, "python_executable": sys.executable,
        "packages": {name: importlib.metadata.version(name) for name in
                     ("isaaclab", "isaacsim", "torch", "numpy", "websockets")},
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True).strip(),
        "assets": assets,
        "paper_protocol_sha256": hashlib.sha256((BENCH / "configs/paper_protocol.json").read_bytes()).hexdigest(),
        "commands": [],
    }

    def run(command, log):
        report["commands"].append(command)
        with (out / log).open("w") as stream:
            subprocess.run(command, check=True, cwd=BENCH, stdout=stream, stderr=subprocess.STDOUT, timeout=1200)

    try:
        run([sys.executable, str(BENCH / "tools/validate_simulation.py"), "--python", sys.executable,
             "--assets", assets, "--output", str(out / "gpu-hold"), "--tasks", "weight_sort",
             "--steps", str(args.steps), "--device", args.device,
             "--single-env-check", "--timeout", "540"], "gpu-hold.log")
        report["gpu_hold"] = json.loads((out / "gpu-hold/report.json").read_text())
        assert report["gpu_hold"]["passed"]

        with (out / "ws-server.log").open("w") as log:
            port_file = out / "ws-port"
            server = subprocess.Popen([sys.executable, str(ROOT / "tools/forcebench/hold_server.py"),
                                       "--port-file", str(port_file), "--chunk", "5"], stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 30
                while not port_file.exists():
                    if server.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("hold server did not become ready; see ws-server.log")
                    time.sleep(.1)
                run([sys.executable, str(BENCH / "scripts/evaluation/inference_forcebench_vectorized.py"),
                     "--task", "weight_sort", "--seed_start", "300", "--num_envs", "2", "--env_spacing", "6",
                     "--policy_host", "127.0.0.1", "--policy_port", port_file.read_text().strip(),
                     "--policy_adapter", "openpi_ws", "--execute_chunk", "5", "--max_steps", str(args.steps),
                     "--save_images", "--save_rollouts", "--output_dir", str(out / "ws-hold"),
                     "--headless", "--enable_cameras", "--device", args.device], "ws-evaluator.log")
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
        import numpy as np
        for seed in (300, 301):
            directory = out / "ws-hold" / f"seed_{seed:03d}"
            summary = json.loads((directory / "summary.json").read_text())
            assert summary["seed"] == seed and summary["steps"] == args.steps
            assert summary["policy_adapter"] == "openpi_ws" and summary["execute_chunk"] == 5
            with np.load(directory / "rollout.npz") as data:
                for name, width in (("states", 7), ("actions", 7), ("eef_wrenches", 6)):
                    assert data[name].shape == (args.steps, width) and np.isfinite(data[name]).all()
                assert np.allclose(data["states"][::5], data["actions"][::5], atol=1e-5)
                assert len(data["inference_latencies_s"]) == (args.steps + 4) // 5
        report["websocket_hold_passed"] = True
        report["passed"] = True
    finally:
        (out / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": report["passed"], "report": str(out / "validation.json"), "benchmark_score": None}))


if __name__ == "__main__":
    main()
