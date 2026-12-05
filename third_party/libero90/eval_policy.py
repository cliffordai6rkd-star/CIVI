"""Evaluate a LIBERO-FT policy selected by a YAML config."""

import argparse
import base64
from contextlib import contextmanager
from datetime import datetime
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import yaml


CHECKOUT = Path(__file__).resolve().parent
PROJECT_ROOT = CHECKOUT.parents[1]
POLICIES = ("dp_t", "dp_force", "civi_teacher", "civi_student")
CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
DEFAULT_IMAGE_CODEC = "jpeg"
SIMULATION_RESET_PROTOCOL = "libero_fixture_reset_envseed_per_state_v2"


def project_path(value):
    return (PROJECT_ROOT / Path(value).expanduser()).resolve()


def dataset_file(task, dataset_root):
    from libero.force.hdf5_to_task import LIBERO_FT_TASK_FILES

    path = Path(task)
    if path.suffix in (".hdf5", ".h5"):
        direct = project_path(path)
        if direct.is_file():
            return direct
        filename = str(path)
    else:
        filename = LIBERO_FT_TASK_FILES.get(task, f"{task}_demo_wrench.hdf5")
    for directory in (dataset_root / "libero_90", dataset_root):
        candidate = directory / filename
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"No dataset for {task!r} under {dataset_root} (expected {filename})")


@contextmanager
def policy_server(config, checkpoint, output):
    port_file = output / "policy_port"
    command = [
        # Resolving a venv's Python symlink would select its base environment.
        str((PROJECT_ROOT / Path(config["policy_python"]).expanduser()).absolute()),
        "-u", str(CHECKOUT / "policy_eval_server.py"),
        "--policy", config["policy"], "--checkpoint-path", str(checkpoint),
        "--device", config.get("device", "cuda:0"), "--port-file", str(port_file),
        "--image-preprocessing", config.get("image_preprocessing", "none"),
    ]
    if config["policy"] not in ("civi_teacher", "civi_student"):
        for key in ("baseline_code_path", "dino_path"):
            if config.get(key):
                path = project_path(config[key])
                if not path.exists():
                    raise FileNotFoundError(f"{key} does not exist: {path}")
                command.extend(["--" + key.replace("_", "-"), str(path)])
    if config["policy"] == "civi_teacher" and config.get("dino_path"):
        command.extend(["--dino-path", str(project_path(config["dino_path"]))])
    if config["policy"] == "civi_student":
        command.extend(["--renderer-checkpoint", str(project_path(config["renderer_checkpoint"]))])
        command.extend(["--teacher-checkpoint", str(project_path(config["teacher_checkpoint"]))])
        command.extend(["--execution-steps", str(config.get("execution_steps", 1))])
        command.append("--clip-sample" if config.get("clip_sample", False) else "--no-clip-sample")
        command.append("--cuda-graphs" if config.get("cuda_graphs", False) else "--no-cuda-graphs")
        if config.get("dino_path"):
            command.extend(["--dino-path", str(project_path(config["dino_path"]))])
        filter_config = config.get("wrench_filter", {})
        command.extend(["--wrench-filter-cutoff-hz", str(filter_config.get("cutoff_hz", 8.0))])
        command.extend(["--wrench-filter-sample-hz", str(filter_config.get("sample_hz", 20.0))])
    with (output / "policy.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT)
        try:
            deadline = time.monotonic() + 120
            while not port_file.is_file():
                if process.poll() is not None:
                    raise RuntimeError(f"Policy exited with code {process.returncode}; see {log.name}")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Policy startup timed out; see {log.name}")
                time.sleep(0.1)
            yield f"http://127.0.0.1:{int(port_file.read_text())}"
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def predict_action(url, obs, *, use_wrench, episode_seed=None, image_codec=DEFAULT_IMAGE_CODEC):
    import numpy as np

    if image_codec == "jpeg":
        from robokit.connects.protocols import StepRequestFromEvaluator

        video = StepRequestFromEvaluator.video_np_to_base64(np.stack([obs[name] for name in CAMERAS]))
    else:
        from PIL import Image

        frames = []
        for name in CAMERAS:
            with io.BytesIO() as buffer:
                Image.fromarray(obs[name]).save(buffer, format="PNG", compress_level=1)
                frames.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
        video = [frames]
    state = {}
    if use_wrench:
        state["wrench"] = np.asarray(obs["wrench_ee"], dtype=np.float32).tolist()
    if episode_seed is not None:
        state["episode_seed"] = episode_seed
    payload = json.dumps({"gt_video": video, "fdp_state": state}).encode("utf-8")
    request = Request(url + "/step", data=payload, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
            actions = np.asarray(result["action"], dtype=np.float32)
        if episode_seed is not None and "policy_seed" in result and result["policy_seed"] != episode_seed:
            raise ValueError("Policy did not apply the requested episode_seed")
    except HTTPError as error:
        detail = error.read(2000).decode("utf-8", errors="replace")
        raise RuntimeError(f"Policy inference failed (HTTP {error.code}): {detail}") from error
    if actions.shape != (1, 1, 7) or not np.isfinite(actions).all():
        raise ValueError(f"Invalid OSC policy response with shape {actions.shape}")
    return actions[0, 0]


def evaluation_state_ids(config):
    count = config.get("num_initial_states", 50)
    ids = config.get("initial_state_ids", list(range(count)))
    if (not isinstance(ids, list) or len(ids) != count
            or any(type(index) is not int or index < 0 for index in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("initial_state_ids must contain num_initial_states distinct nonnegative integers")
    return ids


def evaluation_env_seed(config, state_id):
    """Pair each benchmark state with its own reproducible fixture placement.

    MuJoCo's flattened state omits static fixture transforms. Resetting every
    episode with one seed freezes cabinets and caddies across the entire suite.
    Use the actual state ID so sharding and policy-noise repeats keep the same
    scene, while different states receive different reset samples.
    """
    base = config.get("env_seed", config.get("start_seed", 130000))
    return (base + state_id) % (2**32)


def load_resume_rows(config):
    """Reuse completed episodes while restarting the next episode from reset."""
    if not config.get("resume_from"):
        return []
    directory = project_path(config["resume_from"])
    previous = yaml.safe_load((directory / "config.yaml").read_text())
    if previous.get("simulation_reset_protocol") != SIMULATION_RESET_PROTOCOL:
        raise ValueError("resume_from uses the old simulation reset protocol; start a new run")
    # Graph replay changes execution overhead, not the policy or RNG sequence.
    execution_keys = {"resume_from", "output_dir", "cuda_graphs"}
    comparable = lambda cfg: {k: v for k, v in cfg.items() if k not in execution_keys}
    if comparable(previous) != comparable(config):
        raise ValueError("resume_from must use the same policy, inputs, seeds, and evaluation settings")
    rows = [json.loads(line) for line in (directory / "rollouts.jsonl").read_text().splitlines() if line]
    count, repeats = config.get("num_initial_states", 50), config.get("seeds_per_state", 1)
    state_ids = evaluation_state_ids(config)
    start = config.get("start_seed", 130000)
    if len(rows) > count * repeats:
        raise ValueError("resume_from contains too many trials")
    for position, row in enumerate(rows):
        repeat, index = divmod(position, count)
        expected = (repeat, state_ids[index], start + repeat,
                    evaluation_env_seed(config, state_ids[index]))
        actual = tuple(row[k] for k in ("repeat", "initial_state_id", "seed", "env_seed"))
        if actual != expected:
            raise ValueError("resume_from trials must be a complete, ordered prefix without duplicates")
    return rows


def evaluate(config, checkpoint, hdf5, output, url):
    import h5py
    import numpy as np
    from libero.force.force_benchmark import SingleForceEnv

    source = config.get("initial_state_source", "benchmark")
    count = config.get("num_initial_states", 50)
    state_ids = evaluation_state_ids(config)
    repeats = config.get("seeds_per_state", 1)
    start_seed = config.get("start_seed", 130000)
    env_seed = config.get("env_seed", start_seed)
    max_steps = config.get("max_steps", 400)
    settle_steps = config.get("settle_steps", 5)
    image_codec = config.get("image_codec", DEFAULT_IMAGE_CODEC)
    env = SingleForceEnv(
        hdf5_read_path=str(hdf5), libero_code_root=str(CHECKOUT),
        camera_hw=(128, 128), env_seed=env_seed, control_mode="osc",
    )
    try:
        if source == "benchmark":
            available = len(env._load_benchmark_init_states())
        else:
            with h5py.File(hdf5, "r") as handle:
                data = handle["data"]
                demos = sorted((name for name in data if name.startswith("demo_")),
                               key=lambda name: int(name.split("_", 1)[1]))
                initial_states = [
                    (data[name]["states"][0], data[name].attrs.get("model_file", data.attrs.get("model_file")))
                    for name in demos
                ]
            available = len(initial_states)
        if max(state_ids) >= available:
            raise ValueError(f"Requested state {max(state_ids)} but {source} provides {available} states")

        controller = env.env.env.robots[0].controller.name
        if controller != "OSC_POSE":
            raise RuntimeError(f"Expected OSC_POSE, got {controller}")
        protocol = {
            "task": env.task_name,
            "suite": env.task_suite_name,
            "task_id": env.task_id,
            "dataset_path": str(hdf5),
            "policy": config["policy"],
            "checkpoint_path": str(checkpoint),
            "controller": controller,
            "control_hz": 1 / env.control_timestep,
            "initial_state_source": source,
            "simulation_reset_protocol": SIMULATION_RESET_PROTOCOL,
            "num_initial_states": count,
            "initial_state_ids": state_ids,
            "seeds_per_state": repeats,
            "start_seed": start_seed,
            "policy_seeds": list(range(start_seed, start_seed + repeats)),
            "env_seed": env_seed,
            "env_seed_mode": "base_plus_initial_state_id",
            "env_seeds": [evaluation_env_seed(config, index) for index in state_ids],
            "max_steps": max_steps,
            "settle_steps": settle_steps if source == "benchmark" else 0,
            "image_codec": image_codec,
            "image_preprocessing": config.get("image_preprocessing", "none"),
            "ddim_clip_sample": False,
            "actions_per_prediction": int(config.get("execution_steps", 1)),
        }
        if config["policy"] in ("civi_teacher", "civi_student"):
            protocol.update(json.loads((output / "policy_port.json").read_text()))
        print(json.dumps(protocol, ensure_ascii=False), flush=True)
        use_wrench = config["policy"] != "dp_t"
        rows = load_resume_rows(config)
        resumed = len(rows)
        successes = sum(item["success"] for item in rows)
        if config.get("resume_from"):
            protocol.update(resumed_from=str(project_path(config["resume_from"])), resumed_trials=resumed)
            print(f"[resume] preserving {resumed} completed trials", flush=True)
        with (output / "rollouts.jsonl").open("w", buffering=1) as log:
            for row in rows:
                print(json.dumps(row), file=log)
            for repeat in range(repeats):
                policy_seed = start_seed + repeat
                for position, index in enumerate(state_ids):
                    if repeat * count + position < resumed:
                        continue
                    trial_env_seed = evaluation_env_seed(config, index)
                    np.random.seed(trial_env_seed)
                    if source == "benchmark":
                        env.reset_to_benchmark_init(index, settle_steps=settle_steps, env_seed=trial_env_seed)
                        obs = env.regenerate_obs_from_current_state()
                    else:
                        recorded_state, model_file = initial_states[index]
                        obs = env.reset_to_dataset_init(recorded_state, model_file, env_seed=trial_env_seed)
                    for step in range(max_steps):
                        action = predict_action(
                            url, obs, use_wrench=use_wrench,
                            episode_seed=policy_seed if step == 0 else None,
                            image_codec=image_codec,
                        )
                        obs, _, done, info = env.step(action)
                        if info["success"] or done:
                            break
                    row = {
                        "initial_state_id": index, "repeat": repeat,
                        "seed": policy_seed, "env_seed": trial_env_seed,
                        "steps": step + 1, "success": bool(info["success"]),
                    }
                    if source == "dataset":
                        row["demo"] = demos[index]
                    rows.append(row)
                    print(json.dumps(row), file=log)
                    successes = sum(item["success"] for item in rows)
                    print(f"[{len(rows)}/{count * repeats}] state={index} seed={policy_seed} env_seed={trial_env_seed} "
                          f"success={int(row['success'])} steps={step + 1} "
                          f"running_success_rate={successes / len(rows):.1%}", flush=True)
        result = {
            "protocol": protocol, "success_count": successes, "rollout_count": len(rows),
            "success_rate": successes / len(rows), "rollouts": rows,
        }
        result["per_seed"] = [
            {"seed": seed,
             "success_count": sum(row["success"] for row in rows if row["seed"] == seed),
             "rollout_count": count,
             "success_rate": sum(row["success"] for row in rows if row["seed"] == seed) / count}
            for seed in range(start_seed, start_seed + repeats)
        ]
        result["mean_seed_success_rate"] = sum(row["success_rate"] for row in result["per_seed"]) / repeats
        (output / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(f"[result] {config['policy']}: {successes}/{len(rows)} = {result['success_rate']:.1%}", flush=True)
    finally:
        env.close_env()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if not isinstance(config, dict):
        parser.error("Config must be a YAML mapping")
    if config.get("simulation_reset_protocol", SIMULATION_RESET_PROTOCOL) != SIMULATION_RESET_PROTOCOL:
        parser.error("Config uses a different simulation reset protocol")
    # Stamp the submitted config before comparing it to a resumed run. Old
    # rollouts cannot be combined with rollouts after the fixture reset fix.
    config["simulation_reset_protocol"] = SIMULATION_RESET_PROTOCOL
    for name in ("task", "policy", "checkpoint_path", "dataset_root", "policy_python"):
        if not isinstance(config.get(name), str) or not config[name].strip():
            parser.error(f"Set {name} to a nonempty string")
    if config["policy"] not in POLICIES:
        parser.error("policy must be one of " + ", ".join(POLICIES))
    if config.get("initial_state_source", "benchmark") not in ("benchmark", "dataset"):
        parser.error("initial_state_source must be benchmark or dataset")
    if config.get("image_codec", DEFAULT_IMAGE_CODEC) not in ("jpeg", "png"):
        parser.error("image_codec must be jpeg or png")
    image_preprocessing = config.get("image_preprocessing", "none")
    if image_preprocessing not in ("none", "lerobot_av1"):
        parser.error("image_preprocessing must be none or lerobot_av1")
    if image_preprocessing == "lerobot_av1" and config.get("image_codec", DEFAULT_IMAGE_CODEC) != "png":
        parser.error("lerobot_av1 requires image_codec: png to receive the original renderer RGB")
    for name, default in (("num_initial_states", 50), ("seeds_per_state", 1), ("max_steps", 400),
                          ("settle_steps", 5), ("start_seed", 130000)):
        value = config.get(name, default)
        if type(value) is not int or value < 1:
            parser.error(f"{name} must be a positive integer")
    env_seed = config.get("env_seed", config.get("start_seed", 130000))
    if type(env_seed) is not int or not 0 <= env_seed < 2**32:
        parser.error("env_seed must be a 32-bit unsigned integer")
    checkpoint = project_path(config["checkpoint_path"])
    if not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")
    if config["policy"] == "civi_student":
        for name in ("renderer_checkpoint", "teacher_checkpoint"):
            if not isinstance(config.get(name), str) or not config[name].strip():
                parser.error(f"civi_student requires {name}")
            path = project_path(config[name])
            if not path.exists():
                parser.error(f"civi_student path does not exist: {path}")
        execution_steps = config.get("execution_steps", 1)
        if type(execution_steps) is not int or not 1 <= execution_steps <= 8:
            parser.error("execution_steps must be an integer in [1, 8]")
        if type(config.get("clip_sample", False)) is not bool:
            parser.error("clip_sample must be a boolean")
        if type(config.get("cuda_graphs", False)) is not bool:
            parser.error("cuda_graphs must be a boolean")
        filter_config = config.get("wrench_filter", {})
        if not isinstance(filter_config, dict) or filter_config.get("enabled", True) is not True:
            parser.error("civi_student requires an enabled wrench_filter mapping")
        for name in ("cutoff_hz", "sample_hz"):
            value = filter_config.get(name, 8.0 if name == "cutoff_hz" else 20.0)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                parser.error(f"wrench_filter.{name} must be positive")
    # Reject incompatible source results before starting the policy process.
    evaluation_state_ids(config)
    load_resume_rows(config)
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(CHECKOUT / ".libero"))
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
    sys.path.insert(0, str(PROJECT_ROOT))
    inherited_path = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(PROJECT_ROOT), inherited_path)))
    hdf5 = dataset_file(config["task"], project_path(config["dataset_root"]))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = project_path(config.get("output_dir", "model_output/libero90_eval"))
    output = output / hdf5.stem / config["policy"] / timestamp
    output.mkdir(parents=True)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"[output] {output}", flush=True)
    with policy_server(config, checkpoint, output) as url:
        evaluate(config, checkpoint, hdf5, output, url)


if __name__ == "__main__":
    main()
