import importlib.util
import json
from pathlib import Path

import pytest
import yaml

spec = importlib.util.spec_from_file_location(
    "libero_eval_policy", Path(__file__).resolve().parents[1] / "third_party/libero90/eval_policy.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture_run(tmp_path):
    config = dict(policy="civi_student", checkpoint_path="dp.pt", renderer_checkpoint="renderer.pt",
                  num_initial_states=2, seeds_per_state=3, start_seed=130000, env_seed=130000,
                  simulation_reset_protocol=module.SIMULATION_RESET_PROTOCOL)
    rows = [dict(repeat=i // 2, initial_state_id=i % 2, seed=130000 + i // 2,
                 env_seed=130000+i%2, steps=10, success=i % 2 == 0) for i in range(3)]
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return dict(config, resume_from=str(tmp_path), cuda_graphs=True), rows


def test_resume_preserves_completed_trials_across_seed_boundary(tmp_path):
    config, rows = fixture_run(tmp_path)
    assert module.load_resume_rows(config) == rows


def test_resume_rejects_different_policy_weights(tmp_path):
    config, _ = fixture_run(tmp_path)
    config["checkpoint_path"] = "another.pt"
    with pytest.raises(ValueError, match="same policy"):
        module.load_resume_rows(config)


def test_resume_rejects_duplicate_or_missing_trials(tmp_path):
    config, rows = fixture_run(tmp_path)
    (tmp_path / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [rows[0], rows[0]]))
    with pytest.raises(ValueError, match="ordered prefix"):
        module.load_resume_rows(config)


def test_resume_rejects_rollouts_from_before_the_fixture_reset_fix(tmp_path):
    config, _ = fixture_run(tmp_path)
    previous_config = tmp_path / "config.yaml"
    previous = yaml.safe_load(previous_config.read_text())
    previous.pop("simulation_reset_protocol")
    previous_config.write_text(yaml.safe_dump(previous))
    with pytest.raises(ValueError, match="old simulation reset protocol"):
        module.load_resume_rows(config)


def test_resume_rejects_previous_fixed_environment_seed_protocol(tmp_path):
    config, _ = fixture_run(tmp_path)
    path = tmp_path/'config.yaml'
    previous = yaml.safe_load(path.read_text())
    previous['simulation_reset_protocol'] = 'libero_fixture_reset_v1'
    path.write_text(yaml.safe_dump(previous))
    with pytest.raises(ValueError, match='old simulation reset protocol'):
        module.load_resume_rows(config)
