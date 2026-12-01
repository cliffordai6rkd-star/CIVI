"""Noncontiguous benchmark IDs must survive evaluation resume unchanged."""
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

spec = importlib.util.spec_from_file_location(
    "selected_state_evaluator", Path(__file__).resolve().parents[1] / "third_party/libero90/eval_policy.py")
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


def test_noncontiguous_state_resume_across_seeds(tmp_path):
    config = dict(num_initial_states=2, initial_state_ids=[3, 49], seeds_per_state=3,
                  start_seed=130000, env_seed=130000,
                  simulation_reset_protocol=evaluator.SIMULATION_RESET_PROTOCOL)
    rows = [dict(repeat=repeat, initial_state_id=index, seed=130000 + repeat, env_seed=130000)
            for repeat, index in [(0, 3), (0, 49), (1, 3)]]
    (tmp_path / 'config.yaml').write_text(yaml.safe_dump(config))
    (tmp_path / 'rollouts.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    assert evaluator.load_resume_rows(dict(config, resume_from=str(tmp_path))) == rows
    rows[-1]['initial_state_id'] = 0
    (tmp_path / 'rollouts.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError, match='ordered prefix'):
        evaluator.load_resume_rows(dict(config, resume_from=str(tmp_path)))


@pytest.mark.parametrize('ids', [[3, 3], [3], [3, -1], [3, True]])
def test_reject_invalid_state_selection(ids):
    with pytest.raises(ValueError, match='distinct nonnegative'):
        evaluator.evaluation_state_ids(dict(num_initial_states=2, initial_state_ids=ids))


def test_default_state_selection_unchanged():
    assert evaluator.evaluation_state_ids(dict(num_initial_states=3)) == [0, 1, 2]
