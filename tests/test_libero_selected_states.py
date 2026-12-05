"""Noncontiguous benchmark IDs must survive evaluation resume unchanged."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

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
    rows = [dict(repeat=repeat, initial_state_id=index, seed=130000 + repeat, env_seed=130000+index)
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


def test_environment_seeds_follow_state_ids_not_shard_position_or_policy_seed():
    config = dict(env_seed=130000, start_seed=42)
    assert [evaluator.evaluation_env_seed(config,i) for i in [3,49]] == [130003,130049]
    config['start_seed'] = 130002
    assert evaluator.evaluation_env_seed(config,49) == 130049


def test_environment_seed_wraps_to_uint32():
    assert evaluator.evaluation_env_seed(dict(env_seed=2**32-1),1) == 0


def test_evaluator_applies_scene_seed_and_preserves_policy_repeats(tmp_path, monkeypatch):
    resets=[]
    seeds=[]
    class Env:
        task_name='fixture-test'
        task_suite_name='libero_90'
        task_id=1
        control_timestep=.05
        env=SimpleNamespace(env=SimpleNamespace(robots=[SimpleNamespace(controller=SimpleNamespace(name='OSC_POSE'))]))
        def __init__(self, **kwargs): pass
        def _load_benchmark_init_states(self): return list(range(50))
        def reset_to_benchmark_init(self, state, **kwargs): resets.append((state,kwargs['env_seed']))
        def regenerate_obs_from_current_state(self): return {}
        def step(self, action): return {},0,True,dict(success=True)
        def close_env(self): pass
    monkeypatch.setitem(sys.modules,'libero.force.force_benchmark',SimpleNamespace(SingleForceEnv=Env))
    def predict(*args, **kwargs):
        seeds.append(kwargs['episode_seed'])
        return [0]*7
    monkeypatch.setattr(evaluator,'predict_action',predict)
    config=dict(policy='dp_t',num_initial_states=2,initial_state_ids=[3,49],seeds_per_state=2,
                start_seed=42,env_seed=130000,max_steps=1)
    evaluator.evaluate(config,Path('policy.pt'),Path('source.hdf5'),tmp_path,'unused')
    assert resets==[(3,130003),(49,130049)]*2
    assert seeds==[42,42,43,43]
    result=json.loads((tmp_path/'results.json').read_text())
    assert [r['env_seed'] for r in result['rollouts']]==[130003,130049]*2
    assert result['protocol']['env_seeds']==[130003,130049]
