"""Completed local models remain evaluable during a remote training outage."""
import importlib
import json
from pathlib import Path
import subprocess
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/imagenet_baselines'))
queue=importlib.import_module('evaluate_queue')


def test_remote_outage_preserves_cached_jobs(monkeypatch):
    previous=[dict(task='k4',method='dp-t',state='trained')]
    def offline(_):
        raise subprocess.CalledProcessError(255,['ssh'])
    monkeypatch.setattr(queue,'fetch',offline)
    monkeypatch.setattr(queue,'collect_chains',lambda:pytest.fail('Should not collect after failed SSH'))
    rows,error=queue.refresh_rows(set(),previous)
    assert rows==previous and '255' in error


def test_default_mode_keeps_all_training_barrier():
    assert queue.ready_evaluations([queue.ALL[-1]],set(),{}, {})==[]


def test_ready_mode_skips_unready_completed_active_and_backoff():
    k4,k1,k10,s3=queue.TASKS
    pending=[(task,'civi-dp') for task in (k1,k10,s3)]
    complete={(k4,'teacher'),(k4,'civi-dp')}
    active={(k1,'teacher'):object()}
    retry={(k1,'dp-t'):200}
    ready=queue.ready_evaluations(pending,complete,active,retry,evaluate_ready=True,now=100)
    assert ready[:2]==[(k4,'dp-t'),(k4,'dp-force')]
    assert not set(ready).intersection(set(pending)|complete|set(active)|set(retry))
    assert len(ready)==9


def test_fixed_environment_results_do_not_count_as_current(tmp_path):
    path=tmp_path/'evaluation_complete.json'
    record=dict(rollout_count=150,success_count=144,simulation_reset_protocol='libero_fixture_reset_v1')
    path.write_text(json.dumps(record))
    assert queue.current_evaluation(tmp_path) is None
    record['simulation_reset_protocol']=queue.EVALUATION_PROTOCOL
    path.write_text(json.dumps(record))
    assert queue.current_evaluation(tmp_path)['success_count']==144
