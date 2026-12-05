"""Pairing, pi0 absolute actions, five-step replanning and sensor continuity."""
import numpy as np
import pytest
from tools.forcebench.make_matrix_plan import make_plan
from tools.forcebench.evaluate_matrix import scene_batches
from tools.forcebench.pi0_matrix_server import Pi0Session, absolute_actions


def test_paired_dataset_protocol_and_exclusive_gpu_queues():
    p=make_plan()
    assert p==make_plan()
    assert p['scene_seeds']==list(range(300,500))
    assert p['policy_seeds']==[42]
    assert p['rollouts_per_method']==len(p['scene_seeds'])*len(p['policy_seeds'])==200
    assert len(p['methods'])==8 and len(p['queues'])==5
    train,val=p['training_split']['training_episode_ids'],p['training_split']['validation_episode_ids']
    assert len(train)==180 and len(val)==20 and not set(train)&set(val)
    assert not set(p['scene_seeds']) & (set(train) | set(val))
    assert p['selected_validation_episode_ids']==[]
    queued=[method for queue in p['evaluation_queues'].values() for method in queue]
    assert len(queued)==len(set(queued))==8 and set(queued)==set(p['methods'])
    for gpu,queue in p['evaluation_queues'].items():
        assert all(p['methods'][name]['gpu']=='4090-'+gpu for name in queue)
    assert p['evaluation']['num_envs']==1
    assert p['evaluation']['gripper_hold_mode']=='measured_state'
    assert p['evaluation']['dp_execution_steps']==8
    assert p['evaluation']['pi0_execution_steps']==50


def test_new_baseline_scope_pins_latest_pi0_and_keeps_paired_scenes():
    from tools.forcebench.make_matrix_plan import make_baseline_plan
    p = make_baseline_plan()
    assert set(p['methods']) == {'imagenet_dp_t', 'dino_dp', 'imagenet_dp_force', 'teacher', 'pi0'}
    assert p['scene_seeds'] == list(range(300, 500)) and p['policy_seeds'] == [42]
    assert p['methods']['pi0']['checkpoint_step'] == 27500
    assert p['methods']['pi0']['checkpoint'].endswith('/27500')
    queued = [name for queue in p['evaluation_queues'].values() for name in queue]
    assert len(queued) == len(set(queued)) == 5
    assert set(queued) == set(p['methods'])
    for gpu, queue in p['evaluation_queues'].items():
        assert all(p['methods'][name]['gpu'] == '4090-'+gpu for name in queue)


def test_monitor_reports_stopped_queues_and_handles_baseline_only_scope():
    from tools.forcebench.monitor_retest import evaluation_state, comparisons
    methods = {'pi0': {'complete': False}, 'dino_dp': {'complete': False}, 'teacher': {'complete': False}}
    assert evaluation_state(methods, {'0': {'state': 'inactive'}}) == 'paused'
    assert evaluation_state(methods, {'0': {'state': 'failed'}}) == 'stopped_with_failures'
    assert evaluation_state(methods, {'0': {'state': 'active'}}) == 'evaluating'
    assert comparisons(methods) == {'teacher_vs_dino': {'state': 'waiting_for_both_complete_200'}}


@pytest.mark.parametrize('num_envs',[1,2])
def test_full_evaluation_visits_every_scene_once(num_envs):
    batches=list(scene_batches(make_plan()['scene_seeds'],num_envs))
    assert [scene for _,scenes in batches for scene in scenes]==list(range(300,500))
    assert batches[-1][1][-1]==499
    # Also cover an incomplete final batch when resuming a subset.
    assert list(scene_batches([4,14,19],2))==[(0,[4,14]),(2,[19])]


def test_progress_uses_new_protocol_directory_and_denominator(tmp_path,monkeypatch,capsys):
    import json
    import sys
    from tools.forcebench import matrix_status
    plan=make_plan();root=tmp_path/'experiments_8';root.mkdir()
    (root/'plan.json').write_text(json.dumps(plan))
    for directory,count,wins in [('evaluations',100,11),(plan['results_directory'],2,1)]:
        path=root/directory/'teacher';path.mkdir(parents=True)
        (path/'partial_results.json').write_text(json.dumps(dict(completed_episodes=count,success_count=wins)))
    monkeypatch.setattr(sys,'argv',['matrix_status.py','--run',str(tmp_path)])
    matrix_status.main()
    output=capsys.readouterr().out
    assert '1/2（50.0%）；已测 2/200' in output
    assert '11/100' not in output


def test_monitor_rejects_old_scenes_and_incomplete_final_results(tmp_path):
    import json
    from tools.forcebench.monitor_retest import result_record
    def save(scenes):
        rows=[dict(scene_seed=seed,policy_seed=42,success=True) for seed in scenes]
        (tmp_path/'results.json').write_text(json.dumps(dict(
            protocol={'plan':make_plan()},rollouts=rows,
            completed_episodes=len(rows),success_count=len(rows))))
    save(range(300,500))
    record=result_record(tmp_path)
    assert record['complete'] and record['completed']==200 and record['successes']==200
    save(range(200))
    with pytest.raises(ValueError,match='Unexpected scene'):
        result_record(tmp_path)
    save(range(300,499))
    with pytest.raises(ValueError,match='Incomplete final'):
        result_record(tmp_path)


class Policy:
    def __init__(self):self.calls=0
    def infer(self, obs):
        self.calls+=1
        result=np.tile([.7,0.,.15,np.pi,0.,np.pi/2,-1.],(50,1)).astype(np.float32)
        result[:,0]+=self._rng/1e6
        self._rng+=1
        return {'actions':result}


def request(step,rollout='one'):
    return dict(step=step,rollout_id=rollout,observation={'state':np.zeros(7)})


def test_pi0_five_step_actions_keep_every_sensor_tick_and_rng_per_session():
    processed=[]
    def processor(req):
        processed.append((req['step'],req['render_images']))
        return {'images':{'main':np.zeros((224,224,3),np.uint8),'wrist':np.zeros((224,224,3),np.uint8)}}
    policy=Policy()
    one=Pi0Session(policy,processor,int,42)
    first=one.infer(request(0))['actions']
    assert first[0,3]>3 and first[0,6]==-1
    for step in range(1,6):one.infer(request(step))
    assert policy.calls==2
    assert processed==[(0,True),(1,False),(2,False),(3,False),(4,False),(5,True)]
    two=Pi0Session(policy,processor,int,42)
    np.testing.assert_array_equal(first,two.infer(request(0,'two'))['actions'])
    np.testing.assert_array_equal(first,one.infer(request(0))['actions'])
    with pytest.raises(ValueError,match='consecutive'):one.infer(request(3))
    invalid=np.zeros((50,7),np.float32);invalid[2,1]=np.nan
    with pytest.raises(ValueError):absolute_actions(invalid)


def test_pi0_full_fifty_action_execution_preserves_sensor_ticks_and_episode_reset():
    processed=[]
    def processor(req):
        processed.append((req['step'],req['render_images']))
        return {'images':{'main':np.zeros((224,224,3),np.uint8),'wrist':np.zeros((224,224,3),np.uint8)}}
    policy=Policy()
    session=Pi0Session(policy,processor,int,42,replan=50)
    first=session.infer(request(0))['actions']
    for step in range(1,50):session.infer(request(step))
    assert policy.calls==1
    session.infer(request(50))
    assert policy.calls==2
    assert [step for step,render in processed if render]==[0,50]
    assert len(processed)==51
    np.testing.assert_array_equal(first,session.infer(request(0))['actions'])


def test_pi0_binary_gripper_preserves_pose_chunk_order_and_reset():
    class IntermediateGripperPolicy(Policy):
        def infer(self, obs):
            result = super().infer(obs)
            result['actions'][:, 6] = np.resize([.8, -.4, 0., -.001, .001], 50)
            return result

    def processor(req):
        return {'images': {'main': np.zeros((2, 2, 3), np.uint8),
                           'wrist': np.zeros((2, 2, 3), np.uint8)}}

    policies = [IntermediateGripperPolicy(), IntermediateGripperPolicy()]
    continuous = Pi0Session(policies[0], processor, int, 42, replan=50)
    binary = Pi0Session(policies[1], processor, int, 42, replan=50, binary_gripper=True)
    first = None
    for step in range(50):
        a = continuous.infer(request(step))['actions']
        b = binary.infer(request(step))['actions']
        np.testing.assert_array_equal(a[:, :6], b[:, :6])
        assert b[0, 6] == [1, -1, 1, -1, 1][step % 5]
        if step == 0:
            first = b.copy()
    assert [p.calls for p in policies] == [1, 1]
    np.testing.assert_array_equal(first, binary.infer(request(0, 'new'))['actions'])
