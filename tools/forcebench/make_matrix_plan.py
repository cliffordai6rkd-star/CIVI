"""Freeze the user-selected, paired Weight Sort evaluation protocol."""
import argparse
import json
from pathlib import Path
import numpy as np


def make_plan():
    scenes = list(range(300, 500))
    validation = sorted(np.random.default_rng(61).choice(200, 20, replace=False).tolist())
    return dict(task='weight_sort', version=5, excluded_methods=['LIBERO-FT DP-T', 'ResNet18 DP-Force'],
        dataset_revision='f71f06cde9d0337fce67321ea1ec5c8f90097314', selection_seed=None,
        scene_seeds=scenes, policy_seeds=[42], rollouts_per_method=200,
        results_directory='evaluations_scenes300_499_seed42_chunk8_pi050_original_release',
        evaluation_scope='Official held-out environment seeds 300-499; disjoint from training/validation scenes 0-199',
        selected_validation_episode_ids=sorted(set(scenes)&set(validation)),
        training_split=dict(training_episode_ids=sorted(set(range(200))-set(validation)),
                            validation_episode_ids=validation, seed=61),
        methods={
            'imagenet_dp_t':dict(label='ImageNet ViT-B/16 DP-T',training_gpu='4090-0',gpu='4090-2',checkpoint='methods/imagenet_dp_t/best.pt',complete='methods/imagenet_dp_t/complete.json'),
            'dino_dp':dict(label='DP DINO',gpu='4090-1',checkpoint='methods/dino_dp/best.pt',complete='methods/dino_dp/complete.json'),
            'imagenet_dp_force':dict(label='ImageNet ViT-B/16 DP-Force',gpu='4090-3',checkpoint='methods/imagenet_dp_force/best.pt',complete='methods/imagenet_dp_force/complete.json'),
            'teacher':dict(label='Contact-aware DP teacher',training_gpu='5090-0',gpu='4090-1',checkpoint='distill_benchmark_20261202/teacher.pt',complete='distill_benchmark_20261202/teacher.pt'),
            'civi_dp_dino':dict(label='civi-DP DINO',gpu='4090-3',checkpoint='methods/civi_dp_dino/dp/best.pt',complete='methods/civi_dp_dino/dp/complete.json'),
            'civi_dp_imagenet':dict(label='civi-DP ImageNet ViT-B/16',training_gpu='5090-0',gpu='4090-2',checkpoint='student_teacher_b128/dp/best.pt',complete='student_teacher_b128/dp/complete.json'),
            'pi0':dict(label='pi0',training_gpu='4090-0/1/2/3 (completed)',gpu='4090-0',checkpoint='pi0/weights/forcebench_weight_sort/pi0/20000',complete='pi0/complete.json'),
            'civi_pi0':dict(label='civi-pi0',training_gpu='4090-0/1',gpu='4090-0',checkpoint='civi_pi0/weights/forcebench_weight_sort/civi_pi0/20000',complete='civi_pi0/complete.json')},
        queues={
            '5090-0':['full256 renderer distillation (continues independently)'],
            '4090-0':['pi0 evaluation','civi_pi0 evaluation'],
            '4090-1':['dino_dp evaluation','teacher evaluation'],
            '4090-2':['imagenet_dp_t evaluation','civi_dp_imagenet evaluation'],
            '4090-3':['imagenet_dp_force evaluation','civi_dp_dino evaluation']},
        evaluation_queues={'0':['pi0','civi_pi0'], '1':['dino_dp','teacher'],
                           '2':['imagenet_dp_t','civi_dp_imagenet'],
                           '3':['imagenet_dp_force','civi_dp_dino']},
        resource_rule='One task per physical GPU; policy server and simulator are components of the same evaluation task',
        evaluation=dict(physics_hz=60,control_hz=15,max_steps=1500,final_settle_frames=8,
                        final_settle_gripper='upstream_measured_state',gripper_hold_mode='measured_state',gripper_ema_alpha=1.0,
                        num_envs=1,dp_ddim_steps=8,dp_execution_steps=8,pi0_sampling_steps=10,pi0_execution_steps=50,
                        transport_execution_steps=1,image_preprocessing='lerobot_av1',
                        success_below_60='diagnostic trigger, not permission to change seeds or success criteria'))


def make_baseline_plan():
    plan = make_plan()
    selected = ('imagenet_dp_t', 'dino_dp', 'imagenet_dp_force', 'teacher', 'pi0')
    plan.update(version=6, methods={key: plan['methods'][key] for key in selected},
                results_directory='evaluations_baselines_20261205_s300_499_seed42_pi027500',
                evaluation_queues={'0': ['pi0'], '1': ['dino_dp', 'teacher'],
                                   '2': ['imagenet_dp_t'], '3': ['imagenet_dp_force']},
                local_student_queue=['new full256 rendered RGB', 'civi-DP ImageNet ViT-B/16', 'civi-DP DINO'],
                controller_revision='quintic_retarget_preserve_admissible_initial_derivatives_v1')
    plan['methods']['pi0'].update(
        training_directory='pi0_lora_b32_27500', checkpoint_step=27500,
        checkpoint='pi0_lora_b32_27500/weights/forcebench_weight_sort/pi0_lora_b32_27500/27500',
        complete='pi0_lora_b32_27500/complete.json')
    plan['queues'] = {'5090-0': plan['local_student_queue'],
                      **{'4090-'+gpu: [name+' evaluation' for name in queue]
                         for gpu, queue in plan['evaluation_queues'].items()}}
    return plan


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--baselines', action='store_true', help='Five trained baselines and latest 27500-step pi0')
    a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    plan=make_baseline_plan() if a.baselines else make_plan()
    if a.output.exists() and json.loads(a.output.read_text())!=plan:
        raise ValueError('Refusing to overwrite a different fixed evaluation plan')
    a.output.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps({'scene_seeds':plan['scene_seeds'],'policy_seeds':plan['policy_seeds']}))
