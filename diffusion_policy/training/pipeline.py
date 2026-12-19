"""Train CIVI from two-camera HDF5 recordings or a prepared LIBERO-FT cache."""
import argparse
import fcntl
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
TASKS = {
    'k4': 'k4_close_bottom_open_top',
    'k1': 'k1_open_top_put_bowl',
    'k10': 'k10_close_put_blackbowl',
    's3': 's3_pick_book_place_leftcaddy',
}
TEACHER_VERSION = '20261130_holdout45_patience20_v1'
STUDENT_VERSION = '20261130_holdout45_independent_mask_v1'
ENCODER = 'torchvision/vit_b_16/IMAGENET1K_V1'


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load_teacher(checkpoint, dino):
    import torch
    from omegaconf import open_dict
    from diffusion_policy.scripts.visualize_cross_attention_episode import load_checkpoint_payload, instantiate_policy

    payload, config = load_checkpoint_payload(checkpoint)
    with open_dict(config):
        config.policy.dino_model_name_or_path = str(dino)
    teacher = instantiate_policy(payload, config, torch.device('cuda:0'), capture_attention=False)
    return teacher.eval().requires_grad_(False)


def response_inputs(args, *, fit_projection=True):
    import torch
    from .data import prepare_cache
    from . import response

    teacher = load_teacher(args.teacher_out/'best_native.ckpt', args.dino)
    metadata = torch.load(args.data/'metadata.pt', weights_only=True)
    cache = args.student_out/'cache'
    cache.mkdir(exist_ok=True)
    data = prepare_cache(teacher, metadata, cache, args.data, args.teacher_out/'best_native.ckpt', args.raw_rgb)
    response.CHECKPOINT = args.teacher_out/'best_native.ckpt'
    if not fit_projection:
        return teacher, metadata, data, None
    latent = cache/'latent'
    latent.mkdir(exist_ok=True)
    if not (latent/'bottleneck.pt').exists():
        response.fit_bottleneck(latent, teacher, data, 32)
    bottleneck = response.ResponseBottleneck(**torch.load(latent/'bottleneck.pt', weights_only=True)).cuda().eval()
    return teacher, metadata, data, bottleneck


def train_response_head(args):
    import torch
    from .policy_models import save
    from .response_head import fit_response_head

    path = args.student_out/'response_head.pt'
    if path.is_file():
        return
    teacher, metadata, data, bottleneck = response_inputs(args)
    head, fit, _ = fit_response_head(teacher, data, bottleneck.basis)
    assert set(fit['train_episode_ids']).issubset(metadata['training_episode_ids'])
    assert set(fit['val_episode_ids']).issubset(metadata['validation_episode_ids'])
    from .policy_models import checkpoint_metadata
    save(path, dict(state={key: value.cpu() for key, value in head.state_dict().items()}, fit=fit,
                    metadata=checkpoint_metadata(metadata)))
    write_json(args.student_out/'mask_fit.json', fit)


def train_renderer(args):
    import torch
    from .distill import distill
    from diffusion_policy.model.vision.independent_response_mask import IndependentResponseMask

    rgb_clip_only = args.renderer_mode == 'rgb-clip-only'
    architecture = 'fullpatch_rgb_clip_only' if rgb_clip_only else 'fullpatch_independent_response'
    protocol_path = args.student_out/'protocol.json'
    if protocol_path.exists() and read_json(protocol_path)['architecture'] != architecture:
        raise ValueError('Renderer configuration differs from this output directory')
    if (args.student_out/'renderer/selection.json').is_file():
        return
    teacher, metadata, data, bottleneck = response_inputs(args, fit_projection=not rgb_clip_only)
    head = None
    if rgb_clip_only:
        constraints = dict(
            contact_gate=True, residual_limit=None, linear_residual_scale=0.08,
            rgb_range=[0, 1], response_mask=False, response_dimensions=256,
            pixel_loss_weight=0., absolute_context_loss_weight=0.1,
            initialization='Seeded fresh renderer with frozen teacher force encoder',
        )
    else:
        saved = torch.load(args.student_out/'response_head.pt', weights_only=True)
        head = IndependentResponseMask().cuda().eval()
        head.load_state_dict(saved['state'])
        constraints = dict(response_normalization='training-set p99',
                           train_scale_p99=saved['fit']['train_scale_p99'])
    settings = SimpleNamespace(out=args.student_out, teacher=args.teacher_out/'best_native.ckpt',
                               epochs=200, patience=15, min_delta=1e-4, min_epochs=12, batch=12, seed=61)
    from .policy_models import checkpoint_metadata
    settings.checkpoint_metadata = checkpoint_metadata(metadata)
    write_json(args.student_out/'protocol.json', dict(
        task=args.task, architecture=architecture,
        teacher=str(settings.teacher), renderer_visual_encoder='DINOv3 ViT-B/16',
        policy_visual_encoder=ENCODER, **constraints,
        training_episode_ids=metadata['training_episode_ids'],
        validation_episode_ids=metadata['validation_episode_ids'],
    ))
    distill(settings, teacher, data, bottleneck, response_mask=head, rgb_clip_only=rgb_clip_only)


def render_data(args):
    from .data import prepare_dp_data

    if (args.student_out/'rendered_ready.json').is_file():
        return
    teacher, metadata, data, _ = response_inputs(args, fit_projection=False)
    directory = args.student_out/'dp_data'
    checkpoint = args.student_out/'renderer/best.pt'
    prepare_dp_data(teacher, metadata, data, directory, checkpoint)
    write_json(directory/'policy_encoder.json', dict(policy_visual_encoder=ENCODER))
    write_json(args.student_out/'rendered_ready.json', dict(
        renderer=str(checkpoint), data=str(directory), teacher=str(args.teacher_out/'best_native.ckpt')))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'baseline', 'teacher', 'response-head', 'renderer', 'render-data', 'student', 'all'))
    parser.add_argument('--task', required=True, help='LIBERO alias or a new HDF5 task name')
    parser.add_argument('--dataset-config', type=Path, help='Explicit two-camera HDF5 mapping YAML')
    parser.add_argument('--data', type=Path, help='Cache directory for HDF5 preparation or an existing task cache')
    parser.add_argument('--teacher-out', type=Path)
    parser.add_argument('--student-out', type=Path,
                        help='Separate run directory for this renderer and student (required for rgb-clip-only)')
    parser.add_argument('--renderer-mode', choices=('independent-mask', 'rgb-clip-only'),
                        default='independent-mask',
                        help='independent-mask: constrained 32-D mode (default), '
                             'rgb-clip-only: full 256-D mode used for Weight Sort')
    parser.add_argument('--baseline-out', type=Path)
    parser.add_argument('--baseline-method', choices=('dp-t', 'dp-force', 'dino-dp'), default='dp-t')
    parser.add_argument('--student-encoder', choices=('imagenet', 'dino'), default='imagenet')
    parser.add_argument('--student-data', type=Path, help='Reuse an existing renderer RGB/metadata directory')
    parser.add_argument('--dino', type=Path, default=REPO/'model/model/dinov3-vitb16-pretrain-lvd1689m')
    parser.add_argument('--raw-rgb', type=Path, help='Override ready.json raw_rgb_source after moving hosts')
    parser.add_argument('--gpu', default='0', help='CUDA_VISIBLE_DEVICES on this host')
    parser.add_argument('--dry-run', action='store_true', help='Print arguments and paths without opening data, loading weights or starting training')
    parser.add_argument('--max-steps', type=int, default=200000)
    parser.add_argument('--validate-every', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--validation-batch-size', type=int,
                        help='Defaults to training batch; keep unchanged when resuming for comparable validation noise')
    parser.add_argument('--patience', type=int, default=20)
    args = parser.parse_args(argv)
    if args.renderer_mode == 'rgb-clip-only' and args.student_out is None:
        parser.error('Use a separate --student-out for rgb-clip-only distillation')
    if args.renderer_mode == 'rgb-clip-only' and args.stage == 'response-head':
        parser.error('rgb-clip-only has no response head to train')
    args.task = TASKS.get(args.task, args.task)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.task):
        parser.error('--task must be a directory-safe task name')
    custom = args.dataset_config is not None or args.task not in TASKS.values()
    if custom and args.data is None:
        parser.error('HDF5 tasks require an explicit, separate --data cache directory')
    outputs = REPO/'data/outputs/2026.11.30'
    default_data = outputs/'fourtask_teacher_student_holdout45/jobs'/args.task/'data'
    if args.task == TASKS['k4']:
        default_data = outputs/'k4_teacher_student_holdout45/data'
    args.data = (args.data or default_data).resolve()
    model = REPO/('outputs/hdf5' if custom else 'libero_ft_model')/args.task
    args.teacher_out = (args.teacher_out or model/'fdp/runs'/TEACHER_VERSION).resolve()
    args.student_out = (args.student_out or model/'student_full_patch/runs'/STUDENT_VERSION).resolve()
    args.baseline_out = (args.baseline_out or model/'dp-t/runs/20261201_hdf5_imagenet_v1').resolve()
    args.dino = args.dino.resolve()
    if args.dataset_config:
        args.dataset_config = args.dataset_config.resolve()
    return args


def run_stage(args):
    from .policy import main as train_policy
    if args.dataset_config:
        from .hdf5_data import prepare
        prepare(args.dataset_config, args.data, args.task, args.dino)
    elif args.stage == 'prepare':
        raise ValueError('prepare requires --dataset-config')
    settings = dict(dino=args.dino, max_steps=args.max_steps, validate_every=args.validate_every,
                    batch_size=args.batch_size, validation_batch_size=args.validation_batch_size,
                    patience=args.patience)
    if args.stage == 'prepare':
        return
    if args.stage in ('teacher', 'baseline'):
        train_policy(SimpleNamespace(out=args.teacher_out if args.stage=='teacher' else args.baseline_out,
            data=args.data, method='teacher' if args.stage=='teacher' else args.baseline_method, **settings))
    elif args.stage == 'response-head':
        train_response_head(args)
    elif args.stage == 'renderer':
        train_renderer(args)
    elif args.stage == 'render-data':
        render_data(args)
    else:
        train_policy(SimpleNamespace(out=args.student_out/'dp', data=args.student_data or args.student_out/'dp_data',
                                     method='civi-dp-dino' if args.student_encoder=='dino' else 'civi-dp', **settings))


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        print(json.dumps({key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                         indent=2))
        return
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    if args.stage == 'all':
        # A fresh interpreter releases the teacher and RGB caches between stages.
        forwarded = list(sys.argv[1:] if argv is None else argv)
        stages=('teacher', 'response-head', 'renderer', 'render-data', 'student')
        if args.renderer_mode == 'rgb-clip-only':
            stages = tuple(stage for stage in stages if stage != 'response-head')
        if args.dataset_config:
            stages=('prepare', 'baseline', *stages)
        for stage in stages:
            subprocess.run([sys.executable, '-m', 'diffusion_policy.training.pipeline', stage, *forwarded[1:]], check=True)
        return
    import torch
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    output = {'teacher': args.teacher_out, 'baseline': args.baseline_out,
              'prepare': args.data}.get(args.stage, args.student_out)
    output.mkdir(parents=True, exist_ok=True)
    with (output/'training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_stage(args)


if __name__ == '__main__':
    main()
