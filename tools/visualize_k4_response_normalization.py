"""Compare the K4 teacher response targets under global and per-image normalization."""
import csv
import json
from pathlib import Path
import subprocess
import sys

from matplotlib import colormaps
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diffusion_policy.training.pipeline import REPO, load_teacher
from diffusion_policy.training.response_head import make_targets
from visualize_k4_render import load as read, K4, RUN, RUNS

DINO = REPO/'model/model/dinov3-vitb16-pretrain-lvd1689m'
STUDENT = RUNS/'20261130_holdout45_patience20_v1'
TEACHER = K4/'fdp/runs/20261130_holdout45_patience20_v1'
OUT = K4/'civi_data/independent_response_ablation'


OUTPUT = OUT.parent
NAME = 'k4_teacher_response_episode0_global_vs_per_image'
FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
SIZE = (1040, 834)
COLUMNS = (52, 380, 708)
IMAGE_SIZE = 320


def label(draw, position, text, size=18, color='#e9eaf0'):
    draw.text(position, text, font=ImageFont.truetype(FONT_PATH, size), fill=color)


@torch.inference_mode()
def prepare():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    data = read(STUDENT/'cache/data.pt')
    with (OUTPUT/'frame_index.csv').open() as stream:
        records = list(csv.DictReader(stream))
    frames = torch.tensor([int(row['frame_index']) for row in records])
    assert frames.tolist() == list(range(204))
    contact_rows = data['train'][data['ep'][data['train']] == 0]
    current_frames = data['windows'][contact_rows, -1]
    assert len(current_frames.unique()) == len(contact_rows) == 59
    assert data['gate'][contact_rows, -1].all()

    teacher = load_teacher(TEACHER/'best_native.ckpt', DINO)
    basis = read(STUDENT/'cache/latent/bottleneck.pt')['basis'].cuda()
    raw = make_targets(teacher.eval(), data, contact_rows, basis, donor_count=3)
    scale = read(RUN/'response_head.pt')['fit']['train_scale_p99']
    # Normalize each donor map before averaging, matching the paired training experiment.
    fixed = (raw/scale).clamp(0, 1).mean(1)
    minimum = raw.amin((-2, -1), keepdim=True)
    span = raw.amax((-2, -1), keepdim=True) - minimum
    individual = ((raw-minimum)/span.clamp_min(1e-12)).mean(1)
    assert torch.isfinite(individual).all()
    assert individual.min() >= 0 and individual.max() <= 1

    fixed_frames = torch.zeros(len(frames), 2, 224, 224)
    individual_frames = torch.zeros_like(fixed_frames)
    fixed_frames[current_frames] = F.interpolate(fixed, size=(224, 224), mode='bilinear', align_corners=False)
    individual_frames[current_frames] = F.interpolate(individual, size=(224, 224), mode='bilinear', align_corners=False)
    contact = torch.zeros(len(frames), dtype=torch.bool)
    contact[current_frames] = True
    used = torch.tensor([row['used_as_observation'] == '1' for row in records])
    assert torch.equal(contact, torch.tensor([row['contact'] == '1' for row in records]))
    original = data['rgb'][frames].permute(0, 1, 3, 4, 2).numpy()
    record = dict(
        episode=0, frames=len(frames), fps=20, contact_frames=int(contact.sum()),
        teacher_checkpoint=str(TEACHER/'best_native.ckpt'),
        response='L2 norm of true minus same-phase cross-episode donor teacher context, projected into the fixed rank-32 basis',
        wrench_channels=['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz'],
        global_normalization=dict(train_p99=scale, operation='clamp(raw/train_p99, 0, 1), then average three donors'),
        per_image_normalization='(raw-min)/(max-min) per frame, camera and donor, then average three donors; constant maps become zero',
        interpolation='14x14 to 224x224 bilinear, align_corners=False',
        heatmap_overlay=dict(original_rgb_weight=.4,heatmap_weight=.6),
        contact_frame_indices=current_frames.tolist(),
        donor_window_indices=data['donors'][contact_rows].tolist(),
    )
    return original, fixed_frames.numpy(), individual_frames.numpy(), contact, used, record


def overlay(original, heat):
    colors = colormaps['inferno'](heat)[..., :3]*255
    return np.rint(.4*original + .6*colors).clip(0, 255).astype(np.uint8)


def make_frame(index, original, fixed, individual, contact, used, scale):
    canvas = Image.new('RGB', SIZE, '#171a20')
    draw = ImageDraw.Draw(canvas)
    label(draw, (52, 12), 'K4 教师力/力矩响应 · 归一化方式对比', 26)
    label(draw, (52, 49), 'episode 0 · 相同图像与三组替代力矩 · 腕部视角在上，侧视角在下', 17, '#b9bfcb')
    headers = ('原始 RGB', '训练集统一归一化', '逐图归一化')
    for x, heading in zip(COLUMNS, headers):
        label(draw, (x, 80), heading, 21)
    for row, view in enumerate((1, 0)):
        y = 117 + row*338
        label(draw, (8, y+139), ('腕部', '侧视')[row], 17)
        panels = (original[view], original[view], original[view])
        if contact:
            panels = (original[view], overlay(original[view], fixed[view]), overlay(original[view], individual[view]))
        for x, pixels in zip(COLUMNS, panels):
            image = Image.fromarray(pixels).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            canvas.paste(image, (x, y))

    # Both normalized maps use the same colormap and overlay opacity.
    gradient = colormaps['inferno'](np.linspace(0, 1, 208))[None, :, :3]
    bar = Image.fromarray(np.rint(gradient*255).astype(np.uint8)).resize((208, 10))
    canvas.paste(bar, (810, 793))
    label(draw, (785, 784), '0', 16)
    label(draw, (1020, 784), '1', 16)
    phase = '接触' if contact else '自由运动'
    if not used:
        phase = '尾部原始帧，无监督窗口'
    label(draw, (52, 787), f'帧 {index:03d}/203 · {index/20:.2f} 秒 · {phase}', 17)
    label(draw, (52, 810), f'统一尺度 P99={scale:.4f} · 逐图尺度使用各帧、相机、替代力矩的最小值与最大值', 14, '#b9bfcb')
    return canvas


def main():
    original, fixed, individual, contact, used, record = prepare()
    video = OUTPUT/(NAME+'.mp4')
    temporary = video.with_suffix('.tmp.mp4')
    command = [
        str(Path(sys.executable).parent/'ffmpeg'), '-hide_banner', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{SIZE[0]}x{SIZE[1]}', '-r', '20',
        '-i', '-', '-an', '-c:v', 'libx264', '-threads', '2', '-preset', 'fast',
        '-crf', '16', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-y', str(temporary),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for index in range(len(original)):
            frame = make_frame(index, original[index], fixed[index], individual[index], bool(contact[index]),
                               bool(used[index]), record['global_normalization']['train_p99'])
            if index == 110:
                frame.save(video.with_suffix('.png'))
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Video encoding failed')
    temporary.replace(video)
    video.with_suffix('.json').write_text(json.dumps(record, indent=2, ensure_ascii=False)+'\n')
    print(video, flush=True)


if __name__ == '__main__':
    main()
