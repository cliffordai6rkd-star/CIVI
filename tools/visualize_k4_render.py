"""Show the K4 rendered policy inputs and scale each response-map image independently."""
import csv
from pathlib import Path
import subprocess
import sys

from matplotlib import colormaps
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from diffusion_policy.model.vision.independent_response_mask import IndependentResponseMask

K4 = REPO / 'libero_ft_model/k4_close_bottom_open_top'
OUTPUT = K4 / 'civi_data'
RUNS = K4 / 'student_full_patch/runs'
RUN = RUNS / '20261130_holdout45_independent_mask_v1'
CANVAS = (944, 550)
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def per_image_scale(mask):
    minimum, maximum = float(mask.min()), float(mask.max())
    if minimum == maximum:
        return np.zeros_like(mask)
    return (mask - minimum) / (maximum - minimum)


def load(path):
    return torch.load(path, mmap=True, map_location='cpu', weights_only=True)


@torch.inference_mode()
def load_episode():
    data = load(RUNS / '20261130_holdout45_patience20_v1/cache/data.pt')
    output = load(RUN / 'dp_data/fullpatch_rgb.pt')
    with (OUTPUT / 'frame_index.csv').open() as stream:
        records = list(csv.DictReader(stream))
    indices = torch.tensor([int(row['frame_index']) for row in records])
    used = torch.tensor([row['used_as_observation'] == '1' for row in records])
    windows = data['windows'][data['ep'] == 0]
    assert indices.tolist() == list(range(204))
    assert torch.equal(windows.unique(), indices[used])

    raw, rendered = data['rgb'][indices], output['rgb'][indices]
    contact = output['contact'][indices]
    assert torch.equal(raw[~contact], rendered[~contact])
    history = torch.zeros(len(indices), 20, 6)
    history[windows.flatten()] = data['wrench'][data['ep'] == 0].flatten(0, 1)
    checkpoint = load(RUN / 'renderer/best.pt')
    head = IndependentResponseMask().eval()
    head.load_state_dict({k.removeprefix('mask.'): v for k, v in checkpoint['state'].items() if k.startswith('mask.')})
    heat = torch.cat([head(raw[ids].float()/255, history[ids]) for ids in indices.split(12)]).squeeze(2)
    heat[~contact] = 0
    return raw, rendered, heat.numpy(), used, contact, checkpoint['epoch']


def draw_frame(index, raw, rendered, mask, phase, epoch, normal_font, small_font):
    canvas = Image.new('RGB', CANVAS, '#181a20')
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 9), f'K4  /  Episode 0     |     Independent response mask + RenderNet     |     Selected epoch {epoch}',
              font=normal_font, fill='white')
    headers = ('Original RGB', 'Policy input RGB', 'Signed residual (1x)', 'Mask (per-image scale)')
    for column, name in enumerate(headers):
        draw.text((40 + column*226, 36), name, font=small_font, fill='#d8dbe2')
    for row, view in enumerate((1, 0)):
        y = 58 + row*225
        original = raw[view].permute(1, 2, 0).numpy()
        policy_input = rendered[view].permute(1, 2, 0).numpy()
        residual = (128 + policy_input.astype(np.int16) - original.astype(np.int16)).clip(0, 255).astype('uint8')
        colors = colormaps['inferno'](per_image_scale(mask[view]))
        heat_image = (colors[:, :, :3] * 255).round().astype('uint8')
        for column, pixels in enumerate((original, policy_input, residual, heat_image)):
            canvas.paste(Image.fromarray(pixels), (37 + column*226, y))
        draw.rectangle((718, y+201, 828, y+223), fill='#181a20')
        draw.text((723, y+204), f'{mask[view].min():.3f} - {mask[view].max():.3f}', font=small_font, fill='white')
        tag = Image.new('RGB', (165, 24), '#181a20')
        ImageDraw.Draw(tag).text((5, 4), ('WRIST', 'SIDE')[row], font=small_font, fill='white')
        canvas.paste(tag.transpose(Image.Transpose.ROTATE_90), (7, y+29))
    label = (f'Frame {index:03d} / 203    |    {index/20:.2f} s    |    {phase}    |    Residual zero = gray 128'
             '    |    Mask scale per frame and camera; numbers give raw range')
    draw.text((38, 520), label, font=small_font, fill='white')
    return canvas


def main():
    raw, rendered, masks, used, contact, epoch = load_episode()
    video = OUTPUT / f'k4_independent_mask_epoch{epoch}_episode0_per_image.mp4'
    temporary = video.with_suffix('.tmp.mp4')
    normal_font, small_font = ImageFont.truetype(FONT, 15), ImageFont.truetype(FONT, 13)
    encoder = [str(Path(sys.executable).parent/'ffmpeg'), '-hide_banner', '-loglevel', 'error',
               '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{CANVAS[0]}x{CANVAS[1]}', '-r', '20',
               '-i', '-', '-an', '-c:v', 'libx264', '-threads', '2', '-preset', 'fast', '-crf', '16',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-y', str(temporary)]
    with subprocess.Popen(encoder, stdin=subprocess.PIPE) as process:
        for index in range(len(raw)):
            phase = 'contact' if contact[index] else 'free'
            if not used[index]:
                phase = 'outside policy windows'
            frame = draw_frame(index, raw[index], rendered[index], masks[index], phase, epoch, normal_font, small_font)
            if index == 110:
                frame.save(video.with_suffix('.png'))
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError('Video encoding failed')
    temporary.replace(video)


if __name__ == '__main__':
    main()
