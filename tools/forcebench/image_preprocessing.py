"""Causal approximation of the Weight Sort dataset's LeRobot AV1 images.

The published videos are AV1/yuv420p at 15 Hz with keyframes every two
frames. CRF 30 is the installed LeRobot converter default; the original
encoder build/CRF was not recorded in the published dataset. Offline AV1
can look ahead, so this cannot reproduce its pixels exactly in real time.
"""
import io
import os


def image_preprocessing_config(mode='lerobot_av1'):
    if mode == 'raw':
        return dict(mode='raw', version=1)
    if mode != 'lerobot_av1':
        raise ValueError(f'Unknown image preprocessing: {mode}')
    return dict(mode=mode, version=1, codec='libsvtav1', pixel_format='yuv420p',
                fps=15, gop=2, crf=30, encoder_threads=1,
                keyframe_lookahead='repeat current frame; never use future observations',
                parameter_source='published video format/GOP and installed LeRobot defaults',
                exact_historical_encoding=False)


class LiveImagePreprocessor:
    """One instance per rollout/session; only receives raw simulator RGB."""

    def __init__(self, mode='lerobot_av1'):
        self.config = image_preprocessing_config(mode)
        if mode != 'raw':
            os.environ.setdefault('SVT_LOG', '1')
            import av
            self.av = av
        self.reset()

    def reset(self):
        self.keyframes = None

    def __call__(self, cameras, *, decode=True):
        """Advance the GOP on every tick, optionally decode its output.

        With decode=False the raw frames are history placeholders only: callers
        must not feed them to a model. The raw keyframe still advances so the
        next requested image has exactly the same AV1 inputs as eager decoding.
        """
        if self.config['mode'] == 'raw':
            return cameras
        is_keyframe = self.keyframes is None
        previous = cameras if is_keyframe else self.keyframes
        index = 0 if is_keyframe else 1
        result = ({key: self._roundtrip(previous[key], rgb, index)
                   for key, rgb in cameras.items()} if decode else cameras)
        # The simulator/transport may reuse its buffers after this call.
        self.keyframes = {key: rgb.copy() for key, rgb in cameras.items()} if is_keyframe else None
        return result

    def _roundtrip(self, first, second, index):
        with io.BytesIO() as buffer:
            with self.av.open(buffer, 'w', format='mp4') as output:
                stream = output.add_stream('libsvtav1', rate=self.config['fps'], options={
                    'g': str(self.config['gop']), 'crf': str(self.config['crf']),
                    'svtav1-params': 'lp=1'})
                stream.height, stream.width = first.shape[:2]
                stream.pix_fmt = self.config['pixel_format']
                for rgb in (first, second):
                    output.mux(stream.encode(self.av.VideoFrame.from_ndarray(rgb, format='rgb24')))
                output.mux(stream.encode())
            buffer.seek(0)
            with self.av.open(buffer, 'r') as reader:
                frames = list(reader.decode(video=0))
                return frames[index].to_ndarray(format='rgb24')
