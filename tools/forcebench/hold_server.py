"""CPU-only OpenPI wire smoke server. This is NOT a learned policy or a score.

Returns the measured absolute TCP/gripper pose, exercising images, state,
wrench and action transport without loading or altering training weights.
"""
import argparse
import asyncio
import json
from pathlib import Path

import msgpack
import numpy as np
import websockets

from forcebench.policy_transport import _pack_numpy, _unpack_numpy


async def run(args):
    async def handler(socket):
        await socket.send(msgpack.packb({
            "name": "civi_forcebench_hold_smoke_only", "learned_policy": False,
            "action_space": "world_tcp_xyz_rpy_gripper_open_minus1_plus1",
            "control_rate_hz": 15, "action_horizon": args.chunk,
        }))
        async for message in socket:
            request = msgpack.unpackb(message, object_hook=_unpack_numpy)
            state = np.asarray(request["observation/state"], dtype=np.float32)
            wrench = np.asarray(request["eef_wrench"], dtype=np.float32)
            assert state.shape == (7,) and np.isfinite(state).all()
            assert wrench.shape == (6,) and np.isfinite(wrench).all()
            for key in ("observation/image", "observation/wrist_image"):
                image = request[key]
                assert image.shape == (224, 224, 3) and image.dtype == np.uint8
                assert image.std() > 1, "Empty or uniform camera image"
            actions = np.repeat(state[None], args.chunk, axis=0)
            await socket.send(msgpack.packb({"actions": actions}, default=_pack_numpy))

    async with websockets.serve(handler, "127.0.0.1", args.port, compression=None, max_size=None) as server:
        port = server.sockets[0].getsockname()[1]
        if args.port_file:
            args.port_file.write_text(str(port) + "\n")
        print(json.dumps({"port": port, "smoke_only": True}), flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--port-file", type=Path)
    parser.add_argument("--chunk", type=int, default=5)
    args = parser.parse_args()
    if args.chunk < 1:
        parser.error("--chunk must be positive")
    asyncio.run(run(args))
