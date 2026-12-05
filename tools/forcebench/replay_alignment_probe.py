"""Replay recorded absolute actions to audit live sensors, never a policy score."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'third_party/forcebench')]
import h5py
import msgpack
import numpy as np
from websockets.sync.server import serve
from forcebench.policy_api import CANONICAL_ACTION_SPACE, POLICY_CONTRACT
from forcebench.policy_transport import _pack_numpy, _unpack_numpy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode',type=int,default=0)
    p.add_argument('--steps',type=int,default=120)
    p.add_argument('--collector-reset',action='store_true',help='Diagnostic: omit evaluator-only fixed-arm restoration')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    with h5py.File(ROOT/f'data/forcebench_weight_sort/hdf5/episode_{a.episode:06d}.h5') as h:
        actions=h['actions'][:]
    if not 1<=a.steps<=len(actions):raise ValueError('Probe must fit within recorded episode')
    observations=[]
    def handler(socket):
        socket.send(msgpack.packb(dict(name='recorded_action_alignment_probe',learned_policy=False)))
        for packet in socket:
            request=msgpack.unpackb(packet,object_hook=_unpack_numpy)
            step=request['step'];obs=request['observation']
            if step!=len(observations):raise ValueError('Unexpected observation clock')
            observations.append(dict(state=obs['state'].copy(),wrench=obs['eef_wrench'].copy(),
                main=obs['images']['main'].copy(),wrist=obs['images']['wrist'].copy()))
            socket.send(msgpack.packb(dict(contract=POLICY_CONTRACT,action_space=CANONICAL_ACTION_SPACE,
                control_rate_hz=15.,actions=actions[step:step+1]),default=_pack_numpy))
    with serve(handler,'127.0.0.1',0,compression=None,max_size=None) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        port=server.socket.getsockname()[1]
        evaluator=ROOT/'third_party/forcebench/scripts/evaluation/inference_forcebench_vectorized.py'
        if a.collector_reset:
            original=evaluator.read_text()
            line='env.restore_fixed_arm_pose(env.robot.data.joint_pos.torch[0, :7].clone())\n'
            assert original.count(line)==1
            evaluator=out/'diagnostic_collector_reset.py'
            evaluator.write_text(original.replace(line,''))
        command=['bash',str(ROOT/'tools/forcebench/sim.sh'),str(evaluator),
            '--task','weight_sort','--seed_start',str(a.episode),'--num_envs','1','--env_spacing','6',
            '--policy_host','127.0.0.1','--policy_port',str(port),'--policy_adapter','forcebench_ws',
            '--execute_chunk','1','--max_steps',str(a.steps),'--save_images','--save_rollouts',
            '--output_dir',str(out/'simulation'),'--headless','--enable_cameras','--device','cuda:0']
        try:
            with (out/'simulation.log').open('w') as log:
                subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=360,
                    env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1'))
        finally:
            server.shutdown()
            if observations:
                with h5py.File(out/'received_observations.h5','w') as h:
                    for key in observations[0]:h.create_dataset(key,data=np.stack([r[key] for r in observations]),compression='lzf')
                    h.attrs['scope']='recorded-action sensor alignment probe, not a learned-policy score'
                    h.attrs['episode']=a.episode
    print(json.dumps(dict(scope='recorded_action_alignment_only',frames=len(observations),output=str(out))),flush=True)


if __name__=='__main__':main()
