"""Check the final pi0 checkpoint through the actual WebSocket/RGB pipeline."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'third_party/forcebench')]
import h5py
import msgpack
import numpy as np
from websockets.sync.client import connect
from forcebench.policy_api import PolicyObservation
from forcebench.policy_transport import _pack_numpy,_unpack_numpy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--dino',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    procs=[]
    def start(command,port,env):
        port.unlink(missing_ok=True)
        with port.with_suffix('.log').open('w') as log:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        procs.append(proc);end=time.monotonic()+600
        while not port.exists():
            if proc.poll() is not None or time.monotonic()>end:raise RuntimeError(f'Server failed: {port}')
            time.sleep(.5)
    try:
        rgb=a.output/'rgb-port';policy=a.output/'policy-port'
        start([sys.executable,'-u',str(ROOT/'tools/forcebench/matrix_server.py'),'--method','rgb',
            '--checkpoint',str(a.run/'distill_benchmark_20261202/teacher.pt'),'--device','cuda:0',
            '--dino',str(a.dino),'--port-file',str(rgb)],rgb,dict(os.environ))
        env=dict(os.environ,PYTHONPATH=f'{ROOT}:{ROOT/"third_party/forcebench"}',
                 XLA_PYTHON_CLIENT_PREALLOCATE='false',PI0_FSDP_DEVICES='1')
        start(['/home/djhpc/miniconda3/envs/forcevla/bin/python','-u',str(ROOT/'tools/forcebench/pi0_matrix_server.py'),
            '--training-dir',str(a.run/'pi0'),'--rgb-port',rgb.read_text().strip(),
            '--policy-seed','42','--port-file',str(policy)],policy,env)
        rows=[]
        with connect(f'ws://127.0.0.1:{policy.read_text().strip()}',compression=None,max_size=None,open_timeout=60) as socket:
            identity=msgpack.unpackb(socket.recv())
            with h5py.File(a.run/'hdf5/episode_000000.h5') as h:
                for t in range(6):
                    req=PolicyObservation(step=t,rollout_id='transport-smoke',state=h['state'][t],
                        main_image=h['image'][t],wrist_image=h['wrist_image'][t],eef_wrench=h['wrench'][t],prompt='Weight Sort').canonical_request()
                    begin=time.monotonic();socket.send(msgpack.packb(req,default=_pack_numpy))
                    value=msgpack.unpackb(socket.recv(),object_hook=_unpack_numpy)
                    action=value['actions'];assert action.shape==(1,7) and np.isfinite(action).all()
                    rows.append(dict(step=t,seconds=time.monotonic()-begin,action=action.tolist()))
        (a.output/'result.json').write_text(json.dumps(dict(passed=True,identity=identity,frames=rows,
            scope='recorded-observation transport smoke; no simulated success rate'),indent=2)+'\n')
        print('PI0_TRANSPORT_PASSED',flush=True)
    finally:
        for proc in reversed(procs):
            proc.terminate()
            try:proc.wait(timeout=20)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()


if __name__=='__main__':main()
