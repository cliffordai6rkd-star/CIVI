"""Discarded three-update LoRA run to verify the requested single-GPU batch."""
import argparse
import functools
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--math-only',action='store_true')
    a=p.parse_args()
    # Exercise the newly deployed training implementation, reusing only the
    # completed baseline's data/statistics. Its historical run copy may pin 4 GPUs.
    spec=importlib.util.spec_from_file_location('weight_sort_training',Path(__file__).with_name('train_weight_sort_pi0.py'))
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    m.RUN=a.training_dir
    import jax
    cfg=m.make_config();assert cfg.fsdp_devices==1 and cfg.batch_size==4 and jax.device_count()==1
    # Analytic full-batch reference proves averaging and one optimizer update.
    class Tiny(m.nnx.Module):
        def __init__(self):self.kernel=m.nnx.Param(m.jnp.array([[.2],[-.3]],m.jnp.float32))
        def train(self):pass
        def compute_loss(self,rng,observation,actions,train):return (observation@self.kernel.value-actions)**2
    toy=Tiny();params=m.nnx.state(toy);tx=m.optax.chain(m.optax.clip_by_global_norm(.5),m.optax.sgd(.1))
    toy_state=m.upstream.training_utils.TrainState(step=0,params=params,model_def=m.nnx.graphdef(toy),
        tx=tx,opt_state=tx.init(params),ema_decay=None,ema_params=None)
    x=m.jnp.array([[1.,2.],[3.,-1.],[-2.,4.],[.5,1.]],m.jnp.float32);y=m.jnp.array([[1.],[0.],[2.],[-1.]],m.jnp.float32)
    updated,_=m.accumulated_train_step(SimpleNamespace(trainable_filter=m.nnx.Param),jax.random.key(42),toy_state,(x,y))
    grad=2*x.T@(x@toy.kernel.value-y)/4;expected=toy.kernel.value-.1*grad*m.jnp.minimum(1.,.5/m.jnp.linalg.norm(grad))
    m.np.testing.assert_allclose(m.nnx.merge(updated.model_def,updated.params).kernel.value,expected,rtol=1e-6,atol=1e-6)
    assert int(updated.step)==1
    val=jax.jit(m.validation_step)(updated,jax.random.key(42),(x,y))
    m.np.testing.assert_allclose(val,m.jnp.mean((x@expected-y)**2,axis=-1),rtol=1e-6,atol=1e-6)
    print('GRADIENT_ACCUMULATION_ANALYTIC_CHECK_PASSED',flush=True)
    if a.math_only:
        a.output.write_text(json.dumps(dict(passed=True,backend=jax.default_backend(),
            checks=['mean gradient before clipping','one optimizer update per effective batch','per-example microbatch validation']),indent=2)+'\n')
        return
    mesh=m.sharding.make_mesh(1)
    data_sharding=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(m.sharding.DATA_AXIS))
    replicated=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec())
    data_config=cfg.data.create(cfg.assets_dirs,cfg.model)
    loader=m.make_loader(m.Dataset('train'),cfg,data_config,data_sharding)
    batch=next(iter(loader));rng,init_rng=jax.random.split(jax.random.key(cfg.seed))
    state,state_sharding=m.upstream.init_train_state(cfg,init_rng,mesh,resume=False)
    jax.block_until_ready(state)
    step=jax.jit(functools.partial(m.accumulated_train_step,cfg),
        in_shardings=(replicated,state_sharding,data_sharding),out_shardings=(state_sharding,replicated),donate_argnums=(1,))
    rows=[]
    for index in range(3):
        start=time.monotonic()
        with m.sharding.set_mesh(mesh):state,info=step(rng,state,batch)
        info={k:float(v) for k,v in jax.device_get(info).items()}
        if not all(m.math.isfinite(v) for v in info.values()):raise ValueError('Nonfinite training smoke')
        rows.append(dict(seconds=time.monotonic()-start,**info));print('TRAINING_SMOKE',index,rows[-1],flush=True)
    a.output.write_text(json.dumps(dict(passed=True,batch_size=4,micro_batch_size=1,gradient_accumulation_steps=4,gpus=1,updates=3,
        scope='discarded test updates from base pretrained weights; production checkpoints untouched',
        measurements=rows,memory=jax.devices()[0].memory_stats()),indent=2)+'\n')


if __name__=='__main__':main()
