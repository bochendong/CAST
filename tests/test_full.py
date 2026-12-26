from pathlib import Path
import io, json, hashlib, math
import numpy as np
from mosa.training import full_order, replay_order, learning_rate
root = Path(__file__).resolve().parents[1]

def test_registered_replay():
    spec=json.loads((root/'docs/inputs.json').read_text())
    assert spec==json.loads((root/'src/mosa/inputs.json').read_text())
    assert len(spec['shards'])==256
    buf=io.BytesIO()
    order=replay_order(1058395,36001,3)
    np.save(buf,order)
    assert hashlib.sha256(buf.getvalue()).hexdigest()==spec['replay']
    joint=full_order('both')
    assert np.array_equal(joint,order[:39500*65])
    for mode,n,start in [('de_novo',6,0),('edit',7,6)]:
        local=full_order(mode)
        first=81415*n
        assert np.all(local[first:math.ceil(first/65)*65]==-1)
        ids=local[local>=0]
        assert np.array_equal((ids//n)*13+ids%n+start,joint[(joint%13<6)==(start==0)])

def test_phase_configs():
    for arm,n,a,b in [('denovo',6,7516,18232),('edit',7,8768,21270)]+[(name,13,16283,39500) for name in ('joint','dense','cast','fixed')]:
        assert learning_rate(a,n*81415,extended=True)==5e-6
        assert 0<learning_rate(b,n*81415,extended=True)<5e-6
        assert math.ceil(len(full_order({6:'de_novo',7:'edit',13:'both'}[n]))/65)==b
        for seed in range(36001,36004):
            for phase,steps in [('first',a),('full',b)]:
                d=json.loads((root/'configs'/f'{arm}_{seed}_{phase}.json').read_text())
                assert (d['target_steps'],d['seed'],d['data_seed'],d['effective_batch'])==(steps,seed,36001,65)

def test_dense_init(tmp_path):
    import torch
    from safetensors.torch import save_file,load_file
    from mosa.model import initialize
    key='x.lora_A.weight'
    original=torch.arange(16*64,dtype=torch.float32).reshape(16,64)
    (tmp_path/'adapter_config.json').write_text(json.dumps(dict(r=16,lora_alpha=32)))
    save_file({key:original,'x.lora_B.weight':torch.zeros(24,16)},str(tmp_path/'adapter_model.safetensors'))
    for d in ['one','two']:
        initialize(tmp_path,tmp_path/d,variant='dense')
        value=load_file(str(tmp_path/d/'adapter_model.safetensors'))[key]
        assert value.shape==(24,64) and torch.equal(value[:16],original)
        assert not torch.equal(value[16:],original[8:])
        if d=='one':first=value
        else:assert torch.equal(first,value)
