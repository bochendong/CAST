"""Input-only, order-invariant conditions and source-structure fingerprints."""
import json,math
import numpy as np
PROPERTIES=('MW','LogP','QED','TPSA','HBD','HBA','RB')
SCALES=dict(MW=500.,LogP=5.,QED=1.,TPSA=150.,HBD=10.,HBA=10.,RB=10.)
UNKNOWN=7
BITS=2048

def payload(row):
    messages=[m for m in row['messages'] if m['role']=='user']
    assert len(messages)==1
    value=json.loads(messages[0]['content'])
    assert isinstance(value['conditions'],list) and 1<=len(value['conditions'])<=7
    assert len({c['property'] for c in value['conditions']})==len(value['conditions'])
    return value

def encode(row):
    from rdkit import Chem,DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    p=payload(row);ids=np.full(7,UNKNOWN,np.uint8);numbers=np.zeros((7,4),np.float32);mask=np.zeros(7,np.uint8)
    unknown=0
    for j,c in enumerate(sorted(p['conditions'],key=lambda c:c['property'])):
        name=c['property'];ids[j]=PROPERTIES.index(name) if name in PROPERTIES else UNKNOWN
        unknown+=name not in PROPERTIES;goal=c['goal'];mask[j]=1
        if goal=='increase':numbers[j,0]=1.
        elif goal=='decrease':numbers[j,1]=1.
        else:
            assert isinstance(goal,dict) and set(goal)=={'around'}
            value=float(goal['around']);assert math.isfinite(value)
            numbers[j,2]=1.;numbers[j,3]=math.asinh(value/SCALES.get(name,1.))
    source=p['source'];is_edit=source!='<EMPTY>'
    if 'task_mode' in row:assert is_edit==(row['task_mode']=='edit')
    fp=np.zeros(BITS,np.uint8)
    if is_edit:
        mol=Chem.MolFromSmiles(source);assert mol is not None,'Invalid source molecule'
        generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=BITS)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol),fp)
    return dict(property_ids=ids,goal_features=numbers,condition_mask=mask,source_bits=np.packbits(fp),
                source_present=np.uint8(is_edit),unknown_properties=unknown)

def batch_features(values,device):
    import torch
    return {
        'property_ids':torch.as_tensor(np.stack([v['property_ids'] for v in values]),dtype=torch.long,device=device),
        'goal_features':torch.as_tensor(np.stack([v['goal_features'] for v in values]),dtype=torch.float32,device=device),
        'condition_mask':torch.as_tensor(np.stack([v['condition_mask'] for v in values]),dtype=torch.float32,device=device),
        'source_fp':torch.as_tensor(np.unpackbits(np.stack([v['source_bits'] for v in values]),axis=1),dtype=torch.float32,device=device),
        'source_present':torch.as_tensor(np.array([v['source_present'] for v in values]),dtype=torch.float32,device=device),
    }

class FeatureCache:
    def __init__(self,root):
        from pathlib import Path
        root=Path(root)
        self.arrays={k:np.load(root/(k+'.npy'),mmap_mode='r') for k in
            ('property_ids','goal_features','condition_mask','source_bits','source_present')}
        n=len(self.arrays['source_present']);assert all(len(v)==n for v in self.arrays.values())
    def batch(self,positions,device):
        return batch_features([{k:a[int(p)] for k,a in self.arrays.items()} for p in positions],device)
