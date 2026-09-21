"""Compose eight shared rank-one operators; source-conditioned private FiLM path.

The frozen fingerprint frontend uses only the input source. Neural encoders,
per-layer coefficients and all LoRA branches are optimized by the same SFT loss.
Recompute the small controller inside each checkpointed LoRA hook in training;
never reuse one autograd graph across reentrant checkpoint backward calls.
"""
from pathlib import Path
import json,types
import torch
from torch import nn

class Composer(nn.Module):
    def __init__(self,module_names):
        super().__init__();self.module_names=list(module_names)
        self.property_embedding=nn.Embedding(8,16,padding_idx=7)
        self.condition_encoder=nn.Sequential(nn.Linear(20,32),nn.GELU(),nn.LayerNorm(32))
        self.source_encoder=nn.Sequential(nn.Linear(2048,32),nn.GELU(),nn.LayerNorm(32))
        self.interaction_encoder=nn.Sequential(nn.Linear(32,32),nn.GELU())
        self.source_condition_encoder=nn.Sequential(nn.Linear(64,32),nn.GELU())
        self.property_heads=nn.ModuleList([nn.Linear(32,8) for _ in module_names])
        self.interaction_heads=nn.ModuleList([nn.Linear(32,8) for _ in module_names])
        self.source_heads=nn.ModuleList([nn.Linear(32,16) for _ in module_names])
        for heads in (self.property_heads,self.interaction_heads,self.source_heads):
            for head in heads:nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
        self.context=None;self.inference_cache={}

    def set_context(self,context):
        assert set(context)=={'property_ids','goal_features','condition_mask','source_fp','source_present'}
        assert not any(v.requires_grad for v in context.values())
        self.context=context;self.inference_cache={}

    def coefficients(self,index):
        assert self.context is not None,'Input-only composer context was not set'
        if not self.training and index in self.inference_cache:return self.inference_cache[index]
        f=self.context;device=f['goal_features'].device
        with torch.autocast(device.type,enabled=False):
            mask=f['condition_mask'][...,None];n=mask.sum(1).clamp_min(1.)
            phi=self.condition_encoder(torch.cat([self.property_embedding(f['property_ids']),f['goal_features']],-1))*mask
            pooled=phi.sum(1)/n
            pair=(phi.sum(1).square()-phi.square().sum(1))/(n*(n-1)).clamp_min(1.)
            interaction=self.interaction_encoder(pair)
            prop=(2*torch.sigmoid(self.property_heads[index](phi))*mask).sum(1)/n
            prop=prop*(1+.25*torch.tanh(self.interaction_heads[index](interaction)))
            fp=f['source_fp'];fp=fp/fp.sum(1,keepdim=True).clamp_min(1.).sqrt()
            source=self.source_encoder(fp)
            joined=self.source_condition_encoder(torch.cat([source,pooled],-1))
            control=self.source_heads[index](joined)
            present=f['source_present'][:,None]
            gate=torch.cat([prop,(1-present).expand(-1,8),present*(1+.5*torch.tanh(control[:,:8]))],-1)
            shift=torch.cat([torch.zeros_like(prop),torch.zeros_like(prop),present*.1*torch.tanh(control[:,8:])],-1)
        if not self.training:
            assert not torch.is_grad_enabled(),'Inference coefficient caching requires no_grad'
            self.inference_cache[index]=(gate,shift)
        return gate,shift

    def forward(self,index,rank_features):
        gate,shift=self.coefficients(index)
        assert gate.shape==(rank_features.shape[0],24),'Request batch mismatches LoRA batch'
        shape=[gate.shape[0]]+[1]*(rank_features.ndim-2)+[24]
        return rank_features*gate.to(rank_features.dtype).reshape(shape)+shift.to(rank_features.dtype).reshape(shape)


def projection_inventory(model):
    found={}
    for name,module in model.named_modules():
        projections=getattr(module,'lora_A',None)
        if projections is not None:
            assert list(projections)==['default']
            projection=projections['default'];assert projection.out_features==24
            found[name]=projection
    assert found
    return found

def save_composer(model,path):
    from safetensors.torch import save_file
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    c=model.constraint_composer
    save_file({k:v.detach().cpu().contiguous() for k,v in c.state_dict().items()},str(path/'composer.safetensors'))
    (path/'composer_config.json').write_text(json.dumps(dict(version=1,module_names=c.module_names),sort_keys=True,indent=2)+'\n')

def load_composer(model,path):
    from safetensors.torch import load_file
    path=Path(path);cfg=json.loads((path/'composer_config.json').read_text())
    assert cfg['version']==1 and cfg['module_names']==model.constraint_composer.module_names
    model.constraint_composer.load_state_dict(load_file(str(path/'composer.safetensors')),strict=True)
    model.constraint_composer.inference_cache={}

def install(model,adapter_dir):
    found=projection_inventory(model);names=sorted(found)
    composer=Composer(names)
    model.add_module('constraint_composer',composer)
    load_composer(model,adapter_dir)
    # Each hook owns only an integer index; the controller is registered once.
    for i,name in enumerate(names):
        def hook(module,inputs,output,index=i):return model.constraint_composer(index,output)
        found[name].register_forward_hook(hook)
    original=model.save_pretrained
    def save(self,save_directory,*args,**kwargs):
        original(save_directory,*args,**kwargs);save_composer(self,save_directory)
    model.save_pretrained=types.MethodType(save,model)
    return model
