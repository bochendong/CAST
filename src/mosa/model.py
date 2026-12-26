# Adapted for the CAST journal reproduction package, December 2026.
"""Checkpoint-compatible molecular subspace assembly and initialization."""
from pathlib import Path
import json
import torch

from .composer import Composer, install, projection_inventory
from .features import encode, batch_features


def set_rows(model, rows):
    if hasattr(model, 'constraint_composer'):
        device = next(model.constraint_composer.parameters()).device
        model.constraint_composer.set_context(batch_features([encode(r) for r in rows], device))
    elif hasattr(model, '_mosa_fixed'):
        model._mosa_fixed = mask_for_modes([r['task_mode'] for r in rows])


def mask_for_modes(modes):
    mask = torch.zeros(len(modes), 24)
    mask[:, :8] = 1
    for i, mode in enumerate(modes):
        if mode not in ('de_novo', 'edit'):
            raise ValueError(mode)
        mask[i, 8:16] = float(mode == 'de_novo')
        mask[i, 16:24] = float(mode == 'edit')
    return mask


def install_fixed(model):
    model._mosa_fixed = None

    def hook(module, inputs, output):
        mask = model._mosa_fixed
        if mask is None or len(mask) != len(output):
            raise ValueError('Set the request batch before running the model')
        shape = [len(mask)] + [1] * (output.ndim - 2) + [24]
        return output * mask.to(output.device, output.dtype).reshape(shape)

    for projection in projection_inventory(model).values():
        projection.register_forward_hook(hook)
    return model


def separation_loss(model):
    """Mean squared row cosine between shared A and each private A block."""
    from torch.nn.functional import normalize
    terms = []
    for layer in model.modules():
        projections = getattr(layer, 'lora_A', None)
        if projections is None:
            continue
        for projection in projections.values():
            if projection.out_features != 24:
                raise ValueError('Separation requires the three rank-eight branches')
            a = normalize(projection.weight.float(), dim=1, eps=1e-8)
            terms.extend((a[:8] @ a[start:start + 8].T).square().mean() for start in (8, 16))
    if not terms:
        raise ValueError('No shared/private projections')
    return torch.stack(terms).mean()


def initialize(source, output, *, seed=36001, variant='conditioned'):
    """Expand a common untrained rank-16 adapter into shared/private rank 24.

    The private blocks start equal; all B matrices must still be zero.
    This preserves the common initialization used in the matched experiment.
    """
    from safetensors.torch import load_file, save_file
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads((source / 'adapter_config.json').read_text())
    if cfg['r'] != 16 or cfg['lora_alpha'] != 32 or cfg.get('use_rslora', False):
        raise ValueError('Expected the common rank-16, alpha-32 step-zero adapter')
    import hashlib, math
    state = {}
    for key, tensor in load_file(str(source / 'adapter_model.safetensors')).items():
        if '.lora_A.' in key and tensor.shape[0] == 16:
            extra = tensor[8:]
            if variant == 'dense':
                value = int.from_bytes(hashlib.sha256(f'dense24:{seed}:{key}'.encode()).digest()[:8], 'little') % (2**63 - 1)
                gen = torch.Generator(device='cpu').manual_seed(value)
                extra = torch.empty((8, tensor.shape[1]), dtype=tensor.dtype)
                torch.nn.init.kaiming_uniform_(extra, a=math.sqrt(5), generator=gen)
            state[key] = torch.cat((tensor, extra), dim=0).contiguous()
        elif '.lora_B.' in key and tensor.shape[1] == 16 and torch.count_nonzero(tensor) == 0:
            state[key] = torch.cat((tensor[:, :8], tensor[:, 8:], tensor[:, 8:]), dim=1).contiguous()
        else:
            raise ValueError('Expected only untrained rank-16 LoRA A/B weights: ' + key)
    names = sorted(k.removesuffix('.lora_A.weight') for k in state if k.endswith('.lora_A.weight'))
    if not names or 2 * len(names) != len(state):
        raise ValueError('Unexpected adapter key layout')
    output.mkdir(parents=True)
    save_file(state, str(output / 'adapter_model.safetensors'), metadata={'format': 'pt'})
    cfg.update(r=24, lora_alpha=48, base_model_name_or_path='Qwen/Qwen2.5-VL-7B-Instruct')
    (output / 'adapter_config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    if variant == 'conditioned':
        torch.manual_seed(seed)
        controller = Composer(names)
        save_file(controller.state_dict(), str(output / 'composer.safetensors'))
        (output / 'composer_config.json').write_text(json.dumps(dict(version=1, module_names=names), indent=2) + '\n')
    elif variant not in ('fixed', 'dense'):
        raise ValueError(variant)
    (output / 'mosa_config.json').write_text(json.dumps(dict(variant=variant, seed=seed), indent=2) + '\n')


def load_model(base_model, adapter, *, variant='conditioned', training=False, seed=36001):
    import peft
    import transformers
    transformers.set_seed(seed)
    tokenizer = transformers.AutoTokenizer.from_pretrained(base_model, use_fast=True, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = transformers.AutoModelForImageTextToText.from_pretrained(
        base_model, dtype=torch.bfloat16, local_files_only=True,
        low_cpu_mem_usage=True, attn_implementation='sdpa')
    model = peft.PeftModel.from_pretrained(base, adapter, is_trainable=training)
    if variant == 'conditioned':
        install(model, adapter)
    elif variant == 'fixed':
        install_fixed(model)
    elif variant not in ('joint', 'specialist', 'dense'):
        raise ValueError(variant)
    if training:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
        model.train()
    else:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_cudnn_sdp(False)
        model.cuda().eval()
        model.config.use_cache = True
    return model, tokenizer
