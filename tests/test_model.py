import copy
import json
from pathlib import Path
import torch
import numpy as np
from torch import nn
import pytest
from mosa.composer import Composer, install, save_composer
from mosa.features import encode, batch_features
from mosa.model import initialize, install_fixed, mask_for_modes, separation_loss


def request(source='CC(=O)O', conditions=None):
    return dict(task_mode='de_novo' if source == '<EMPTY>' else 'edit', messages=[
        dict(role='user', content=json.dumps(dict(source=source, conditions=conditions or [
            dict(property='MW', goal='increase'), dict(property='LogP', goal='decrease')])) )])


def test_features_are_input_only_and_order_invariant():
    row = request()
    other = copy.deepcopy(row)
    payload = json.loads(other['messages'][0]['content'])
    payload['conditions'].reverse()
    other['messages'][0]['content'] = json.dumps(payload)
    other['messages'].append(dict(role='assistant', content='NEVER READ THIS TARGET'))
    for key, value in encode(row).items():
        assert np.array_equal(value, encode(other)[key])
    assert encode(request('<EMPTY>', [dict(property='MW', goal=dict(around=200))]))['source_present'] == 0


def test_zero_initialized_composer_equals_fixed_route():
    composer = Composer(['projection']).train()
    composer.set_context(batch_features([encode(request()), encode(request('<EMPTY>'))], 'cpu'))
    values = torch.randn(2, 3, 24)
    assert torch.equal(composer(0, values), values * mask_for_modes(['edit', 'de_novo'])[:, None, :])
    composer(0, values).sum().backward()
    assert composer.source_heads[0].weight.grad is not None
    assert torch.isfinite(composer.source_heads[0].weight.grad).all()


def test_learned_composer_is_permutation_invariant():
    composer = Composer(['projection']).eval()
    with torch.no_grad():
        for parameter in composer.parameters():
            parameter.uniform_(-.2, .2)
        context = batch_features([encode(request())], 'cpu')
        composer.set_context(context)
        before = composer(0, torch.ones(1, 2, 24))
        permutation = torch.tensor([6, 2, 0, 5, 1, 3, 4])
        changed = {k: v[:, permutation] if k in ('property_ids', 'goal_features', 'condition_mask') else v
                   for k, v in context.items()}
        composer.set_context(changed)
        torch.testing.assert_close(before, composer(0, torch.ones(1, 2, 24)), atol=1e-6, rtol=1e-6)


def tiny_base():
    from transformers import LlamaConfig, LlamaForCausalLM
    return LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                                       num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4))


def test_checkpoint_roundtrip_and_branch_expansion(tmp_path):
    from peft import LoraConfig, get_peft_model, PeftModel
    from safetensors.torch import load_file
    base = tiny_base()
    base_state = copy.deepcopy(base.state_dict())
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05,
                                           target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
    initial, expanded, trained = (tmp_path / p for p in ('initial', 'expanded', 'trained'))
    model.save_pretrained(initial)
    initialize(initial, expanded)
    original = load_file(str(initial / 'adapter_model.safetensors'))
    weights = load_file(str(expanded / 'adapter_model.safetensors'))
    for key, value in weights.items():
        if '.lora_A.' in key:
            assert torch.equal(value[:16], original[key])
            assert torch.equal(value[8:16], value[16:24])
        else:
            assert not torch.count_nonzero(value)
    fresh = tiny_base()
    fresh.load_state_dict(base_state)
    model = PeftModel.from_pretrained(fresh, expanded, is_trainable=True)
    install(model, expanded)
    context = batch_features([encode(request())], 'cpu')
    model.constraint_composer.set_context(context)
    with torch.no_grad():
        for name, value in model.named_parameters():
            if 'lora_B' in name:
                value.normal_(0, .1)
    model.eval()
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        before = model(ids).logits
        model.save_pretrained(trained)
        again_base = tiny_base()
        again_base.load_state_dict(base_state)
        again = PeftModel.from_pretrained(again_base, trained)
        install(again, trained)
        again.eval()
        again.constraint_composer.set_context(context)
        torch.testing.assert_close(before, again(ids).logits, atol=0, rtol=0)
    assert (trained / 'composer.safetensors').is_file()
    assert torch.isfinite(separation_loss(model))


def test_initialization_rejects_trained_adapter(tmp_path):
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(tiny_base(), LoraConfig(r=16, lora_alpha=32,
                           target_modules=['q_proj'], task_type='CAUSAL_LM'))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if 'lora_B' in name:
                p.fill_(1)
    model.save_pretrained(tmp_path / 'source')
    with pytest.raises(ValueError):
        initialize(tmp_path / 'source', tmp_path / 'out')


def test_within_task_conditioning():
    # Hold the rank inputs fixed and vary one request component at a time.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(36001)
        composer = Composer(['projection']).eval()
        for parameter in composer.parameters():
            parameter.uniform_(-.2, .2)
        rows = [request(), request(source='c1ccccc1'),
                request(conditions=[dict(property='MW',goal='decrease')])]
        composer.set_context(batch_features([encode(r) for r in rows], 'cpu'))
        scale, shift = composer.coefficients(0)
        torch.testing.assert_close(scale[0,:8], scale[1,:8])
        assert not torch.allclose(scale[0,16:], scale[1,16:])
        assert not torch.allclose(shift[0,16:], shift[1,16:])
        assert not torch.allclose(scale[0,:8], scale[2,:8])
        assert not torch.count_nonzero(shift[:,:16])
        assert not torch.count_nonzero(scale[:,8:16])
