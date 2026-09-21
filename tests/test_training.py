from types import SimpleNamespace
import numpy as np
import torch
from mosa.indexed import TaskBalancedSampler
from mosa.objectives import completion_loss_sum
from mosa.training import replay_order, learning_rate


def test_per_record_loss_is_padding_and_accumulation_invariant():
    torch.manual_seed(9)
    logits = torch.randn(3, 6, 9, requires_grad=True)
    labels = torch.tensor([[-100, -100, 2, 3, 1, -100], [-100, 4, 1, 0, -100, -100], [-100, 2, 1, 8, 6, 4]])
    full = completion_loss_sum(logits, labels) / 3
    split = sum(completion_loss_sum(logits[s:s + 1], labels[s:s + 1]) for s in range(3)) / 3
    torch.testing.assert_close(full, split)
    full_gradient = torch.autograd.grad(full, logits, retain_graph=True)[0]
    split_gradient = torch.autograd.grad(split, logits)[0]
    torch.testing.assert_close(full_gradient, split_gradient)
    padded_logits = torch.cat([logits.detach(), torch.randn(3, 2, 9)], dim=1)
    padded_labels = torch.cat([labels, torch.full((3, 2), -100)], dim=1)
    torch.testing.assert_close(full.detach(), completion_loss_sum(padded_logits, padded_labels) / 3)


def test_sampler_replay_is_balanced_and_seeded():
    dataset = SimpleNamespace(bucket_indices={f'b{k:02}': list(range(k * 20, k * 20 + 17 + k)) for k in range(13)})
    first = list(TaskBalancedSampler(dataset, 36001))
    assert first == list(TaskBalancedSampler(dataset, 36001))
    assert first != list(TaskBalancedSampler(dataset, 36002))
    for position, value in enumerate(first):
        assert value in dataset.bucket_indices[f'b{position % 13:02}']
    assert len(first) == 17 * 13
    replay = replay_order(130, 36001, 3)
    assert np.array_equal(replay[:130], np.arange(130))
    for epoch in (1, 2):
        assert set(replay[epoch * 130:(epoch + 1) * 130]) == set(range(130))
        assert np.array_equal(replay[epoch * 130:(epoch + 1) * 130] % 13, np.arange(130) % 13)


def test_registered_learning_rate_phases():
    assert learning_rate(0, 1058395) == 0
    assert learning_rate(100, 1058395) == 2e-5
    assert learning_rate(16283, 1058395) == 0
    assert learning_rate(16283, 1058395, extended=True) == 5e-6
    assert learning_rate(48849, 1058395, extended=True) == 0
