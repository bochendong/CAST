"""Opt-in single-device, per-record completion loss for physical batch changes."""
from contextlib import contextmanager


@contextmanager
def stable_training_attention():
    # Keep this active through checkpoint recomputation in backward as well.
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                     SDPBackend.MATH]):
        yield


def completion_loss_sum(logits, labels):
    """Sum the mean supervised next-token loss of each record, excluding padding."""
    import torch
    targets = labels[:, 1:]
    valid = targets.ne(-100)
    counts = valid.sum(dim=1)
    if not bool(counts.gt(0).all()):
        raise ValueError('Each record must have at least one supervised next token')
    losses = torch.nn.functional.cross_entropy(
        logits[:, :-1][valid].float(), targets[valid], reduction='none')
    weights = counts.float().reciprocal()[:, None].expand_as(targets)[valid]
    return (losses * weights).sum()


class StableCompletionTrainerMixin:
    """Preserve mean-per-record objective for full and partial accumulation groups.

    Trainer divides by current_gradient_accumulation_steps when loss kwargs are
    disabled. Compensate exactly once; the shared denominator is record count
    across the entire optimizer update, including a short final microbatch.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.args.world_size != 1 or self.args.n_gpu > 1:
            raise ValueError('Stable per-record SFT currently requires one device')
        self.model_accepts_loss_kwargs = False

    def _get_num_items_in_batch(self, batch_samples, device):
        return sum(int(batch['labels'].shape[0]) for batch in batch_samples) or None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = dict(inputs)
        labels = inputs.pop('labels')
        outputs = model(**inputs)
        records = int(num_items_in_batch or labels.shape[0])
        accumulation = self.current_gradient_accumulation_steps if model.training else 1
        loss = completion_loss_sum(outputs.logits, labels) * (accumulation / records)
        return (loss, outputs) if return_outputs else loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        with stable_training_attention():
            return super().training_step(model, inputs, num_items_in_batch)
