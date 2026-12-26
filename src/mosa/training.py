# Adapted for the CAST journal reproduction package, December 2026.
"""Portable single-device completion SFT with full-state checkpoints."""
import json
import math
from pathlib import Path
import numpy as np

from . import tokens
from .data import sha256
from .indexed import IndexedChatDataset
from .model import load_model, set_rows, separation_loss
from .objectives import StableCompletionTrainerMixin

ONE_PASS_ROWS = 1058395
ONE_PASS_STEPS = 16283
BUCKETS = [f'de_novo:{k}p' for k in range(2, 8)] + [f'edit:{k}p' for k in range(1, 8)]


def replay_order(rows, seed, epochs):
    if rows % 13 or epochs not in (1, 3):
        raise ValueError('Expected thirteen equal buckets and one or three passes')
    order = np.empty(rows * epochs, dtype=np.int64)
    order[:rows] = np.arange(rows)
    for epoch in range(1, epochs):
        rng = np.random.default_rng(seed + epoch)
        for bucket in range(13):
            order[rows * epoch + bucket:rows * (epoch + 1):13] = rng.permutation(np.arange(bucket, rows, 13))
    return order


def learning_rate(step, rows, *, extended=False):
    if extended and step >= math.ceil(rows / 65):
        progress = min((step - math.ceil(rows / 65)) * 65 / (2 * rows), 1)
        return 5e-6 * (1 + math.cos(math.pi * progress)) / 2
    progress = min(step * 65 / rows, 1)
    warmup = 6500 / ONE_PASS_ROWS
    factor = progress / warmup if progress < warmup else max(0, (1 - progress) / (1 - warmup))
    return 2e-5 * factor


def full_order(mode, seed=36001):
    """Return indices in the task-filtered first pass, with never-read resume slots."""
    sequence = replay_order(ONE_PASS_ROWS, seed, 3)[:39500 * 65]
    if mode == "both":
        return sequence
    if mode not in ("edit", "de_novo"):
        raise ValueError(mode)
    is_gen = mode == "de_novo"
    n, start = (6, 0) if is_gen else (7, 6)
    filtered = sequence[(sequence % 13 < 6) == is_gen]
    local = (filtered // 13) * n + (filtered % 13 - start)
    anchor = 81415 * n
    assert len(local) == 197500 * n and np.array_equal(local[:anchor], np.arange(anchor))
    # Trainer skips whole batches. Phase 1 finished with a short optimizer update.
    return np.concatenate([local[:anchor], np.full((-anchor) % 65, -1, dtype="int64"), local[anchor:]])


class OrderedRecords(IndexedChatDataset):
    def __init__(self, path, tokenizer, *, mode='both', epochs=1, seed=36001):
        self.tokenizer, self.max_length = tokenizer, 448
        path = Path(path)
        offsets = []
        counts = {}
        with path.open('rb') as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                row = json.loads(line)
                key = f"{row['task_mode']}:{row['property_count']}p"
                counts[key] = counts.get(key, 0) + 1
                if key != BUCKETS[(sum(counts.values()) - 1) % 13]:
                    raise ValueError("Training file is not in canonical bucket order")
                if mode == 'both' or row['task_mode'] == mode:
                    offsets.append(offset)
        expected = {**{f'de_novo:{k}p': 81415 for k in range(2, 8)},
                    **{f'edit:{k}p': 81415 for k in range(1, 8)}}
        if counts != expected:
            raise ValueError('Input must be the frozen 1,058,395-row balanced training prefix')
        self.paths = [path]
        self.indices = [np.asarray(offsets, dtype=np.uint64)]
        self.cumulative = [0, len(offsets)]
        self._handles = {}
        self.first_pass_rows = len(offsets)
        self.order = full_order(mode, seed) if epochs == 3 else np.arange(len(offsets))

    def __len__(self):
        return len(self.order)

    def _row(self, index):
        pos = int(self.order[index])
        if pos < 0:
            raise RuntimeError('Read a completed phase boundary during resume')
        return super()._row(pos)

    def __getitem__(self, index):
        item = super().__getitem__(index)
        row = self._row(index)
        item['_row'] = {k: row[k] for k in ('task_mode', 'messages')}
        item['_position'] = index
        return item


class Collator:
    def __init__(self, tokenizer):
        self.base = tokens.CompletionCollator(tokenizer)

    def __call__(self, records):
        batch = self.base(records)
        batch['_rows'] = [r['_row'] for r in records]
        batch['_positions'] = [r['_position'] for r in records]
        return batch


def train(base_model, adapter, data, config_path, output, *, resume=None, stop_after=None):
    import torch
    import transformers
    from .composer import load_composer
    cfg = json.loads(Path(config_path).read_text())
    physical = cfg['physical_batch']
    if physical not in (5, 13, 65) or cfg['effective_batch'] != 65:
        raise ValueError('The registered effective batch is 65')
    extended = cfg['epochs'] == 3
    if cfg['epochs'] not in (1,3) or (extended and resume is None):
        raise ValueError('Continuation requires a completed first phase')
    anchor = math.ceil(81415 * {'both':13, 'edit':7, 'de_novo':6}[cfg['mode']] / 65)
    # The three-pass replay defines the cosine horizon, not the stopping point.
    if resume:
        resume = str(Path(resume).resolve())
        required = ['optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'trainer_state.json']
        if cfg['variant'] == 'conditioned':
            required += ['composer.safetensors', 'composer_config.json']
        for name in required:
            if not (Path(resume) / name).is_file():
                raise ValueError('Full-state resume is missing ' + name)
        step = json.loads((Path(resume) / 'trainer_state.json').read_text())['global_step']
        if step >= cfg['target_steps'] or (extended and step < anchor):
            raise ValueError('Extended training starts after the complete first pass')
    else:
        step = 0
    output = Path(output)
    manifest = dict(config=cfg, training_file_sha256=sha256(data))
    if resume:
        origin = json.loads((Path(resume).parent / 'run_manifest.json').read_text())
        for field in ('seed','data_seed','mode','variant','lora_rank','physical_batch','effective_batch','separation_lambda'):
            if origin['config'][field] != cfg[field]:
                raise ValueError('Checkpoint configuration differs: ' + field)
        if origin['training_file_sha256'] != manifest['training_file_sha256']:
            raise ValueError('Checkpoint training file differs')
    manifest_path = output / 'run_manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('Refusing to change the data or configuration of an existing run')
        if resume is None:
            raise ValueError('Existing run: specify its complete checkpoint with --resume')
    elif output.exists() and any(output.iterdir()):
        raise ValueError('Choose an empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    model, tokenizer = load_model(base_model, resume or adapter, variant=cfg['variant'],
                                  training=True, seed=cfg['seed'])
    if model.peft_config["default"].r != cfg["lora_rank"]:
        raise ValueError("Unexpected adapter rank")
    dataset = OrderedRecords(data, tokenizer, mode=cfg['mode'], epochs=cfg['epochs'], seed=cfg['data_seed'])
    total_steps = math.ceil(len(dataset) / 65)
    first_pass_rows = dataset.first_pass_rows
    if total_steps != cfg['target_steps']:
        raise ValueError('Training data exposure differs from the registered budget')

    class Trainer(StableCompletionTrainerMixin, transformers.Trainer):
        def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
            checkpoint = resume_from_checkpoint
            super()._load_from_checkpoint(checkpoint, model=model)
            if cfg['variant'] == 'conditioned':
                load_composer(model if model is not None else self.model, checkpoint)

        def _get_train_sampler(self, train_dataset=None):
            return torch.utils.data.SequentialSampler(self.train_dataset)

        def create_scheduler(self, num_training_steps, optimizer=None):
            if self.lr_scheduler is None:
                self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                    optimizer if optimizer is not None else self.optimizer,
                    lambda s: learning_rate(s, first_pass_rows, extended=extended) / 2e-5)
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            rows, positions = inputs.pop('_rows'), inputs.pop('_positions')
            if not getattr(self, '_stream_checked', False):
                first = self.state.global_step * 65
                if positions != list(range(first, first + len(rows))):
                    raise ValueError('Resume data position does not match the checkpoint')
                self._stream_checked = True
            set_rows(model, rows)
            loss, result = super().compute_loss(model, inputs, True, num_items_in_batch)
            if cfg['separation_lambda']:
                denominator = int(num_items_in_batch or len(rows))
                accumulation = self.current_gradient_accumulation_steps if model.training else 1
                coefficient = cfg['separation_lambda'] * min((self.state.global_step + 1) / 100, 1)
                loss = loss + coefficient * separation_loss(model) * len(rows) * accumulation / denominator
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training objective')
            return (loss, result) if return_outputs else loss

    class Checkpoints(transformers.TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            if extended:
                # A declared phase change preserves Adam, RNG and global step.
                if state.global_step != step or trainer.lr_scheduler.last_epoch != step:
                    raise RuntimeError("Scheduler or checkpoint step differs")
                states = trainer.optimizer.state
                if not states or {int(v["step"]) for v in states.values()} != {step}:
                    raise RuntimeError("AdamW updates were not restored")
                rate = learning_rate(state.global_step, first_pass_rows, extended=True)
                for group in trainer.optimizer.param_groups:
                    group['lr'] = rate
                trainer.lr_scheduler._last_lr = [rate] * len(trainer.optimizer.param_groups)

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                raise FloatingPointError('Nonfinite or missing gradients')

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step in cfg['checkpoint_steps'] or state.global_step == total_steps:
                control.should_save = True
            if stop_after is not None and state.global_step >= stop_after:
                control.should_save = True
                control.should_training_stop = True
            return control

    args = transformers.TrainingArguments(
        output_dir=str(output), max_steps=total_steps, num_train_epochs=1,
        per_device_train_batch_size=physical, gradient_accumulation_steps=65 // physical,
        learning_rate=2e-5, weight_decay=.01, max_grad_norm=1,
        save_strategy='steps', save_steps=500, save_total_limit=None,
        logging_steps=25, logging_nan_inf_filter=False, bf16=True,
        gradient_checkpointing=True, optim='adamw_torch', report_to=[],
        remove_unused_columns=False, seed=cfg['seed'], data_seed=cfg['seed'],
        dataloader_num_workers=0, dataloader_drop_last=False, disable_tqdm=True)
    trainer = Trainer(model=model, args=args, train_dataset=dataset,
                      data_collator=Collator(tokenizer), callbacks=[Checkpoints()])
    trainer.train(resume_from_checkpoint=resume)
    actual = trainer.state.global_step
    checkpoint = output / f'checkpoint-{actual}'
    for name in ('optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'trainer_state.json'):
        if not (checkpoint / name).is_file():
            raise RuntimeError('Incomplete checkpoint: ' + name)
    if cfg['variant'] == 'conditioned':
        if not (checkpoint / 'composer.safetensors').is_file():
            raise RuntimeError('Composer weights missing from checkpoint')
    if actual == total_steps:
        trainer.save_model(str(output / 'adapter'))
    status = dict(step=actual, target_steps=total_steps, complete=actual == total_steps)
    (output / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
    return status
