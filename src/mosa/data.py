# Adapted for the CAST journal reproduction package, December 2026.
"""Freeze the balanced training stream before changing physical batch size."""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from .indexed import IndexedChatDataset, TaskBalancedSampler


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare(release, output, *, seed=36001, quota=81415):
    """Retain the exact balanced sampler prefix, without pre-truncating buckets."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    identities = json.loads((Path(__file__).with_name('inputs.json')).read_text())
    for name,entry in identities['shards'].items():
        f = Path(release)/name
        if sha256(f) != entry['sha256'] or sha256(f.with_suffix('.idx')) != entry['index_sha256']:
            raise ValueError('Unexpected source shard or index: ' + name)
    dataset = IndexedChatDataset(Path(release), tokenizer=None, max_length=448)
    sampler = TaskBalancedSampler(dataset, seed, batch_size=1)
    if quota > sampler.per_bucket:
        raise ValueError('The release has fewer rows than the requested quota')
    order = np.asarray(list(itertools.islice(iter(sampler), quota * 13)), dtype=np.int64)
    output.mkdir(parents=True)
    np.save(output / 'order.npy', order)
    if sha256(output / 'order.npy') != identities['first_order']:
        raise ValueError('Balanced prefix differs from the recorded order')
    with (output / 'train.jsonl').open('w') as handle:
        for index in order:
            handle.write(json.dumps(dataset._row(int(index)), separators=(',', ':')) + '\n')
    manifest = dict(seed=seed, quota_per_bucket=quota, rows=len(order),
                    bucket_order=sampler.keys, sampler_batch_size=1,
                    source_shards={str(p.relative_to(release)): sha256(p) for p in dataset.paths},
                    order_sha256=sha256(output / 'order.npy'),
                    train_sha256=sha256(output / 'train.jsonl'))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest
