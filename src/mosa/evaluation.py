"""One prediction per request, strict scoring, and explicit denominators."""
import json
from pathlib import Path
from collections import defaultdict
from . import protocol, raw1
from .scoring import (score_response, score_property, prompt_payload, property_count,
                      PINNED_ORACLE_ENVS, configured_oracle_provenance)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def require_properties(rows, predictions=None):
    required = {c['property'] for row in rows for c in prompt_payload(row)['conditions']}
    missing = (required & set(PINNED_ORACLE_ENVS)) - set(configured_oracle_provenance())
    if missing:
        raise ValueError('Pinned assay models are required for ' + ', '.join(sorted(missing)))
    for i, row in enumerate(rows):
        payload = prompt_payload(row)
        molecules = [payload['source']] if row['task_mode'] == 'edit' else []
        if predictions is not None:
            parsed = protocol.parse_response(predictions[i]['raw'], row['task_mode'])
            if parsed['valid']:
                molecules.append(parsed['smiles'])
        for molecule in molecules:
            for condition in payload['conditions']:
                if score_property(molecule, condition['property']) is None:
                    raise ValueError('Unavailable property scorer: ' + condition['property'])


def score(rows, predictions):
    raw1.require_exact_requests(predictions, rows)
    by_id = {raw1.request_key(p): p for p in predictions}
    predictions = [by_id[raw1.request_key(row)] for row in rows]
    require_properties(rows, predictions)
    records, buckets = [], defaultdict(list)
    for row, prediction in zip(rows, predictions):
        reward, details = score_response(row, prediction['raw'])
        record = dict(condition_id=raw1.request_key(row)[1], task_mode=row['task_mode'],
                      property_count=property_count(row), raw=prediction['raw'], reward=reward, **details)
        records.append(record)
        key = str(property_count(row)) + 'p' if row['task_mode'] == 'de_novo' else (row.get('task_key') or protocol.task_key(prompt_payload(row)['conditions']))
        buckets[row['task_mode'] + ':' + key].append(record)

    def summarize(items):
        return dict(n=len(items), strict=sum(bool(r['strict']) for r in items),
                    strict_rate=sum(bool(r['strict']) for r in items) / len(items),
                    valid_rate=sum(bool(r['valid']) for r in items) / len(items))

    groups = {key: summarize(items) for key, items in sorted(buckets.items())}
    summary = dict(buckets=groups, modes={})
    for mode in ('de_novo', 'edit'):
        items = [r for r in records if r['task_mode'] == mode]
        group_values = [v for k, v in groups.items() if k.startswith(mode + ':')]
        if items:
            summary['modes'][mode] = dict(**summarize(items), macro_strict_rate=sum(v['strict_rate'] for v in group_values) / len(group_values))
    return records, summary


def generate(base_model, adapter, rows, *, variant='conditioned', seed=36051):
    from .model import load_model, set_rows
    raw1.require_exact_requests(rows, rows)
    require_properties(rows)
    model, tokenizer = load_model(base_model, adapter, variant=variant)
    result = []
    for mode, offset in raw1.MODE_OFFSETS.items():
        subset = [r for r in rows if r['task_mode'] == mode]
        texts = raw1.generate_texts(model, tokenizer, subset, seed=seed, batch_size=8,
                                    mode_offset=offset, before_batch=lambda b: set_rows(model, b))
        result.extend(dict(condition_id=raw1.request_key(r)[1], task_mode=mode, raw=t)
                      for r, t in zip(subset, texts))
    return result
