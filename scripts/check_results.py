"""Recompute strict success rates in Table 3 from the 18 full-checkpoint runs."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev


def summarize(root):
    specs = json.loads((root / 'docs/model_map.json').read_text())
    with (root / 'docs/endpoints.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    by_run = {(row['model'], int(row['seed'])): row for row in rows}
    expected = {(spec['csv_label'], seed) for spec in specs for seed in spec['training_seeds']}
    if set(by_run) != expected or len(rows) != len(expected) or len(expected) != 18:
        raise ValueError('Expected one row per model and seed for all 18 runs')

    for spec in specs:
        label = spec['csv_label']
        rates = {'generation': [], 'editing': []}
        for seed in spec['training_seeds']:
            row = by_run[label, seed]
            if (row['status'] != 'complete' or int(row['updates']) != spec['full_updates']
                    or int(row['training_examples']) != spec['full_training_examples']):
                raise ValueError(f'Unexpected training exposure for {label} and seed {seed}')
            for task, total in [('generation', 6000), ('editing', 5000)]:
                n = row[task + '_requests']
                hits = row[task + '_strict_successes']
                pct = row[task + '_strict_pct']
                if (label, task) in [('edit', 'generation'), ('denovo', 'editing')]:
                    if n or hits or pct:
                        raise ValueError(f'Unexpected {task} results for {label}')
                    continue
                if int(n) != total or not 0 <= int(hits) <= total:
                    raise ValueError(f'Invalid counts for {label}, seed {seed}, {task}')
                rate = 100 * int(hits) / total
                if not math.isclose(rate, float(pct), abs_tol=1e-9):
                    raise ValueError(f'Rate disagrees with counts for {label}, seed {seed}, {task}')
                rates[task].append(rate)
        yield spec['model'], rates


def main():
    print('| Model | Generation (%) | Editing (%) |')
    print('| --- | ---: | ---: |')
    for name, rates in summarize(Path(__file__).resolve().parents[1]):
        cells = [f'{mean(x):.2f} ± {stdev(x):.2f}' if x else '—' for x in rates.values()]
        print('|', name, '|', cells[0], '|', cells[1], '|')


if __name__ == '__main__':
    main()
