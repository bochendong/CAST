# Adapted for the CAST journal reproduction package, December 2026.
"""CAST: joint molecular generation and editing with shared and task-specific subspaces."""
import argparse
import json
from pathlib import Path


def write_new(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        handle.write(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare', help='Freeze the thirteen-bucket training prefix')
    prepare.add_argument('--release', required=True, type=Path)
    prepare.add_argument('--output', required=True, type=Path)
    init = commands.add_parser('initialize', help='Expand the common untrained rank-16 adapter')
    init.add_argument('--source', required=True, type=Path)
    init.add_argument('--output', required=True, type=Path)
    init.add_argument('--seed', type=int, default=36001)
    init.add_argument('--variant', choices=['conditioned', 'fixed', 'dense'], default='conditioned')
    train = commands.add_parser('train', help='Completion SFT with full-state checkpointing')
    for key in ('base-model', 'adapter', 'data', 'config', 'output'):
        train.add_argument('--' + key, required=True)
    train.add_argument('--resume')
    train.add_argument('--stop-after', type=int)
    generate = commands.add_parser('generate', help='Frozen sampled Raw@1 evaluation')
    for key in ('base-model', 'adapter', 'requests', 'output'):
        generate.add_argument('--' + key, required=True)
    generate.add_argument('--variant', choices=['conditioned', 'fixed', 'joint', 'specialist', 'dense'], default='conditioned')
    generate.add_argument('--seed', type=int, default=36051)
    score = commands.add_parser('score', help='Score a complete one-output-per-request file')
    for key in ('requests', 'predictions', 'output'):
        score.add_argument('--' + key, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        from .data import prepare
        result = prepare(args.release, args.output)
    elif args.command == 'initialize':
        from .model import initialize
        initialize(args.source, args.output, seed=args.seed, variant=args.variant)
        result = dict(output=str(args.output))
    elif args.command == 'train':
        from .training import train
        result = train(args.base_model, args.adapter, args.data, args.config, args.output,
                       resume=args.resume, stop_after=args.stop_after)
    else:
        from .evaluation import read_jsonl, generate, score
        from .data import sha256
        rows = read_jsonl(args.requests)
        if args.command == 'generate':
            from .raw1 import sampling_manifest
            if Path(args.output).exists() or Path(args.output + '.manifest.json').exists():
                raise FileExistsError(args.output)
            predictions = generate(args.base_model, args.adapter, rows, variant=args.variant, seed=args.seed)
            write_new(args.output, ''.join(json.dumps(p) + '\n' for p in predictions))
            result = dict(sampling=sampling_manifest(args.seed, 8), variant=args.variant,
                          requests_sha256=sha256(args.requests), predictions_sha256=sha256(args.output),
                          adapter_sha256=sha256(Path(args.adapter) / 'adapter_model.safetensors'))
            if args.variant == 'conditioned':
                result['composer_sha256'] = sha256(Path(args.adapter) / 'composer.safetensors')
            write_new(args.output + '.manifest.json', json.dumps(result, indent=2) + '\n')
        else:
            records, summary = score(rows, read_jsonl(args.predictions))
            result = dict(summary=summary, records=records, requests_sha256=sha256(args.requests),
                          predictions_sha256=sha256(args.predictions))
            write_new(args.output, json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))


if __name__ == '__main__':
    main()
