# Data and artifact requirements

## Available in this release

Source code, six main experiment configurations, illustrative input requests, tests, and protocol/identity notes. There are no claimed generated results among the examples.

## Required external artifacts

| Artifact | Required for | Status in this archive |
|---|---|---|
| Qwen2.5-VL-7B-Instruct weights and tokenizer | Training and generation | Obtain from the upstream Qwen release under its license |
| Indexed instruction release | Rebuilding the balanced training prefix | Not bundled |
| Common rank-16 step-zero adapter | Exact matched initialization | Not bundled |
| Trained PEFT adapters and composer tensors | Paper checkpoint inference | Not bundled |
| Frozen 6,000 generation / 5,000 editing requests | Paper main evaluation | Not bundled |
| Independent development requests | Extended checkpoint selection | Not bundled |
| Pinned DRD2/GSK3B classifier files | The corresponding editing tasks | Not bundled; retain upstream licenses |

An artifact is not publicly available merely because its loader is included here. This page lists current release scope rather than promising unverified downloads.

## Input format

Each request has a unique `condition_id`, `task_mode` (`de_novo` or `edit`), and `messages`. There is exactly one user message, containing JSON with `source` and `conditions`. Generation uses `source: "<EMPTY>"` and numerical `{"around": value}` goals. Editing supplies source SMILES and `increase`/`decrease` goals. Training adds one assistant message in the exact response format. Inference must not include that assistant target.

The indexed instruction release has `de_novo/*.jsonl` and `edit/*.jsonl`, sorted by filename within each mode. Each shard has a matching `.idx` file containing little-endian uint64 byte offsets. Records include `property_count` and three training messages. Preparation checks all thirteen buckets and emits the fixed balanced prefix plus a SHA-256 manifest. Upstream row order, shard names and index files affect identity and must be preserved.

Assay predictor paths are supplied locally through `SUCC_DRD2_ORACLE_PATH` and `SUCC_GSK3B_ORACLE_PATH`. Do not include those files in a redistribution without checking their licensing. The scorer records their content hashes when configured.
