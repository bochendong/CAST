# Inputs and dependencies

- The base model and tokenizer are available from [Qwen](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct).
- The generation source is [PubChem](https://pubchem.ncbi.nlm.nih.gov/). The editing data are described in [MolEditRL](https://arxiv.org/abs/2505.20131). These source references do not reconstruct the indexed training stream or the ordered evaluation panels.
- [predictor_identity.json](predictor_identity.json) identifies the classifier files used for scoring. The training and evaluation panels, the common initialization, the fitted weights and the predictors are external dependencies. These materials are absent from this archive.
- The reference SHA-256 digests for the ordered generation and editing request files are `65814c3bca400832df1ef7fad47262a98a73c10bbd1961dd3f9de69191608334` and `2514209214e72bb98835cc6c04432c0cff0f7906c1a543aafd5cbbff35b81272` respectively. Additional file 1 contains the training index and row-selection digests in chemical_manifest.json.

## Input format

Each request has a unique `condition_id`, `task_mode` (`de_novo` or `edit`), and `messages`. There is exactly one user message, containing JSON with `source` and `conditions`. Generation uses `source: "<EMPTY>"` and numerical `{"around": value}` goals. Editing supplies source SMILES and `increase`/`decrease` goals. Training adds one assistant message in the exact response format. Inference must not include that assistant target.

The indexed instruction release has `de_novo/*.jsonl` and `edit/*.jsonl`, sorted by filename within each mode. Each shard has a matching `.idx` file containing little-endian uint64 byte offsets. Records include `property_count` and three training messages. Preparation checks all thirteen buckets and emits the fixed balanced prefix plus a SHA-256 manifest. Upstream row order, shard names and index files affect identity and must be preserved.

Assay predictor paths are supplied locally through `SUCC_DRD2_ORACLE_PATH` and `SUCC_GSK3B_ORACLE_PATH`. Do not include those files in a redistribution without checking their licensing. The scorer records their content hashes when configured.

## Checking identity

[inputs.json](inputs.json) gives both digests for each of the 256 source shards, development-panel digests, bucket order, and SHA-256 digests for the first selection and replay arrays saved by NumPy. The same manifest ships with the Python module. Preparation verifies shard and offset digests before sampling and checks order.npy after selection. The separate local data archive holds the ordered panels and source_rows.npy. Row numbers and hashes alone cannot reconstruct source molecules or assistant targets. Obtain the original indexed data before running training.
