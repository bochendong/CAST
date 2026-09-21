# MOSA

Source code accompanying **MOSA: Molecular Subspace Assembly for Unified Molecular Generation and Editing**. This repository is prepared for anonymous review.

MOSA uses a frozen Qwen2.5-VL-7B-Instruct backbone with shared and task-specific low-rank branches. Property conditions compose the shared branch; the source molecule and requested properties modulate the editing branch. Inputs and outputs are text, with molecules represented as SMILES.

## Included

- The request-conditioned composer, source features, and checkpoint loading.
- Completion-only supervised training, balanced sampling, and full-state continuation.
- Raw@1 generation and strict molecular scoring, including the structural-retention threshold.
- Configurations for MOSA, its fixed-composition setting, Joint, and the two task specialists.
- Protocol and checkpoint-identity notes, example requests, and executable tests.

Historical experiment drivers and cluster-specific launchers are outside this release. The original research records remain archived. The fixed-composition setting is retained because it supplies the extended-budget external-comparison results; it is explicitly distinguished from the request-conditioned one-pass results.

## Install and check

Python 3.11 is the reference environment. Install the CUDA-enabled PyTorch build appropriate for your machine, then:

```bash
python -m pip install -e '.[model,test]'
python -m pytest -q
mosa --help
```

The model extras pin the upstream versions corresponding to the experiment environment. The original run used site-built distributions of these versions; see [Environment and reproducibility](docs/reproduction.md). GPU generation and training require a local copy of the base model and compatible adapter weights.

## Use

```bash
mosa initialize --source checkpoints/common-step-zero \
  --output checkpoints/mosa-initial --variant conditioned

mosa prepare --release data/indexed-release --output data/balanced

mosa train --base-model checkpoints/Qwen2.5-VL-7B-Instruct \
  --adapter checkpoints/mosa-initial --data data/balanced/train.jsonl \
  --config configs/mosa.json --output outputs/mosa

mosa generate --base-model checkpoints/Qwen2.5-VL-7B-Instruct \
  --adapter outputs/mosa/adapter --requests examples/requests.jsonl \
  --output outputs/predictions.jsonl

mosa score --requests examples/requests.jsonl \
  --predictions outputs/predictions.jsonl --output outputs/scores.json
```

The example requests illustrate the interface; they are not benchmark results. Generation requires model weights and is not expected to work from the source archive alone.

## Reproduction scope

This review release contains implementation, configurations, protocol documentation and tests. It does **not** bundle the full training corpus, the frozen evaluation panels, trained adapters, base-model weights, or third-party assay predictors. Therefore the complete numerical tables cannot yet be reproduced solely from this archive. [Data and artifacts](docs/data.md) specifies the required inputs and access status; [main experiments](docs/experiments.md) maps each reported result to its actual configuration and budget.

## License

The code is distributed under Apache-2.0. Qwen, RDKit, PEFT, Transformers and third-party datasets/models retain their own licenses. See [method and dependency attribution](docs/attribution.md).
