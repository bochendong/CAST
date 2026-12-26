# CAST

**Conditional Adaptation with Shared and Task-Specific Subspaces**

Code for *A Unified Framework for Molecular Design through Joint Generation and Editing*.

CAST trains one adapter to generate molecules from property targets and to edit an existing molecule while preserving its structure. Each request activates eight shared directions and eight task-specific directions. A property controller scales the shared features. An editing controller uses the source fingerprint and the requested changes to scale and shift the private editing features.

## Check the main results

From the repository root, run the following command with Python 3.11 or later. It uses only the standard library and the included counts.

```bash
python scripts/check_results.py
```

Strict success on 6,000 generation requests and 5,000 editing requests per seed, expressed as mean ± sample standard deviation across three seeds (Table 3).

| Model | Generation (%) | Editing (%) |
| --- | ---: | ---: |
| Generation specialist | 52.41 ± 0.55 | — |
| Editing specialist | — | 74.75 ± 0.13 |
| Joint | 57.23 ± 0.63 | 68.64 ± 0.23 |
| Joint-24 | 59.41 ± 0.24 | 71.84 ± 0.56 |
| CAST-Fixed | 59.59 ± 0.60 | 75.89 ± 0.36 |
| CAST | 60.32 ± 0.16 | 76.97 ± 0.06 |

The six models use the same frozen backbone and matched training exposure per task. The joint models reached 39,500 updates. The generation and editing specialists reached 18,232 and 21,270 updates, respectively. The [experiment guide](docs/experiments.md) maps all 36 phase configurations to the 18 runs.

## What is included

- [Source code](src/mosa/) for the controllers, training, generation and scoring, with [tests](tests/) and [example requests](examples/requests.jsonl).
- [Reproduction guide](docs/reproduction.md) for the saved results and [paired analysis scripts](analysis/). The repository includes aggregate counts for Table 3. Paired analyses require individual predictions or outcomes, which are not distributed with the code.
- [Data and model requirements](docs/data.md), including input checksums and upstream sources. The indexed training corpus, ordered panels, raw model outputs, adapters, controller weights and third-party predictors are outside this repository.

## Install and check

Python 3.11 is the reference environment. Install the CUDA-enabled PyTorch build appropriate for your machine, then:

```bash
git clone https://github.com/bochendong/CAST.git
cd CAST
python -m pip install -e '.[model,test]'
python -m pytest -q
cast-mol --help
```

The Python module and original command remain available as `mosa` for checkpoint and script compatibility. The [experiment guide](docs/experiments.md) lists dependency versions and initialization rules.

## Training and evaluation

Use the original indexed corpus, common untrained adapter, local Qwen model and ordered test requests described in [Inputs](docs/data.md). Replace the paths below with those locations. Use fresh output paths. The first checkpoint must include optimizer and scheduler state. Model-only exports are suitable for inference.

```bash
cast-mol prepare --release indexed --output balanced
cast-mol initialize --source common16 --variant conditioned --seed 36001 --output cast-init
cast-mol train --base-model Qwen --adapter cast-init --data balanced/train.jsonl --config configs/cast_36001_first.json --output first
cast-mol train --base-model Qwen --adapter cast-init --data balanced/train.jsonl --config configs/cast_36001_full.json --resume first/checkpoint-16283 --output full
for mode in de_novo edit; do
  cast-mol generate --variant conditioned --base-model Qwen --adapter full/adapter --requests "panels/test_${mode}.jsonl" --output "${mode}.jsonl"
  cast-mol score --requests "panels/test_${mode}.jsonl" --predictions "${mode}.jsonl" --output "${mode}.scores.json"
done
```

Use the [run table](docs/experiments.md) for other seeds, variants, initialization rules and resume steps. For a specialist evaluate only its own mode. Editing requires both trusted classifier files. The example prompts are for interface checks only. The tests cover the registered replay hash, exposure, learning rates, synthetic controller behavior, adapter expansion and checkpoint serialization. The complete GPU training campaign has not been rerun with this portable driver.

## License

The source implementation uses Apache-2.0. See [LICENSE](LICENSE) and [attribution](docs/attribution.md). Dependencies, model weights and datasets retain their respective terms.
