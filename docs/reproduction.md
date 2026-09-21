# Environment and reproducibility

The experiment environment reported Python 3.11, PyTorch 2.12.0, Transformers 5.10.1, PEFT 0.18.1, Accelerate 1.13.0, safetensors 0.7.0, NumPy 1.26.4, RDKit 2025.09.4 and CUDA 12.6. Some distributions were site builds. The dependency pins identify upstream versions; numerical identity across builds/hardware is not assumed.

The frozen base is `Qwen/Qwen2.5-VL-7B-Instruct`, loaded as BF16 with FP32 trainable parameters. The experiment uses only its textual interface. The base model and tokenizer must be available locally; commands do not download private artifacts or silently substitute another model.

## Initialization

`mosa initialize` expects the common, **untrained** rank-16 PEFT adapter (alpha 32, dropout 0.05) used for matched baselines. It rejects nonzero B matrices. Shared ranks 0:8 are retained, and ranks 8:16 are copied into both private blocks. The resulting rank is 24 and alpha is 48. No trained baseline checkpoint is used to initialize the method. The request-conditioned controller uses the selected training seed; its output heads start at zero, making initial routing identical to the fixed setting.

The exact common step-zero adapter is an external artifact in this source-only release. Creating a different random adapter is a new run and does not reproduce the reference initialization bit for bit.

## Training

The balanced stream contains 1,058,395 records: 81,415 from each of thirteen buckets. A batch-one balanced sampler fixes the stream before choosing the physical batch. The six generation buckets cover 2–7 properties and the seven editing buckets cover 1–7. Specialists filter their own records from that same stream.

The effective batch is 65, maximum length 448, and reference physical batch 65. Training minimizes the mean of the per-record mean completion-token negative log likelihood; prompt and padding tokens are excluded. AdamW uses peak learning rate 2e-5, weight decay 0.01 and gradient clipping 1. The one-pass schedule has linear warmup and decay with warmup fraction 6500/1058395. The separation term is mean squared row cosine between shared and each private A block, weighted by 0.01 with a 100-update ramp.

The portable data loader tokenizes the frozen rows on demand, whereas the original cluster runtime used a verified token cache. Tokenization, prompt masking, row order, completion loss and adapter computation are retained. Throughput may differ. The refactored training driver has not rerun the complete 7B training campaign; passing its tests is not a new reproduction of paper scores.

Complete checkpoints include adapter/controller weights, optimizer, scheduler, RNG and Trainer state. Use `--resume outputs/mosa/checkpoint-N` to continue. `--stop-after N` stops after an optimizer update and saves a complete checkpoint. The command provides no automatic scheduler submission or deadline guarantee.

For the fixed extended setting, first complete `configs/mosa_fixed.json`. Resume its full checkpoint into a new output directory with `configs/mosa_fixed_extended.json`. The added phase preserves Adam moments and RNG, replays the same records with seeded within-bucket permutations, and uses cosine decay from 5e-6 over 32,566 additional updates. The full run reaches update 48,849; the paper selects update 40,708 by development performance. Do not select a checkpoint using final-test scores.

## Evaluation

Raw@1 uses one sampled output, temperature 0.8, top-p 0.95, top-k 50, repetition penalty 1.05, maximum 128 new tokens, and batch size 8. The seed is 36051 plus a mode offset (0 for generation, 100000 for editing) plus the batch start within that mode. Changing batching or reordering requests changes the sample stream.

Generation rejects assistant targets. Evaluation requires exactly one prediction for each unique `(task_mode, condition_id)` and retains invalid outputs in the denominator. The strict editing criterion checks **all original property directions against the original source** and Morgan Tanimoto similarity ≥0.65. Numerical generation tolerances live in `src/mosa/scoring.py`. Per-bucket rates and both macro and pooled rates are exported with denominators.

Scoring SA uses the RDKit contributed scorer. DRD2 and GSK3B require the pinned benchmark predictors; missing predictors cause an error. Only load trusted predictor files: the benchmark classifier format uses Python pickle.
