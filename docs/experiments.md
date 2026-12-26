# CAST experiment guide

## Mapping the 36 configurations to the 18 runs

| Model | File prefix | Variant | First checkpoint | Final checkpoint |
| --- | --- | --- | ---: | ---: |
| Generation specialist | denovo | specialist | 7516 | 18232 |
| Editing specialist | edit | specialist | 8768 | 21270 |
| Joint | joint | joint | 16283 | 39500 |
| Joint-24 | dense | dense | 16283 | 39500 |
| CAST-Fixed | fixed | fixed | 16283 | 39500 |
| CAST | cast | conditioned | 16283 | 39500 |

For each prefix and seed (36001, 36002, 36003), use configs/PREFIX_SEED_first.json followed by configs/PREFIX_SEED_full.json. The latter specifies a cumulative stopping step. Only the seed-specific files define these runs. The five unnumbered examples and legacy_fixed_48849.json belong to earlier experiments. See [model map](model_map.json) and [endpoint counts](endpoints.csv). Additional file 1 contains the paired one-pass outcomes for MTL-LoRA. This driver covers the six main arms.

Use the common rank-16 initialization directly for both specialists and Joint. Run `cast-mol initialize` for the three rank-24 arms with the corresponding variant and training seed. Joint-24 appends eight Kaiming-initialized down-projection rows using the seed and parameter name. All 24 directions contribute to both tasks. CAST and CAST-Fixed activate the shared eight plus the relevant private eight.

## Training order and continuation

Data seed 36001 fixes the same initial order for all runs. Training seed and data seed have different roles. NumPy default_rng with seeds 36002 and 36003 separately permutes each bucket in successive passes. The three passes define the schedule. Stop partway through the third. Specialists preserve relative order after filtering. Their first short batches finish before the restart. Reserved positions at that boundary are skipped on resume, never read as examples.

At the full endpoint each bucket contributes 197,500 records including repeats. For b buckets and effective batch size 65 the total update count is ceil(81,415 b / 65) + ceil(116,085 b / 65). Finish a partial batch at each phase boundary. Resume with the optimizer moments, step, random states and data position intact. Use a cosine schedule with initial learning rate 0.000005 and horizon 162,830 b additional records. Stop after 116,085 b additional records. The specialist streams preserve within-task order. See Supplementary Sections S2 and S4.3 for the schedule and checkpoint selection.

The environment below describes the original implementation. The later output novelty and change audit used RDKit 2024.09.6. The offline summaries in Additional file 1 need no RDKit installation.

## Environment and reproducibility

The experiment environment reported Python 3.11, PyTorch 2.12.0, Transformers 5.10.1, PEFT 0.18.1, Accelerate 1.13.0, safetensors 0.7.0, NumPy 1.26.4, RDKit 2025.09.4 and CUDA 12.6. Some distributions were site builds. The dependency pins identify upstream versions; numerical identity across builds/hardware is not assumed.

The frozen base is `Qwen/Qwen2.5-VL-7B-Instruct`, loaded as BF16 with FP32 trainable parameters. The experiment uses only its textual interface. The base model and tokenizer must be available locally; commands do not download private artifacts or silently substitute another model.

## Initialization

`cast-mol initialize` expects the common, **untrained** rank-16 PEFT adapter (alpha 32, dropout 0.05) used for matched baselines. It rejects nonzero B matrices. For CAST and CAST-Fixed, the first eight directions are shared and the remaining eight are copied into both private blocks. Joint-24 uses eight new directions instead. The resulting rank is 24 and alpha is 48. No trained baseline checkpoint is used to initialize the method. The request-conditioned controller uses the selected training seed; its output heads start at zero, making initial routing identical to the fixed setting.

The exact common step-zero adapter is an external artifact in this source-only release. Creating a different random adapter is a new run and does not reproduce the reference initialization bit for bit.

## Training

The balanced stream contains 1,058,395 records: 81,415 from each of thirteen buckets. A batch-one balanced sampler fixes the stream before choosing the physical batch. The six generation buckets cover 2–7 properties and the seven editing buckets cover 1–7. Specialists filter their own records from that same stream.

The effective batch is 65, maximum length 448, and physical batch 13 (rank 16, five accumulation steps) or 65 (rank 24). Training minimizes the mean of the per-record mean completion-token negative log likelihood; prompt and padding tokens are excluded. AdamW uses peak learning rate 2e-5, weight decay 0.01 and gradient clipping 1. The one-pass schedule has linear warmup and decay with warmup fraction 6500/1058395. The separation term is mean squared row cosine between shared and each private A block, weighted by 0.01 with a 100-update ramp.

The portable data loader tokenizes the frozen rows on demand, whereas the original cluster runtime used a verified token cache. Tokenization, prompt masking, row order, completion loss and adapter computation are retained. Throughput may differ. The refactored training driver has not rerun the complete 7B training campaign; passing its tests is not a new reproduction of paper scores.

Complete checkpoints include adapter/controller weights, optimizer, scheduler, RNG and Trainer state. Use `--resume first/checkpoint-N` to continue. `--stop-after N` stops after an optimizer update and saves a complete checkpoint. The command provides no automatic scheduler submission or deadline guarantee.

## Evaluation

Raw@1 uses one sampled output, temperature 0.8, top-p 0.95, top-k 50, repetition penalty 1.05, maximum 128 new tokens, and batch size 8. The seed is 36051 plus a mode offset (0 for generation, 100000 for editing) plus the batch start within that mode. Changing batching or reordering requests changes the sample stream.

Generation rejects assistant targets. Evaluation requires exactly one prediction for each unique `(task_mode, condition_id)` and retains invalid outputs in the denominator. The strict editing criterion checks **all original property directions against the original source** and Morgan Tanimoto similarity ≥0.65. Numerical generation tolerances live in `src/mosa/scoring.py`. Per-bucket rates and both macro and pooled rates are exported with denominators.

Scoring SA uses the RDKit contributed scorer. DRD2 and GSK3B require the pinned benchmark predictors; missing predictors cause an error. Only load trusted predictor files: the benchmark classifier format uses Python pickle.
