# Reproducing the CAST results

## Check the main success rates

Run `python scripts/check_results.py` from the repository root with Python 3.11 or later. It reads [the per-seed counts](endpoints.csv) and [the model definitions](model_map.json), checks the run and request counts, and prints the two success columns from Table 3. The numbers come from saved evaluations. This check requires neither a GPU nor the model weights.

## Paired analyses

The [analysis scripts](../analysis/) show how we computed the paired comparisons. The aggregate counts in this repository cannot recover the outcome of each request. The original per-request inputs are not distributed with the code.

For example, `contrasts.py` reads `generation_paired.csv` from the script directory. To run a script on compatible records, copy it and its required input files into a working directory. Some scripts write derived files there. We used Python 3.12 and NumPy 1.26.4 for the numerical checks.

| Question | Script | Manuscript |
| --- | --- | --- |
| How much does each adapter gain over its specialist? | `transfer_plot.py` | Figure 3 |
| How sensitive are the results to thresholds and scaffold retention? | `sweep.py` | Figure 4 |
| How do paired differences vary by task? | `contrasts.py`, `paired_edits.py` | Tables 4 and 5 |
| How often are structures new and how much do properties change? | `chemical_analysis.py` | Tables 6 and 7 |
| Does one editing task explain the gain? | `task_sensitivity.py` | Section S4.4 |
| How does CAST compare with MTL-LoRA after one pass? | `compare_mtl.py` | Section S6 |

The manuscript contains the final figure layouts. Plotting scripts illustrate the underlying comparisons. Historical labels in the data include `mosa` for CAST and `dense` for Joint-24. Use the [model map](model_map.json) to match them to the paper.

## Repeat training or prediction

Follow the [input checklist](data.md) before using the [training and evaluation commands](../README.md#training-and-evaluation). Matching the published runs requires the original input order, initialization and model artifacts. See the [experiment guide](experiments.md) for the checkpoint steps and the differences between single-task and joint training.
