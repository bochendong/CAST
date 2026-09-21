# Main experiment identity

| Configuration | Composition | Training exposure | Role |
|---|---|---|---|
| `mosa.json` | Request-conditioned | One pass, 16,283 updates | Abstract and matched internal comparisons |
| `mosa_fixed.json` | Fixed shared/private activation | One pass, 16,283 updates | First phase of the extended configuration |
| `mosa_fixed_extended.json` | Fixed shared/private activation | Three passes total, 48,849 updates | External comparisons; development-selected update 40,708 |
| `joint.json` | One shared rank-16 adapter | Same joint one-pass stream | Matched Joint comparison |
| `specialist_denovo.json` | One rank-16 adapter | Only generation rows from the joint stream | Generation specialist |
| `specialist_edit.json` | One rank-16 adapter | Only editing rows from the joint stream | Editing specialist |

MOSA stores three rank-eight branches; a request activates shared plus its task-private branch. All 24 rank dimensions are computed before routing. The conditioned model also trains 377,984 controller parameters. The fixed and conditioned settings share the branch layout but **do not use the same checkpoint or training budget in the main external and internal tables**.

At the reference one-pass endpoint, the manuscript reports rounded strict success of 52.7% / 71.5% (generation / editing), versus Joint 48.3% / 64.5% and specialists 44.2% / 69.0%. The extended fixed setting reports 59.1% / 76.6% on the main test panels. These are existing manuscript results, not measurements produced by this source-release validation.

Reference training seed: 36001. MOSA also has completed one-pass repeats at 36002 and 36003, with the same frozen data order and decoding protocol. Baseline comparisons in the reference table should not be interpreted as multi-seed baseline averages.

The editing comparisons with published external reference numbers use different source requests. Preserve that distinction when reusing the numbers. The repaired Graph DiT result is a 100-epoch diagnostic, not a converged external reference.

The release keeps the main model, baselines, and extended setting needed to interpret the paper. Historical ablation runners, failed attempts, account-specific scheduling and unrelated projects are omitted; their original research records are preserved separately.
