# Experiment guide

Use the [claim index](../results/claims.csv) to connect each family to the thesis. All scientific findings below describe exposed TRAIN.

## Benchmark First

Compare the three sealed products as complete pipelines. The model revision identifies the upstream checkpoint. Processing determines the label product used for evaluation.

| Model | Revision | Label product |
|---|---|---|
| Qwen/Qwen3-VL-8B-Instruct | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` | Qwen3 Composite V1 |
| OpenGVLab/InternVL3_5-4B-HF | `6bd4487402110ef9889ba50eb7aefeb302526fed` | InternVL3.5 Grammar V2 |
| openbmb/MiniCPM-V-4 | `6f69a8235885be89608f3a71ffd40695b379e1e7` | MiniCPM Normalization V1 |

Accuracy divides correct labels by 3,763, including invalid responses in the denominator. Switching MiniCPM from normalized labels to strict C1 reduces valid responses from 3,763 to 3,558 and correct responses from 3,053 to 2,848. Strict C1 yields 75.68% accuracy and serves as sensitivity only. Frozen input seals are in the [benchmark configuration](../configs/analysis/full_train_benchmark.v1.json). The [metrics](../results/benchmark/metrics.csv) describe errors after processing, so differences cannot isolate model architecture.

## CT1 · Prompt and runtime evidence

[Pilot48](../results/ct1/outcomes.csv) yielded 140 valid responses across 144 arm-case pairs. E gained two exact Level01 hits over A while adding three severe false-safes. S had seven exact hits and two severe false-safes. On Development80 the exact Level01 count tied across A, D, AF and P. P's auxiliary failure criterion still failed. P returned the same final labels as A on all 80 cases. Its auxiliary failure rate exceeded the 5% limit and its Level01 recall gain was zero against a required ten percentage points. The frozen protocol kept 55 F slots as `NOT_ATTEMPTED`. Do not count them as completed calls. Different exploratory subsets cannot be pooled as a confirmatory trial.

The [runtime record](../results/ct1/runtime.csv) covers 180 calls in v10 and v13 with Efficient SDPA and zero **new** out-of-memory events. The earlier v8 failure remains part of the history. Allocation and reservation peaks are different measurements. There is no paired counterfactual for memory savings.

## CT2 · Composite recalculation

The [AUROC table](../results/ct2/auroc.csv) separates full-cohort discrimination (hazards versus normal, 0.9529) from ranking false-safes within predicted normals (0.8222). Restricting positives to severe false-safes and negatives to true normals gives 0.7675 on 14 + 2,571 records. These reference intervals assume independent records. The actual finite-queue experiment answers a different question.

In [the core grid](../results/ct2/budgets.csv), `m_cap` includes focal and peer calls. `m_used_mean` counts consumed calls. `k_cap` is the maximum number of review slots and `k_used_mean` is the mean number actually queued.

The [core grid](../results/ct2/budgets.csv) contains 79 policy/call settings at each of K = 37, 188 and 376. The two seed vectors in every row give integer capture counts in seed order 0–19. Means may be fractional. Cap, mean usage and observed call extrema are separate columns. The ledger excludes exploratory extensions including K = 1,133. The [curve](../results/ct2/curve.csv) holds dense K values for plotting.

At 4,891 calls, hash + severity ranges from 0 to 6 severe captures at K = 37 and 3 to 8 at K = 188. H2 gives 0 and 10 respectively on every seed. At K = 188 the all-hazard means are 9.20 and 18.25 out of 38 respectively. HNLO-only uses 3,763 calls and captures 4 of 14 severe cases at K = 188. Comparing it directly with H2 changes both the acquisition policy and cost.

For H3 consensus first at K = 37, a cap of 6,748 permits 6,513 actual calls in this grid. The mean is 2.70 severe captures (range 2–4). Compare policies by both cap and consumption.

## CT3 · Inspectability

The [historical engineering record](../results/ct3/verification.csv) distinguishes the 188-entry H1 metadata anchor from synthetic UI tests. This anchor serves audit provenance. It cannot stand in for an H2 queue. See the [Studio guide](studio.md) for the two demonstration modes.
