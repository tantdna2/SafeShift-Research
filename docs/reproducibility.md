# Three levels of reproducibility

## 1 · Aggregate replay

From the checkout root, regenerate the chart and compare it with the committed version.

```shell
python -B -m scripts.render_capture
python -B -m scripts.render_capture --check
python -B -m scripts.verify_public_results
```

The first command writes [capture.svg](../assets/figures/capture.svg) from [376 stored points](../results/ct2/curve.csv). Verification checks file hashes, supports, seed means, budgets, selected curve values, documentation links and headline tables. A hash mismatch calls for investigation against the pinned source. Do not refresh hashes just to silence a failure.

## 2 · Synthetic execution

```shell
python -B -m examples.unified_queue
python -B -m scripts.demo_cpu
python -B -m scripts.demo_triage_cpu --budget 3 --tie-seed public-demo
```

The first command starts from six invented focal predictions and three mock peer answers, uses real unified ordering and returns two sealed selections (F, B). It avoids ground truth. The other commands illustrate historical CPU evaluation and triage. The older triage example does not implement Composite H2. Try [Studio](studio.md) independently. The presets do not consume the six-case queue.

## 3 · Restricted verification and replay

An authorized custodian would need the frozen data manifest, split, ground truth, all product projections, five Qwen3 raw archives, both lineage audits, exact environment and original receipts. Match the [source manifest](../results/manifest.json) and [config](../configs/analysis/ct2_composite_recalculation.v1.json) before any replay. The upstream runner retains its Windows drive constraints. This bundle supplies no private inputs or run grants.

Use the original source revision and controlled environment for a separately approved replay. Verify all seals, preserve invalid/error rows, reconstruct unified scores, select queues before joining ground truth, then compare per-seed integer counts, actual calls, slots, queue seals and the six-way decomposition. Escalate any mismatch. These steps describe the verification contract only. The release checks do not run inference or rebuild the scientific cohort.
