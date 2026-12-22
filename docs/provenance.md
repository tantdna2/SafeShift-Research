# Evidence and source lineage

[Scientific source](https://github.com/tantdna2/SafeShift/tree/ade132fcfbc049abcb7dd224d935104024f9c45b) · [File-level hashes](../results/manifest.json) · [Claim index](../results/claims.csv)

| Family | Selection and boundary |
|---|---|
| [Benchmark](../results/benchmark/manifest.json) | Owner-accepted Full-TRAIN results. The original source release retains `PROVISIONAL_PRE_FINAL_ADMISSION`. |
| [CT1](../results/ct1/manifest.json) | Arm counts and runtime observations from the pinned reports. No new calls. |
| [CT2](../results/ct2/manifest.json) | Composite recalculation r2, decision #227. Only unified cohort results are used for current comparisons. |
| [CT3](../results/ct3/manifest.json) | M1 metadata anchor QA and M2 V3 synthetic exports, #223. |
| [Thesis](../thesis/README.md) | The final local R03 digest identifies the reviewed text. |

The benchmark decision `OWNER_ACCEPTED_FULL_TRAIN_BENCHMARK_RESULTS` and the separate `OFFICIAL_REPORT_NOT_EXECUTED_CLOSED_BY_OWNER` state refer to different actions. The historic benchmark config still marks cross-series score compatibility unverified. Later evidence supports unified ranking only for the audited Qwen3 Composite cohort. Historical CT2-M1 code remains a dependency. Its previous scientific estimates are excluded.

The CT1 results document is dated 6 December 2026. Its text records formal Owner closure on 7 December. The CT1 manifest distinguishes the two dates.

Each group manifest records source document digests relative to the upstream commit and hashes relative to the group for its CSVs. CT2 also records the private handoff's input tables, locked result and receipt. JSON paths are locators within that result. AUROC omits historical comparisons. Budget rows join the core grid to the seed table by policy and caps. CSV hashes refer to UTF-8 file bytes. The manifest checks consistency, not source authenticity by itself.

## Packaging differences

The manifest compares both upstream and local SHA-256 for 59 selected files. Scientific calculation modules remain byte-identical. The only changed package file is `evaluation/ct3_audit.py` under `safeshift`, which confines outputs to this checkout. The M1 and M2 test adaptations avoid adjacent private worktrees, separate upstream-only pins and retain synthetic coverage. The Qwen composite test requiring original repository history is skipped. New tests verify local hashes, export equivalence and output boundaries.

Packaging, the synthetic walkthrough, plot renderer, verification script, documents and visual assets are local additions. The frozen configurations retain upstream custody references. Resolve those paths at the pinned upstream revision. Historical references do not confer authorization.
