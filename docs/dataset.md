# Dataset boundary

InspecSafe-V1 covers five industrial domains. The frozen split has 3,763 exposed TRAIN records and 1,250 closed TEST records. This distribution contains only aggregate TRAIN results and invented demonstration cases. No images, sample identifiers, manifests of individual records, model logits or label files are included.

| TRAIN support | Count | How to use it |
|---|---:|---|
| Level01 | 490 | Severe hazard denominator |
| All hazards including Level01 | 749 | False-safe denominator |
| Level04 | 3,014 | False-alarm denominator |
| Qwen3 predicted Level04 | 2,609 | Eligible pool, including 2,571 true normals |

The last row cuts across the first three. See [benchmark counts](../results/benchmark/metrics.csv) and [conditional supports](../results/ct2/auroc.csv). Repeated or related inspections may induce dependence. The original [data protocol](https://github.com/tantdna2/SafeShift/blob/ade132fcfbc049abcb7dd224d935104024f9c45b/docs/research/THESIS_DATA_PROTOCOL.md) governs split integrity and future evaluation.

The synthetic letters in the [walkthrough](../examples/unified_queue.py) carry no image or person identity. Do not map them to real records. Rights to use the dataset, its derivatives, images and third-party models require separate confirmation.
