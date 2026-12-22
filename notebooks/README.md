# Notebook lineage

These read-only references identify upstream workflows at a fixed source revision. They may depend on private inputs, external services, hardware and expired permissions. A notebook name alone cannot establish the revision actually executed. Use the original receipt for that question.

| Reference | Role |
|---|---|
| [Qwen3 preparation](https://github.com/tantdna2/SafeShift/blob/ade132fcfbc049abcb7dd224d935104024f9c45b/notebooks/SafeShift_FRESH_FULLTRAIN_PREP_qwen3.ipynb) | Full-TRAIN input preparation |
| [InternVL3.5](https://github.com/tantdna2/SafeShift/blob/ade132fcfbc049abcb7dd224d935104024f9c45b/notebooks/SafeShift_INTERNVL35_GRAMMAR_V2_TRAIN3763.ipynb) | Grammar V2 label product |
| [MiniCPM](https://github.com/tantdna2/SafeShift/blob/ade132fcfbc049abcb7dd224d935104024f9c45b/notebooks/SafeShift_FULLTRAIN_MINICPM4_FP32.ipynb) | FP32 execution lineage |
| [Development80](https://github.com/tantdna2/SafeShift/blob/ade132fcfbc049abcb7dd224d935104024f9c45b/notebooks/SafeShift_CT1_Development80_Q21_v3_development.ipynb) | CT1 development route |

For an executable offline path use the [aggregate and synthetic commands](../docs/reproducibility.md). No notebook execution is needed.
