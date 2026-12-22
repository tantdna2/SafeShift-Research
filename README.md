![SafeShift — industrial inspection research](assets/banner.svg)

# SafeShift Research

**Which inspections deserve a second look when a vision–language model calls them normal?** SafeShift studies how to spend two limited resources, additional model calls and human review slots. On the same inspection records, a policy that surfaces ten severe misses with 188 slots surfaces none with 37.

[Try Studio](#try-studio) · [Verify the results](#quick-start) · [Evidence index](results/claims.csv) · [Thesis](thesis/README.md) · [Limits](docs/limitations.md)

> **Tóm tắt tiếng Việt** — SafeShift nghiên cứu cách chọn ảnh tuần tra công nghiệp cần kiểm tra lại trong nhóm được mô hình đánh giá là bình thường. Hiệu quả sàng lọc phụ thuộc vào cả ngân sách gọi mô hình và sức chứa hàng duyệt. Kết quả chỉ mô tả TRAIN đã phơi nhiễm. Studio dùng dữ liệu tổng hợp.

**Scope** · `EXPLORATORY_EXPOSED_TRAIN` · InspecSafe-V1 · 3,763 TRAIN records · local release candidate. The held-out TEST split remains closed. Capture counts cases placed in a sealed queue. Whether a person would identify or resolve them is unknown.

## From model errors to a review queue

![Conceptual pipeline from sealed label products to budgeted acquisition, queue selection and separate scoring](assets/architecture.svg)

### Benchmark · Accuracy hides different failure modes

The three label products differ in decoding and parsing. MiniCPM has the highest accuracy here and misses 147 severe hazards. InternVL misses four but raises 1,532 false alarms. Qwen3 is the focal product for queue analysis.

| Label product | Valid | Accuracy | False-safe | Severe subset | False alarms |
|---|---:|---:|---:|---:|---:|
| Qwen3 Composite V1 | 3,763 | 77.92% | 38 | 14 | 443 |
| InternVL3.5 Grammar V2 | 3,763 | 46.90% | 20 | 4 | 1,532 |
| MiniCPM Normalization V1 | 3,763 | 81.13% | 272 | 147 | 160 |
| MiniCPM strict C1 | 3,558 | 75.68% | 272 | 147 | 160 |

Accuracy includes invalid responses in the denominator. False-safe means predicting normal on a hazard (749 total, including 490 severe). False alarms use 3,014 normal cases. Strict C1 is a sensitivity check. [Counts](results/benchmark/metrics.csv) · [Definitions](docs/methodology.md)

### CT1 · Changing the prompt

In Pilot48, moving from A to E raised exact Level01 hits from 4 to 6 out of 20 and increased severe false-safes from 1 to 4. In Development80 all four arms reached 7/20. Arm P failed its auxiliary criterion with 73 failures in 80 cases. These trials do not establish a safer replacement. [Arm results](results/ct1/outcomes.csv) · [Runtime context](docs/experiments.md)

### CT2 · The review budget changes the ranking

Among 2,609 Qwen3 predictions of normal, 38 were hazards and 14 were severe. The table gives **mean severe cases queued out of 14** across seeds 0–19. Every row uses all 4,891 allowed model calls, including 3,763 initial calls, and fills exactly K slots.

| Policy | M used | K = 37 | K = 188 |
|---|---:|---:|---:|
| Hash + severity | 4,891 | 2.40 | 5.50 |
| Unified H2 | 4,891 | 0.00 | 10.00 |
| H3 consensus first | 4,891 | 2.90 | 5.20 |

![Mean severe misses queued out of 14, K from 1 through 376. Unified H2 trails hash at 37 and leads at 188 under the same call budget.](assets/figures/capture.svg)

H2 used the unified HNLO score to choose second opinions. It acquired ten severe misses, yet 66 Level01 alarms on normal cases ranked ahead of them. A small queue can lose the benefit of acquisition. HNLO is a ranking score. It has no probability calibration here.

[Per-seed counts and costs](results/ct2/budgets.csv) · [Queue decomposition](results/ct2/mechanism.csv) · [Curve data](results/ct2/curve.csv) · [Methods](docs/methodology.md)

## Try Studio

**CT3 · SafeShift Studio** helps inspect queue order, capacity, provenance and the audit trail. Open [studio.html](demo/studio.html) from your local copy in a browser. Switch to **Hàng đợi**, then compare [overload.html](demo/overload.html). Both files work offline with synthetic records. GitHub's file viewer displays source.

[![Vietnamese Studio overview with a synthetic queue and budget indicators](assets/studio/overview.png)](docs/studio.md)

[Queue screenshot](assets/studio/queue.png) · [Python server and audit modes](docs/studio.md) · [Historical verification](results/ct3/verification.csv)

## Quick start

From the checkout root with Python 3.11 or newer, use the standard library to verify the tables, run the synthetic H2 example and start a local read-only Studio.

```shell
python -B -m scripts.verify_public_results
python -B -m examples.unified_queue
python -B -m scripts.run_ct3_ui serve --preset v11 --readonly --host 127.0.0.1 --port 0
```

The example queries B, F and D, then seals F and B for review. Open the loopback URL printed by Studio. Stop with Ctrl+C. For the installable library and test suite see [installation](docs/installation.md).

## Reproduce and inspect

| Goal | What is available |
|---|---|
| Check the paper figures | [Rebuild the capture plot](docs/reproducibility.md) from the included aggregates. |
| Explore the algorithm | [Synthetic selection](examples/unified_queue.py) uses the accepted acquisition, ranking and sealing routines. |
| Review the evidence | [Dataset](docs/dataset.md), [experiments](docs/experiments.md), [source manifest](results/manifest.json) and [notebook index](notebooks/README.md). |
| Recompute scientific results | Restricted inputs and separate authorization are required. [Scope and provenance](docs/provenance.md) |

## Citation and status

*SafeShift: Coordinating Vision–Language Models for Screening Missed Hazards in Industrial Inspection Images*. See the [thesis record](thesis/README.md) and [software citation draft](CITATION.cff). Record the local commit and version with any comparison. Attribution and licensing await approval. This candidate contains no dataset, model weights or thesis PDF.

[Changes](CHANGELOG.md) · [Security](SECURITY.md) · [Research limitations](docs/limitations.md)
