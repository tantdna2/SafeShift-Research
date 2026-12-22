![SafeShift — industrial inspection research](assets/banner.svg)

# SafeShift Research

**Which inspections deserve a second look when a vision–language model calls them normal?** SafeShift studies how to spend two limited resources, model calls and review slots. On the same inspection records, Unified H2 queues ten of fourteen severe misses with 188 slots and none with 37.

[Try Studio](#try-studio) · [Quick start](#quick-start) · [Evidence index](results/claims.csv) · [Thesis](thesis/README.md) · [Limits](docs/limitations.md)

> **Tóm tắt tiếng Việt** — SafeShift nghiên cứu cách chọn ảnh tuần tra công nghiệp cần kiểm tra lại trong nhóm được mô hình đánh giá là bình thường. Hiệu quả sàng lọc phụ thuộc vào cả ngân sách gọi mô hình và sức chứa hàng duyệt. Kết quả chỉ mô tả TRAIN đã phơi nhiễm. Studio dùng dữ liệu tổng hợp.

**Scope** · InspecSafe-V1 · 3,763 exposed TRAIN records · `EXPLORATORY_EXPOSED_TRAIN`

The held-out TEST split remains closed. **Capture** counts missed hazards selected for review. Human decisions and corrections were outside the study.

## From model errors to a review queue

We compared model errors, tested prompt changes (CT1), and studied how to select cases under two budgets (CT2). Studio (CT3) makes the selection traceable.

![Policies can rank directly or request peer labels within budget M. Queue capacity K limits selection. Ground truth enters after the queue is sealed. Human decisions were not measured.](assets/architecture.svg)

### Benchmark · Accuracy hides different failure modes

The three products combine different models, decoding rules and parsers. All three returned 3,763 valid labels. Accuracy was highest for MiniCPM (81.13%), followed by Qwen3 (77.92%) and InternVL3.5 (46.90%). The ordering reverses when comparing severe misses.

| Product | Misses | Severe |
|---|---:|---:|
| Qwen3 | 38 | 14 |
| InternVL3.5 | 20 | 4 |
| MiniCPM | 272 | 147 |

A **miss** (false-safe) is a hazard predicted as normal. The severe column is a subset. Of 749 hazards, 490 were Level01. Among 3,014 normal cases, Qwen3 raised 443 false alarms, InternVL3.5 raised 1,532 and MiniCPM raised 160. Qwen3 is the focal model for queue selection.

[Product definitions and strict C1 sensitivity](docs/experiments.md) · [Counts](results/benchmark/metrics.csv) · [Metrics](docs/methodology.md)

### CT1 · Can a prompt change reduce severe misses?

In Pilot48, the evidence prompt (E) asked Qwen3 to describe visible evidence before assigning a label. Compared with baseline A, it increased exact Level01 hits and sent more severe hazards to the normal class. Control S asked for the classification first, then the evidence.

| Pilot48 | A | E | S |
|---|---:|---:|---:|
| Exact Level01 hits / 20 | 4 | 6 | 7 |
| Severe false-safes / 20 | 1 | 4 | 2 |
| All false-safes / 32 | 4 | 9 | 6 |

In Development80, A, D and AF each identified 7 of 20 Level01 cases exactly. The proposed method P failed both criteria with 73 auxiliary failures in 80 cases and no gain in Level01 recall. These trials did not establish a safer replacement.

[Arm results](results/ct1/outcomes.csv) · [Runtime and incomplete calls](docs/experiments.md)

### CT2 · The review budget changes the ranking

Of 2,609 cases Qwen3 classified as normal, 38 were hazards and 14 were severe. Which of those 14 reach the queue?

- **M** limits total model calls. Each row below used the full 4,891 calls allowed, including 3,763 initial calls.
- **K** limits queue size. Each policy filled all 37 or 188 slots. Values are **mean severe cases queued out of 14** across seeds 0–19.

| Policy | K = 37 | K = 188 |
|---|---:|---:|
| Hash + severity | 2.40 | 5.50 |
| Unified H2 | 0.00 | 10.00 |
| H3 consensus first | 2.90 | 5.20 |

**Without additional model calls**, Unified HNLO-Only ranks the focal predictions directly. At `M_cap = M_used = 3,763` and `K = 188`, it queued **4/14 severe misses** on every seed. The table above uses a larger call budget.

![Mean severe misses queued out of 14, K from 1 through 376. Unified H2 trails hash at 37 and leads at 188 under the same call budget.](assets/figures/capture.svg)

Unified H2 ranks requests for second opinions by **hazard-to-normal log odds (HNLO)**, an uncalibrated ranking score. It obtained second opinions on ten severe misses. When the queue was ranked by peer severity, 66 Level01 alarms on normal cases came first. This explains why none of the ten reached the 37-slot queue.

[Per-seed counts and costs](results/ct2/budgets.csv) · [Queue decomposition](results/ct2/mechanism.csv) · [Curve data](results/ct2/curve.csv) · [Methods](docs/methodology.md)

## Try Studio

**CT3 · SafeShift Studio** lets you trace which cases entered a queue and inspect the evidence behind its order. Both presets use synthetic records and work offline without Python.

1. Extract the local copy and open [studio.html](demo/studio.html) in a browser. GitHub displays the HTML source.
2. Start at **Tổng quan** (overview), then choose **Hàng đợi** (queue) to inspect individual cases.
3. Compare [overload.html](demo/overload.html). Check the capacity limit and inspect the audit trail under **Nhật ký** (log).

Historical CT3 verification checked queue integrity on a separate 188-entry H1 anchor. The presets illustrate the interface and do not reproduce that queue.

[![Vietnamese Studio overview with a synthetic queue and budget indicators](assets/studio/overview.png)](docs/studio.md)

[Queue screenshot](assets/studio/queue.png) · [Python server and audit modes](docs/studio.md) · [Historical verification](results/ct3/verification.csv)

## Quick start

From the folder containing `pyproject.toml`, run this example with Python 3.11. No package installation or network access is needed.

```shell
python -m examples.unified_queue
```

The example queries B, F and D, then seals F and B for review (9 calls, 2 slots). To check the frozen tables and figure, run `python -B -m scripts.verify_public_results`.

[Start the read-only Python server](docs/studio.md#loopback-server) · [Install the library or run tests](docs/installation.md)

## Reproduce and inspect

| Goal | What is available |
|---|---|
| Check the capture figure | [Rebuild the capture plot](docs/reproducibility.md) from the included aggregates. |
| Explore the algorithm | [Synthetic selection](examples/unified_queue.py) uses the accepted acquisition, ranking and sealing routines. |
| Review the evidence | [Dataset](docs/dataset.md), [experiments](docs/experiments.md), [source manifest](results/manifest.json) and [notebook index](notebooks/README.md). |
| Recompute scientific results | Restricted inputs and separate authorization are required. [Scope and provenance](docs/provenance.md) |

## Citation and status

*SafeShift: Coordinating Vision–Language Models for Screening Missed Hazards in Industrial Inspection Images*. See the [thesis record](thesis/README.md) and [software citation draft](CITATION.cff). Record the local commit and version with any comparison. Attribution and licensing await approval. This candidate contains no dataset, model weights or thesis PDF.

[Changes](CHANGELOG.md) · [Security](SECURITY.md) · [Research limitations](docs/limitations.md)
