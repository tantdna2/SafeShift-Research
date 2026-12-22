# How cases enter the queue

A focal model assigns one of four safety levels. Level01 denotes the most severe hazard, Level02 and Level03 other hazards, and Level04 normal. A false-safe is a hazardous ground truth paired with a Level04 prediction. The severe subset requires Level01 ground truth. A prediction of a hazard on Level04 ground truth is a false alarm. Invalid outputs never earn a correct prediction. Keep them in the planned support when interpreting accuracy and recall.

## Ranking the focal model's normal predictions

For Qwen3 Composite V1, take the four candidate logits at the safety-level digit decision after the fixed JSON prefix. The hazard-to-normal log odds are

$$
\mathrm{HNLO}(x) = \log\left(\sum_{i=1}^3 \exp z_i(x)\right)-z_4(x).
$$

A larger value raises priority. The [lineage decision](https://github.com/tantdna2/SafeShift/blob/ade132fcfbc049abcb7dd224d935104024f9c45b/docs/research/THESIS_CT2_COMPOSITE_RECALCULATION_20261216.md) covers the four original shards and recovery component of this cohort only. The score does not estimate a calibrated probability. The peer products contribute labels.

## Spend calls, then allocate slots

1. Count one focal call for each of the 3,763 records. Admit only focal Level04 predictions to the eligible set. Model-call cap M includes the focal calls. The reported costs count calls to the models represented by the stored predictions. Retrospective selection uses sealed inputs without invoking models.
2. The hash comparator samples by seeded order. Unified H2 prioritizes eligible cases by descending unified HNLO. Both request InternVL opinions within the remaining budget and use severity in the review ranking. H3 can spend additional calls on MiniCPM after qualifying InternVL alarms and prioritize consensus. Its actual cost can fall below the cap.
3. Rank flags and fill remaining capacity according to the policy, retaining deterministic tie handling. Seal the queue with at most K selections. Record actual calls and queue length separately. Queued cases are candidates for review.
4. Only after sealing, join ground truth for scoring. Count severe false-safes selected out of 14 and all false-safes selected out of 38. Neither the focal labels nor ground truth changes.

[Unified implementation](../safeshift/evaluation/ct2_composite_recalculation.py) · [Shared acquisition and sealing](../safeshift/evaluation/ct2_m1.py) · [Configuration](../configs/analysis/ct2_composite_recalculation.v1.json)

The [decomposition](../results/ct2/mechanism.csv) partitions each severe case into capture via a flag, acquired fill or unacquired fill, or loss before acquisition, despite acquisition without a useful flag, or through overflow. These six counts sum to 14. Seeing a severe case during acquisition alone earns no capture.
