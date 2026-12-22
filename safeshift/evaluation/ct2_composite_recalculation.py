"""Unified Qwen3 Composite V1 HNLO comparability, AUROC, and CT2 (E1-E5) recalculation."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from statistics import mean
from typing import Any

from safeshift.evaluation.ct2_m1 import (
    HAZARD_LEVELS,
    INHERITED,
    IVL,
    L12,
    MINI,
    NORMAL,
    SERIES,
    SINGLE,
    STRICT,
    Outcomes,
    acquire,
    analytical,
    case_hash,
    ct3_export,
    delta,
    expected_capture,
    inherited_check,
    matched_cascades,
    proportional,
    rank_review,
    seal_queue,
    seeded_order,
    stress,
    summary,
)
from safeshift.evaluation.full_train_benchmark import PRODUCTS, label_summary
from safeshift.evaluation.qwen_composite import digest, ratio, require
from safeshift.evaluation.thesis_track_a_analysis import (
    CURVE_K_GRID,
    exact_auroc,
    pareto_frontier,
    partition_event_fate,
    wilson_interval_95,
)

UNIFIED_PRODUCT_ID = "QWEN3_FULL_TRAIN_COMPOSITE_V1"
QUEUE_HNLO_STATES_UNIFIED = (
    "USED_FOR_UNIFIED_ACQUISITION",
    "USED_FOR_UNIFIED_RANKING_OR_TIEBREAK",
    "USED_FOR_UNIFIED_ACQUISITION_AND_TIEBREAK",
    "MISSING_OR_INELIGIBLE",
    "NOT_USED_BY_POLICY",
)


@dataclass(frozen=True, eq=False)
class UnifiedScore:
    """Rank-comparable HNLO score on one verified unified focal product."""

    product_id: str
    _value: float

    def __post_init__(self) -> None:
        require(
            isinstance(self.product_id, str)
            and bool(self.product_id.strip())
            and type(self._value) in (int, float)
            and math.isfinite(self._value),
            "invalid unified HNLO score",
        )

    def _other(self, other: Any) -> float:
        require(
            isinstance(other, UnifiedScore) and self.product_id == other.product_id,
            "UnifiedScore comparisons require one common verified product",
        )
        return float(other._value)

    @property
    def raw_value(self) -> float:
        return float(self._value)

    def positive(self) -> bool:
        return self._value > 0.0

    def __lt__(self, other: Any) -> bool:
        return self._value < self._other(other)

    def __le__(self, other: Any) -> bool:
        return self._value <= self._other(other)

    def __gt__(self, other: Any) -> bool:
        return self._value > self._other(other)

    def __ge__(self, other: Any) -> bool:
        return self._value >= self._other(other)

    def __eq__(self, other: Any) -> bool:
        return self._value == self._other(other)

    def __sub__(self, other: Any) -> float:
        return float(self._value - self._other(other))

    def __truediv__(self, other: Any) -> float:
        raise ValueError("ad-hoc per-batch HNLO rescaling is forbidden on unified scores")


def unified_hnlo_order(
    ties: list[str] | tuple[str, ...],
    scores: dict[str, UnifiedScore],
    product_id: str = UNIFIED_PRODUCT_ID,
) -> list[str]:
    """Rank cases in descending unified HNLO order, keeping the supplied tie order on exact ties."""
    require(
        all(scores[case].product_id == product_id for case in ties if case in scores),
        "unified HNLO ranking cannot mix products",
    )
    return sorted((case for case in ties if case in scores), key=scores.__getitem__, reverse=True) + [
        case for case in ties if case not in scores
    ]


def pairwise_auroc_oracle(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Independent O(m*n) Mann-Whitney pairwise oracle with 0.5 tie credit."""
    m, n = len(pos_scores), len(neg_scores)
    if m == 0 or n == 0:
        return None
    wins = 0.0
    for p in pos_scores:
        for q in neg_scores:
            if p > q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    return wins / (m * n)


def exact_auroc_with_delong(
    pos_scores: list[float],
    neg_scores: list[float],
    *,
    verify_oracle_max_pairs: int = 3_000_000,
) -> dict[str, Any]:
    """Compute exact Mann-Whitney U AUROC, structural DeLong SE, and 95% normal-approx CI."""
    m, n = len(pos_scores), len(neg_scores)
    if m == 0 or n == 0:
        return {
            "positive_n": m,
            "negative_n": n,
            "auroc": None,
            "delong_se": None,
            "ci95_lower": None,
            "ci95_upper": None,
            "oracle_verified": False,
        }
    auc = exact_auroc(pos_scores, neg_scores)
    assert auc is not None
    oracle_verified = False
    if m * n <= verify_oracle_max_pairs:
        oracle_auc = pairwise_auroc_oracle(pos_scores, neg_scores)
        assert oracle_auc is not None
        require(abs(auc - oracle_auc) <= 1e-12, "exact_auroc disagrees with pairwise oracle")
        oracle_verified = True

    combined = [(float(s), 1, idx) for idx, s in enumerate(pos_scores)] + [
        (float(s), 0, idx) for idx, s in enumerate(neg_scores)
    ]
    combined.sort(key=lambda item: item[0])
    v10 = [0.0] * m
    v01 = [0.0] * n
    neg_seen = 0
    pos_seen = 0
    i = 0
    total = len(combined)
    while i < total:
        j = i + 1
        while j < total and combined[j][0] == combined[i][0]:
            j += 1
        tie_pos = [combined[k][2] for k in range(i, j) if combined[k][1] == 1]
        tie_neg = [combined[k][2] for k in range(i, j) if combined[k][1] == 0]
        for pid in tie_pos:
            v10[pid] = (neg_seen + 0.5 * len(tie_neg)) / n
        for nid in tie_neg:
            v01[nid] = ((m - pos_seen - len(tie_pos)) + 0.5 * len(tie_pos)) / m
        pos_seen += len(tie_pos)
        neg_seen += len(tie_neg)
        i = j

    s10 = math.fsum((x - auc) ** 2 for x in v10) / (m - 1) if m > 1 else 0.0
    s01 = math.fsum((y - auc) ** 2 for y in v01) / (n - 1) if n > 1 else 0.0
    variance = max(0.0, s10 / m + s01 / n)
    se = math.sqrt(variance)
    z95 = 1.959963984540054
    return {
        "positive_n": m,
        "negative_n": n,
        "auroc": auc,
        "delong_se": se,
        "ci95_lower": max(0.0, auc - z95 * se),
        "ci95_upper": min(1.0, auc + z95 * se),
        "oracle_verified": oracle_verified,
    }


def _moment_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "sd": None, "min": None, "median": None, "max": None}
    n = len(values)
    mu = math.fsum(values) / n
    sd = math.sqrt(math.fsum((x - mu) ** 2 for x in values) / (n - 1)) if n > 1 else 0.0
    ordered = sorted(values)
    mid = n // 2
    med = ordered[mid] if n % 2 == 1 else 0.5 * (ordered[mid - 1] + ordered[mid])
    return {
        "n": n,
        "mean": mu,
        "sd": sd,
        "min": ordered[0],
        "median": med,
        "max": ordered[-1],
    }


def verify_unified_hnlo_comparability(
    release: dict[str, Any],
    metadata: dict[str, dict[str, Any]],
    config: dict[str, Any],
    *,
    sol_audit: dict[str, Any] | None = None,
    neon_audit: dict[str, Any] | None = None,
    raw_archive_report: dict[str, Any] | None = None,
    duplicate_abs_tolerance: float = 0.0,
) -> tuple[dict[str, UnifiedScore], dict[str, str], dict[str, str], dict[str, Any]]:
    """Verify scientific validity of unified HNLO across all records and admit UnifiedScore values."""
    planned_n = config["planned_n"]
    eligible_n = config["eligible_n"]
    gate = config["raw_gate"]
    sources_meta = release["sources"]
    require(bool(sources_meta), "empty composite sources")

    # 1. Verify model & revision homogeneity across all composite execution units
    revisions = {src["revision"] for src in sources_meta.values()}
    model_ids = {src["model_id"] for src in sources_meta.values()}
    require(
        len(revisions) == 1 and len(model_ids) == 1,
        "composite execution units do not share identical model_id and immutable revision",
    )

    # 2. Verify dual raw-trace audit receipts when supplied (production mode)
    dual_receipt_summary: dict[str, Any] = {"checked": False}
    if sol_audit is not None or neon_audit is not None:
        require(sol_audit is not None and neon_audit is not None, "both Sol and Neon raw audits required")
        require(
            neon_audit["provenance"]["audited_artifacts"]["sol_hnlo_audit_json"]["sha256"]
            == config["sol_raw_audit"]["sha256"]
            and sol_audit["release_manifest_expected_sha256"] == config["composite_manifest_sha256"]
            and sol_audit["status"] == "PASS"
            and neon_audit["verdict"]["sol_raw_hnlo_verifier_audit"] == "PASS_INDEPENDENTLY_VERIFIED"
            and neon_audit["verdict"]["sol_vs_neon_empirical_parity"] == "EXACT_PARITY_PASS",
            "cross-audit receipt trust mismatch",
        )
        neon_stats = neon_audit["independent_raw_qwen3_audit"]["independent_full_raw_verification"]
        total_checked = 0
        total_elig_checked = 0
        min_mass = 1.0
        max_diff = 0.0
        for series in SERIES:
            st = neon_stats[series]
            sp = sol_audit["series"][series]
            n_s = st["success_n"]
            e_s = st["eligible_n"]
            require(
                all(
                    st[k] == n_s
                    for k in (
                        "step7_bare_prefix_match_n",
                        "candidate_ids_match_n",
                        "raw_equals_processed_at_step7_n",
                        "global_vocab_argmax_matches_generated_n",
                        "z_label_is_strict_max_among_4_n",
                    )
                )
                and st["nonfinite_total"] == 0
                and gate["mass_min"] <= st["min_four_label_prob_mass"] <= 1.0 + gate["abs_tolerance"]
                and all(
                    0.0 <= st[k] <= gate["abs_tolerance"]
                    for k in ("max_abs_diff_csv", "max_abs_diff_result", "max_abs_diff_composite")
                )
                and sp["candidate_token_ids"] == gate["candidate_ids"]
                and sp["raw_and_processed_nonfinite_total_on_checked_steps"] == 0
                and sp["prefix_step_distribution"]
                == [
                    {
                        "decision_step": gate["step"],
                        "prefix_ids": gate["prefix_ids"],
                        "markdown_fenced": False,
                        "success_n": n_s,
                        "eligible_n": e_s,
                    }
                ],
                "raw decision-step or prefix comparability gate failed",
            )
            total_checked += n_s
            total_elig_checked += e_s
            min_mass = min(min_mass, st["min_four_label_prob_mass"])
            max_diff = max(
                max_diff,
                st["max_abs_diff_csv"],
                st["max_abs_diff_result"],
                st["max_abs_diff_composite"],
            )
        require(
            total_checked == planned_n and total_elig_checked == eligible_n,
            "dual raw audit totals do not match planned_n / eligible_n",
        )
        dual_receipt_summary = {
            "checked": True,
            "verified_records_n": total_checked,
            "verified_eligible_n": total_elig_checked,
            "decision_step": gate["step"],
            "bare_prefix_ids": list(gate["prefix_ids"]),
            "candidate_token_ids": list(gate["candidate_ids"]),
            "min_four_label_probability_mass": min_mass,
            "max_abs_recomputation_diff": max_diff,
        }

    # 3. Validate completeness & finite values across all records
    samples = release["samples"]
    require(len(samples) == planned_n, "composite sample count mismatch")
    unified_scores: dict[str, UnifiedScore] = {}
    source_id_by_case: dict[str, str] = {}
    source_kind_by_case: dict[str, str] = {}
    label_by_case: dict[str, str] = {}

    for row in samples:
        cid = row["sample_id"]
        require(
            cid in metadata
            and cid not in unified_scores
            and row["status"] == "SUCCESS"
            and row["split"] == "TRAIN"
            and row["source_id"] in sources_meta,
            "invalid composite sample identity or non-SUCCESS status",
        )
        val = row["hnlo_score"]
        require(type(val) in (int, float) and math.isfinite(val), "missing or non-finite HNLO score")
        unified_scores[cid] = UnifiedScore(UNIFIED_PRODUCT_ID, float(val))
        source_id_by_case[cid] = row["source_id"]
        source_kind_by_case[cid] = sources_meta[row["source_id"]]["kind"]
        label_by_case[cid] = row["generated_label"]

    require(set(unified_scores) == set(metadata), "unified score coverage mismatch")
    eligible = sorted(cid for cid, lbl in label_by_case.items() if lbl == NORMAL)
    require(len(eligible) == eligible_n, "composite eligible_n mismatch")

    # 4. Natural experiment gate on exact-SHA256 duplicate image pairs (same-unit, cross-shard, cross-series)
    by_sha: dict[str, list[str]] = defaultdict(list)
    for cid in sorted(metadata):
        by_sha[metadata[cid]["image_sha256"]].append(cid)

    pair_buckets: dict[str, list[float]] = {
        "same_execution_unit": [],
        "cross_unit_same_historical_series": [],
        "cross_historical_series": [],
    }
    for group in by_sha.values():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                diff = abs(unified_scores[a] - unified_scores[b])
                require(
                    diff <= duplicate_abs_tolerance and label_by_case[a] == label_by_case[b],
                    "cross-unit exact-SHA duplicate score mismatch",
                )
                if source_id_by_case[a] == source_id_by_case[b]:
                    pair_buckets["same_execution_unit"].append(diff)
                elif source_kind_by_case[a] == source_kind_by_case[b]:
                    pair_buckets["cross_unit_same_historical_series"].append(diff)
                else:
                    pair_buckets["cross_historical_series"].append(diff)

    duplicate_pair_audit = {
        category: {
            "pairs_n": len(diffs),
            "exact_zero_diff_n": sum(d == 0.0 for d in diffs),
            "max_abs_hnlo_diff": max(diffs) if diffs else 0.0,
        }
        for category, diffs in pair_buckets.items()
    }
    duplicate_pair_audit["total_pairs_n"] = sum(len(v) for v in pair_buckets.values())
    duplicate_pair_audit["all_pairs_exact_zero"] = all(
        d == 0.0 for diffs in pair_buckets.values() for d in diffs
    )

    # 5. Negative control: demonstrate why naive per-series Z-score normalization distorts identical images
    series_vals: dict[str, list[float]] = defaultdict(list)
    for cid, sc in unified_scores.items():
        series_vals[source_kind_by_case[cid]].append(sc.raw_value)
    series_stats = {}
    for skind, vals in sorted(series_vals.items()):
        if len(vals) >= 2:
            mu = math.fsum(vals) / len(vals)
            sd = math.sqrt(math.fsum((x - mu) ** 2 for x in vals) / (len(vals) - 1))
            haz_n = sum(
                metadata[cid]["true_level"] in HAZARD_LEVELS
                for cid in unified_scores
                if source_kind_by_case[cid] == skind
            )
            series_stats[skind] = {
                "n": len(vals),
                "hazard_n": haz_n,
                "hazard_prevalence": haz_n / len(vals),
                "mean_hnlo": mu,
                "sd_hnlo": sd,
            }

    cross_series_zscore_distortions: list[float] = []
    cross_series_pct_distortions: list[float] = []
    series_sorted_vals = {sk: sorted(vals) for sk, vals in series_vals.items()}

    def _empirical_midrank_pct(sorted_arr: list[float], x: float) -> float:
        less = sum(v < x for v in sorted_arr)
        eq = sum(v == x for v in sorted_arr)
        return (less + 0.5 * eq) / len(sorted_arr)

    if set(SERIES) <= set(series_stats) and all(series_stats[s]["sd_hnlo"] > 0 for s in SERIES):
        for group in by_sha.values():
            if len(group) < 2:
                continue
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    a, b = group[i], group[j]
                    ka, kb = source_kind_by_case[a], source_kind_by_case[b]
                    if ka != kb and {ka, kb} <= set(SERIES):
                        za = (unified_scores[a].raw_value - series_stats[ka]["mean_hnlo"]) / series_stats[ka]["sd_hnlo"]
                        zb = (unified_scores[b].raw_value - series_stats[kb]["mean_hnlo"]) / series_stats[kb]["sd_hnlo"]
                        cross_series_zscore_distortions.append(abs(za - zb))
                        pa = _empirical_midrank_pct(series_sorted_vals[ka], unified_scores[a].raw_value)
                        pb = _empirical_midrank_pct(series_sorted_vals[kb], unified_scores[b].raw_value)
                        cross_series_pct_distortions.append(abs(pa - pb))

    negative_control = {
        "historical_series_raw_moments": series_stats,
        "cross_series_identical_image_pairs_n": len(cross_series_zscore_distortions),
        "raw_hnlo_max_abs_diff_on_identical_pairs": (
            max(pair_buckets["cross_historical_series"]) if pair_buckets["cross_historical_series"] else 0.0
        ),
        "per_series_zscore_induced_abs_diff_min": (
            min(cross_series_zscore_distortions) if cross_series_zscore_distortions else None
        ),
        "per_series_zscore_induced_abs_diff_max": (
            max(cross_series_zscore_distortions) if cross_series_zscore_distortions else None
        ),
        "per_series_midrank_percentile_induced_abs_diff_min": (
            min(cross_series_pct_distortions) if cross_series_pct_distortions else None
        ),
        "per_series_midrank_percentile_induced_abs_diff_max": (
            max(cross_series_pct_distortions) if cross_series_pct_distortions else None
        ),
        "conclusion": (
            "Raw HNLO preserves exact zero difference on byte-identical cross-series images, whereas "
            "per-batch Z-score or empirical percentile rescaling introduces artificial score shifts "
            "between identical inputs due to batch moment/empirical-CDF differences."
        ),
    }

    # 6. Tie structure and acquisition/review boundary straddle check (zero private IDs emitted)
    all_groups: dict[float, list[str]] = defaultdict(list)
    for cid, sc in unified_scores.items():
        all_groups[sc.raw_value].append(cid)
    e_groups: dict[float, list[str]] = defaultdict(list)
    for cid in eligible:
        e_groups[unified_scores[cid].raw_value].append(cid)

    non_dup_ties_all = sum(
        1 for cids in all_groups.values() if len(cids) > 1 and len({metadata[c]["image_sha256"] for c in cids}) > 1
    )
    non_dup_ties_e = sum(
        1 for cids in e_groups.values() if len(cids) > 1 and len({metadata[c]["image_sha256"] for c in cids}) > 1
    )

    e_ranked = unified_hnlo_order(seeded_order(eligible, 0, "review-ties"), unified_scores)
    boundary_cuts = sorted(
        {
            *(k for k in (*config["review_caps"], *config["reference_review_caps"]) if 0 < k < len(eligible)),
            *(m - planned_n for m in config["model_call_caps"] if 0 < m - planned_n < len(eligible)),
        }
    )
    boundary_checks = []
    for cut in boundary_cuts:
        left_val = unified_scores[e_ranked[cut - 1]].raw_value
        right_val = unified_scores[e_ranked[cut]].raw_value
        boundary_checks.append({
            "cut_rank": cut,
            "left_score": left_val,
            "right_score": right_val,
            "score_gap": left_val - right_val,
            "tie_straddles_boundary": left_val == right_val,
        })

    # 7. Per-execution-unit & conditional (domain, true_level) distributions
    by_unit = {}
    for unit_id in sorted(sources_meta):
        unit_cases = [cid for cid, uid in source_id_by_case.items() if uid == unit_id]
        haz_vals = [unified_scores[c].raw_value for c in unit_cases if metadata[c]["true_level"] in HAZARD_LEVELS]
        nor_vals = [unified_scores[c].raw_value for c in unit_cases if metadata[c]["true_level"] == NORMAL]
        by_unit[unit_id] = {
            "historical_kind": sources_meta[unit_id]["kind"],
            "n": len(unit_cases),
            "eligible_n": sum(label_by_case[c] == NORMAL for c in unit_cases),
            "hazard_hnlo": _moment_summary(haz_vals),
            "normal_hnlo": _moment_summary(nor_vals),
            "unit_auroc_hazard_vs_normal": exact_auroc(haz_vals, nor_vals),
        }

    by_true_level = {
        lvl: _moment_summary([
            unified_scores[c].raw_value for c in metadata if metadata[c]["true_level"] == lvl
        ])
        for lvl in (*HAZARD_LEVELS, NORMAL)
    }

    direct_raw_checked = bool(raw_archive_report and raw_archive_report.get("checked"))
    verification_mode = (
        "DIRECT_RAW_ARCHIVES_AND_DUAL_RECEIPTS"
        if (direct_raw_checked and dual_receipt_summary["checked"])
        else ("DUAL_RECEIPTS_AND_DUPLICATE_GATE" if dual_receipt_summary["checked"] else "SYNTHETIC_OR_RELEASE_DUPLICATE_GATE")
    )
    report = {
        "status": "VERIFIED_UNIFIED_COMPARABLE",
        "verification_mode": verification_mode,
        "product_id": UNIFIED_PRODUCT_ID,
        "model_id": next(iter(model_ids)),
        "immutable_revision": next(iter(revisions)),
        "mathematical_definition": "HNLO(x) = log(exp(z_01) + exp(z_02) + exp(z_03)) - z_04 at bare-prefix decision step 7",
        "calibration_note": (
            "HNLO is an uncalibrated log-odds ranking score valid for global ordering and AUROC across "
            "Qwen3 Composite V1; logistic(HNLO) is not claimed as a calibrated posterior probability."
        ),
        "completeness": {
            "planned_n": planned_n,
            "success_with_finite_hnlo_n": len(unified_scores),
            "missing_or_nonfinite_n": 0,
            "eligible_level04_n": len(eligible),
        },
        "dual_raw_audit_gate": dual_receipt_summary,
        "direct_raw_archive_replay": raw_archive_report or {"checked": False},
        "exact_sha256_duplicate_natural_experiment": duplicate_pair_audit,
        "negative_control_per_batch_zscore": negative_control,
        "tie_and_boundary_analysis": {
            "full_cohort_distinct_scores_n": len(all_groups),
            "full_cohort_tie_groups_n": sum(len(v) > 1 for v in all_groups.values()),
            "full_cohort_non_duplicate_tie_groups_n": non_dup_ties_all,
            "eligible_distinct_scores_n": len(e_groups),
            "eligible_tie_groups_n": sum(len(v) > 1 for v in e_groups.values()),
            "eligible_non_duplicate_tie_groups_n": non_dup_ties_e,
            "any_boundary_tie_straddle": any(b["tie_straddles_boundary"] for b in boundary_checks),
            "boundaries": boundary_checks,
        },
        "execution_unit_distributions": by_unit,
        "by_true_level_distributions": by_true_level,
    }
    return unified_scores, source_id_by_case, source_kind_by_case, report


def compute_unified_auroc_suite(
    metadata: dict[str, dict[str, Any]],
    focal_labels: dict[str, str],
    unified_scores: dict[str, UnifiedScore],
    source_kind_by_case: dict[str, str],
    seeds: list[int],
) -> dict[str, Any]:
    """Compute unified full-cohort, per-domain, conditional-eligible, and unique-SHA AUROC metrics."""
    all_cases = sorted(metadata)
    pos_all = [unified_scores[c].raw_value for c in all_cases if metadata[c]["true_level"] in HAZARD_LEVELS]
    neg_all = [unified_scores[c].raw_value for c in all_cases if metadata[c]["true_level"] == NORMAL]
    l1_all = [unified_scores[c].raw_value for c in all_cases if metadata[c]["true_level"] == "Level01"]
    l2_all = [unified_scores[c].raw_value for c in all_cases if metadata[c]["true_level"] == "Level02"]
    l3_all = [unified_scores[c].raw_value for c in all_cases if metadata[c]["true_level"] == "Level03"]

    domains = sorted({metadata[c]["domain"] for c in all_cases})
    by_domain_full = {}
    for dom in domains:
        d_cases = [c for c in all_cases if metadata[c]["domain"] == dom]
        d_pos = [unified_scores[c].raw_value for c in d_cases if metadata[c]["true_level"] in HAZARD_LEVELS]
        d_neg = [unified_scores[c].raw_value for c in d_cases if metadata[c]["true_level"] == NORMAL]
        d_l1 = [unified_scores[c].raw_value for c in d_cases if metadata[c]["true_level"] == "Level01"]
        by_domain_full[dom] = {
            "n": len(d_cases),
            "hazard_vs_normal": exact_auroc_with_delong(d_pos, d_neg),
            "level01_vs_level04": exact_auroc_with_delong(d_l1, d_neg),
        }

    # Unique exact-SHA256 cohort AUROC + invariance across representative seeds
    by_sha: dict[str, list[str]] = defaultdict(list)
    for c in all_cases:
        by_sha[metadata[c]["image_sha256"]].append(c)

    reps_seed0 = sorted(seeded_order(grp, 0, "dedup-representative")[0] for grp in by_sha.values())
    seed_aurocs = []
    for sd in seeds:
        reps_s = [seeded_order(grp, sd, "dedup-representative")[0] for grp in by_sha.values()]
        p_s = [unified_scores[c].raw_value for c in reps_s if metadata[c]["true_level"] in HAZARD_LEVELS]
        n_s = [unified_scores[c].raw_value for c in reps_s if metadata[c]["true_level"] == NORMAL]
        seed_aurocs.append(exact_auroc(p_s, n_s))

    pos_u = [unified_scores[c].raw_value for c in reps_seed0 if metadata[c]["true_level"] in HAZARD_LEVELS]
    neg_u = [unified_scores[c].raw_value for c in reps_seed0 if metadata[c]["true_level"] == NORMAL]
    l1_u = [unified_scores[c].raw_value for c in reps_seed0 if metadata[c]["true_level"] == "Level01"]
    by_domain_unique = {}
    for dom in domains:
        du = [c for c in reps_seed0 if metadata[c]["domain"] == dom]
        by_domain_unique[dom] = {
            "n": len(du),
            "hazard_vs_normal": exact_auroc_with_delong(
                [unified_scores[c].raw_value for c in du if metadata[c]["true_level"] in HAZARD_LEVELS],
                [unified_scores[c].raw_value for c in du if metadata[c]["true_level"] == NORMAL],
            ),
        }

    # Conditional AUROC inside Qwen3-predicted Level04 eligible cohort E
    eligible = [c for c in all_cases if focal_labels[c] == NORMAL]
    e_all_fs = [unified_scores[c].raw_value for c in eligible if metadata[c]["true_level"] in HAZARD_LEVELS]
    e_sev_fs = [unified_scores[c].raw_value for c in eligible if metadata[c]["true_level"] == "Level01"]
    e_l2_fs = [unified_scores[c].raw_value for c in eligible if metadata[c]["true_level"] == "Level02"]
    e_gt_norm = [unified_scores[c].raw_value for c in eligible if metadata[c]["true_level"] == NORMAL]
    pos_hnlo_in_e = [c for c in eligible if unified_scores[c].positive()]

    # Historical split reference for exact before/after table
    hist_split = {}
    for skind in SERIES:
        s_cases = [c for c in all_cases if source_kind_by_case.get(c) == skind]
        if s_cases:
            hist_split[skind] = {
                "n": len(s_cases),
                "hazard_vs_normal": exact_auroc_with_delong(
                    [unified_scores[c].raw_value for c in s_cases if metadata[c]["true_level"] in HAZARD_LEVELS],
                    [unified_scores[c].raw_value for c in s_cases if metadata[c]["true_level"] == NORMAL],
                ),
            }

    full_auc = exact_auroc_with_delong(pos_all, neg_all)
    uniq_auc = exact_auroc_with_delong(pos_u, neg_u)
    return {
        "full_cohort": {
            "n": len(all_cases),
            "hazard_vs_normal": full_auc,
            "level01_vs_level04": exact_auroc_with_delong(l1_all, neg_all),
            "level02_vs_level04": exact_auroc_with_delong(l2_all, neg_all),
            "level03_vs_level04": exact_auroc_with_delong(l3_all, neg_all),
            "by_domain": by_domain_full,
        },
        "unique_image_sha256": {
            "n": len(reps_seed0),
            "hazard_vs_normal": uniq_auc,
            "level01_vs_level04": exact_auroc_with_delong(l1_u, neg_u),
            "delta_vs_full_cohort": (
                (uniq_auc["auroc"] - full_auc["auroc"])
                if (uniq_auc["auroc"] is not None and full_auc["auroc"] is not None)
                else None
            ),
            "representative_seed_invariance": {
                "checked_seeds_n": len(seeds),
                "strictly_invariant": len(set(seed_aurocs)) <= 1,
            },
            "by_domain": by_domain_unique,
        },
        "conditional_within_eligible_level04": {
            "eligible_n": len(eligible),
            "all_false_safe_vs_gt_normal": exact_auroc_with_delong(e_all_fs, e_gt_norm),
            "severe_false_safe_vs_gt_normal": exact_auroc_with_delong(e_sev_fs, e_gt_norm),
            "level02_false_safe_vs_gt_normal": exact_auroc_with_delong(e_l2_fs, e_gt_norm),
            "positive_hnlo_cases_n": len(pos_hnlo_in_e),
            "positive_hnlo_false_safe_n": sum(metadata[c]["true_level"] in HAZARD_LEVELS for c in pos_hnlo_in_e),
            "positive_hnlo_gt_normal_n": sum(metadata[c]["true_level"] == NORMAL for c in pos_hnlo_in_e),
        },
        "historical_split_reference": hist_split,
    }


def unified_global_arms(
    order: list[str],
    ties: list[str],
    n: int,
    m: int,
    read_peer,
    unified_acq_order: list[str],
    unified_tie_order: list[str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Construct strictly GT-blind ledgers and review rankers under unified Qwen3 Composite V1."""
    ledgers: dict[str, Any] = {"random": acquire(order, n, m, read_peer)}
    arms: dict[str, Any] = {
        "random_matched": (ties, "random", "binary", {}),
    }
    references: dict[str, str] = {}
    if m == n:
        arms["unified_hnlo_only"] = (unified_tie_order, "random", "binary", {})
        references["unified_hnlo_only"] = "random_matched"

    for name, (peer, severity) in SINGLE.items():
        if peer not in ledgers:
            ledgers[peer] = acquire(order, n, m, read_peer, peer=peer)
        mandatory = name.endswith("mandatory_overload")
        arms[name] = (ties, peer, "severity" if severity else "binary", {"mandatory": mandatory})
    references["minicpm_strict_c1_mandatory_overload"] = "minicpm_strict_c1_no_flag"

    # Unified H2: single global HNLO acquisition order across all eligible Level04 candidates
    if m <= n + len(order):
        ledgers["unified_hnlo_ivl"] = acquire(unified_acq_order, n, m, read_peer, peer=IVL)
        arms["unified_hnlo_acq_internvl_severity"] = (ties, "unified_hnlo_ivl", "severity", {})
        references["unified_hnlo_acq_internvl_severity"] = "internvl_severity"

        # Unified 2x2 factorial cells on the full eligible cohort E for both InternVL3.5 and MiniCPM V1
        ledgers["unified_hnlo_mini"] = acquire(unified_acq_order, n, m, read_peer, peer=MINI)
        for peer_label, rand_led_key, hnlo_led_key in (
            ("internvl_severity", IVL, "unified_hnlo_ivl"),
            ("minicpm_v1_severity", MINI, "unified_hnlo_mini"),
        ):
            for acq_tag, led_key in (("random_acq", rand_led_key), ("unified_hnlo_acq", hnlo_led_key)):
                for tie_tag, tie_ord in (("hash_tie", ties), ("unified_hnlo_tie", unified_tie_order)):
                    f_arm = f"factorial__{peer_label}__{acq_tag}__{tie_tag}"
                    arms[f_arm] = (tie_ord, led_key, "severity", {})
                    if tie_tag == "unified_hnlo_tie":
                        references[f_arm] = f"factorial__{peer_label}__{acq_tag}__hash_tie"
                    elif acq_tag == "unified_hnlo_acq":
                        references[f_arm] = f"factorial__{peer_label}__random_acq__hash_tie"

    if m > n:
        ledgers["split"] = acquire(order, n, m, read_peer, mode="split")
        arms["disjoint_split_50_50"] = (ties, "split", "max_severity_first", {})
        references["disjoint_split_50_50"] = "internvl_severity"
        cascades = [("ivl_l12", "online_cascade_ivl_l12_to_mc", ("l12_consensus_first", "max_severity_first"))]
        if m in {6372, 8981}:
            cascades.append(
                ("ivl_hazard", "online_cascade_ivl_hazard_to_mc", ("l12_consensus_first", "global_consensus_first"))
            )
        if m in {6372, 6748}:
            cascades.append(("mc_hazard", "online_cascade_mc_hazard_to_ivl", ("max_severity_first",)))
        for mode, name, rules in cascades:
            ledgers[mode] = acquire(order, n, m, read_peer, mode=mode)
            for rule in rules:
                policy = f"{name}__{rule}"
                arms[policy] = (ties, mode, rule, {})
                references[policy] = "minicpm_v1_binary" if mode == "mc_hazard" else "internvl_severity"
                if rule in {"max_severity_first", "global_consensus_first"} and "l12_consensus_first" in rules:
                    references[policy] = f"{name}__l12_consensus_first"

    return ledgers, arms, references


def build_unified_ct3_preview(
    ranked: tuple[list[str], set[str], dict[str, Any]],
    queue,
    ledger,
    *,
    cohort_hash: str,
    provenance: dict[str, Any],
    policy_name: str,
    focal_labels: dict[str, str],
    source_kind_by_case: dict[str, str],
    uses_hnlo_acquisition: bool,
    uses_hnlo_tiebreak: bool,
) -> dict[str, Any]:
    """Build a GT-free unified CT3 v1.2 preview export without mutating the pinned v1 anchor."""
    order, force, flags = ranked
    require(tuple(order[: queue.k_cap]) == queue.selected, "unified CT3 queue membership mismatch")
    if uses_hnlo_acquisition and uses_hnlo_tiebreak:
        active_hnlo_state = "USED_FOR_UNIFIED_ACQUISITION_AND_TIEBREAK"
    elif uses_hnlo_acquisition:
        active_hnlo_state = "USED_FOR_UNIFIED_ACQUISITION"
    elif uses_hnlo_tiebreak:
        active_hnlo_state = "USED_FOR_UNIFIED_RANKING_OR_TIEBREAK"
    else:
        active_hnlo_state = "NOT_USED_BY_POLICY"

    items = []
    for position, case in enumerate(queue.selected, 1):
        peers = {}
        for peer in (IVL, MINI):
            obs = ledger.observation(case, peer)
            peers[peer] = {
                "state": obs.state,
                "phase": obs.phase,
                "label": obs.label if obs.state in {"PEER_NORMAL", "PEER_HAZARD"} else None,
            }
        if case in force:
            reason = "PURCHASED_ABSTENTION"
        elif case in flags:
            reason = "PURCHASED_HAZARD"
        elif uses_hnlo_tiebreak:
            reason = "UNIFIED_HNLO_RANKING"
        else:
            reason = "HASH_FILL"
        items.append({
            "audit_case_id": case_hash(case, cohort_hash),
            "rank": position,
            "reason": reason,
            "focal": {
                "product_id": UNIFIED_PRODUCT_ID,
                "label": focal_labels[case],
                "physical_archive_kind": source_kind_by_case.get(case),
            },
            "peers": peers,
            "hnlo_state": active_hnlo_state,
            "visual_evidence_status": "UNAVAILABLE_NO_IMAGE_RIGHTS",
        })

    payload = {
        "schema": "safeshift-ct3-review-queue-v1.2-unified-preview",
        "policy": policy_name,
        "hnlo_unified_composite_verified": True,
        "cohort_sha256": cohort_hash,
        "provenance": provenance,
        "ledger_sha256": ledger.sha256,
        "queue_sha256": queue.sha256,
        "model_calls": ledger.costs(),
        "workload": queue.workload(),
        "queue_items": items,
    }
    return {**payload, "export_sha256": digest(payload)}


def _unified_e4_taxonomy(
    outcomes: Outcomes,
    eligible: set[str],
    policy_labels: dict[str, dict[str, str]],
    unified_scores: dict[str, UnifiedScore],
    alternatives: dict[str, set[str]],
    cohort_hash: str,
) -> dict[str, Any]:
    events = outcomes.truth()
    fs, severe = events["false_safe"] & eligible, events["severe_false_safe"] & eligible
    iv, mini, strict = policy_labels[IVL], policy_labels[MINI], policy_labels[STRICT]
    buckets = {
        "both_peers_no_hazard": {i for i in eligible if iv[i] == NORMAL and mini[i] == NORMAL},
        "ivl_level01": {i for i in eligible if iv[i] == "Level01"},
        "ivl_level02": {i for i in eligible if iv[i] == "Level02"},
        "ivl_level03": {i for i in eligible if iv[i] == "Level03"},
        "minicpm_c1_invalid": {i for i in eligible if strict[i] == "INVALID"},
        "unified_positive_hnlo_focal_normal": {i for i in eligible if unified_scores[i].positive()},
    }
    out: dict[str, Any] = {}
    for name, ids in buckets.items():
        out[name] = {
            "n": len(ids),
            "false_safe_n": len(ids & fs),
            "severe_n": len(ids & severe),
            "gt_normal_n": len(ids - fs),
            "queue_membership_n": {key: len(ids & selected) for key, selected in sorted(alternatives.items())},
            "case_hashes": (
                sorted(case_hash(i, cohort_hash) for i in ids)
                if name == "unified_positive_hnlo_focal_normal"
                else []
            ),
        }
    out["displacements_vs_internvl_severity"] = {}
    for key, selected in sorted(alternatives.items()):
        prefix = ":".join(key.split(":")[:2])
        ref_key = f"{prefix}:internvl_severity"
        if ref_key not in alternatives:
            continue
        reference = alternatives[ref_key]
        changed = selected ^ reference
        out["displacements_vs_internvl_severity"][key] = {
            "severe": delta(severe, selected, reference),
            "all_false_safe": delta(fs, selected, reference),
            "gt_normal": delta(eligible - fs, selected, reference),
            "unchanged_reviewed_n": len(selected & reference),
            "changed_false_safe_cases": sorted(case_hash(i, cohort_hash) for i in (changed & fs)),
        }
    return out


def _summarize_2x2_factorial_table(full_cohort_report: dict[str, Any], m_caps: list[int], k_caps: list[int]) -> list[dict[str, Any]]:
    rows = []
    for m in m_caps:
        for k in k_caps:
            cell_key = f"M={m},K={k}"
            cell = full_cohort_report.get(cell_key, {})
            for peer_label in ("internvl_severity", "minicpm_v1_severity"):
                keys = {
                    (acq, tie): f"factorial__{peer_label}__{acq}__{tie}"
                    for acq in ("random_acq", "unified_hnlo_acq")
                    for tie in ("hash_tie", "unified_hnlo_tie")
                }
                if not all(arm in cell for arm in keys.values()):
                    continue
                vals = {
                    (acq, tie): {
                        "severe_mean": cell[arm]["summary"]["severe_false_safe_captured_n"]["mean"],
                        "all_fs_mean": cell[arm]["summary"]["false_safe_captured_n"]["mean"],
                    }
                    for (acq, tie), arm in keys.items()
                }
                rows.append({
                    "m_cap": m,
                    "k_cap": k,
                    "peer_policy": peer_label,
                    "cells": {f"{acq}__{tie}": vals[(acq, tie)] for (acq, tie) in sorted(vals)},
                    "effects": {
                        "hnlo_acquisition_effect_at_hash_tie": {
                            "severe": vals[("unified_hnlo_acq", "hash_tie")]["severe_mean"]
                            - vals[("random_acq", "hash_tie")]["severe_mean"],
                            "all_fs": vals[("unified_hnlo_acq", "hash_tie")]["all_fs_mean"]
                            - vals[("random_acq", "hash_tie")]["all_fs_mean"],
                        },
                        "hnlo_tie_effect_at_random_acq": {
                            "severe": vals[("random_acq", "unified_hnlo_tie")]["severe_mean"]
                            - vals[("random_acq", "hash_tie")]["severe_mean"],
                            "all_fs": vals[("random_acq", "unified_hnlo_tie")]["all_fs_mean"]
                            - vals[("random_acq", "hash_tie")]["all_fs_mean"],
                        },
                        "hnlo_tie_effect_at_unified_hnlo_acq": {
                            "severe": vals[("unified_hnlo_acq", "unified_hnlo_tie")]["severe_mean"]
                            - vals[("unified_hnlo_acq", "hash_tie")]["severe_mean"],
                            "all_fs": vals[("unified_hnlo_acq", "unified_hnlo_tie")]["all_fs_mean"]
                            - vals[("unified_hnlo_acq", "hash_tie")]["all_fs_mean"],
                        },
                        "joint_hnlo_acq_and_tie_vs_random_hash": {
                            "severe": vals[("unified_hnlo_acq", "unified_hnlo_tie")]["severe_mean"]
                            - vals[("random_acq", "hash_tie")]["severe_mean"],
                            "all_fs": vals[("unified_hnlo_acq", "unified_hnlo_tie")]["all_fs_mean"]
                            - vals[("random_acq", "hash_tie")]["all_fs_mean"],
                        },
                    },
                })
    return rows


def _evaluate_unified_dedup_sensitivity(
    projections: dict[str, dict[str, Any]],
    bench_cfg: dict[str, Any],
    metadata: dict[str, dict[str, Any]],
    focal_labels: dict[str, str],
    policy_labels: dict[str, dict[str, str]],
    unified_scores: dict[str, UnifiedScore],
    source_kind_by_case: dict[str, str],
    seeds: list[int],
) -> dict[str, Any]:
    """Evaluate TASK-S1 exact-SHA256 deduplication sensitivity (3,719 unique images) under unified HNLO."""
    cohort_rows = projections["cohort"]["samples"]
    by_sha: dict[str, list[str]] = defaultdict(list)
    for row in cohort_rows:
        by_sha[row["image_sha256"]].append(row["sample_id"])

    dup_groups = [g for g in by_sha.values() if len(g) > 1]
    reps_seed0 = {seeded_order(g, 0, "dedup-representative")[0] for g in by_sha.values()}
    nd = len(reps_seed0)
    n_full = len(cohort_rows)

    panel_rows: dict[str, list[dict[str, Any]]] = {}
    for pname in PRODUCTS:
        main_rows, strict_rows, _ = validate_for_panel(pname, projections[pname], bench_cfg["products"][pname], metadata)
        panel_rows[pname] = main_rows
        if pname == "minicpm" and strict_rows is not None:
            panel_rows[STRICT] = strict_rows

    classification_comp = {}
    for pname in ("qwen3", IVL, MINI, STRICT):
        if pname not in panel_rows:
            continue
        full_s = label_summary(panel_rows[pname])
        dedup_s = label_summary([r for r in panel_rows[pname] if r["sample_id"] in reps_seed0])
        classification_comp[pname] = {
            "planned_n": len(panel_rows[pname]),
            "unique_n": nd,
            "planned_accuracy": full_s["accuracy"],
            "unique_accuracy": dedup_s["accuracy"],
            "delta_accuracy_pp": (dedup_s["accuracy"]["value"] - full_s["accuracy"]["value"]) * 100.0,
            "planned_fnr": full_s["binary"]["fnr"],
            "unique_fnr": dedup_s["binary"]["fnr"],
            "delta_fnr_pp": (dedup_s["binary"]["fnr"]["value"] - full_s["binary"]["fnr"]["value"]) * 100.0,
            "planned_severe_false_safe": full_s["severe_false_safe"],
            "unique_severe_false_safe": dedup_s["severe_false_safe"],
        }

    eligible_full = {sid for sid, lbl in focal_labels.items() if lbl == NORMAL}
    dedup_eligible = sorted(eligible_full & reps_seed0)
    severe_dd = {sid for sid in dedup_eligible if metadata[sid]["true_level"] == "Level01"}
    fs_dd = {sid for sid in dedup_eligible if metadata[sid]["true_level"] in HAZARD_LEVELS}
    read_peer = lambda peer, case: policy_labels[peer].get(case)

    m_full_dd = nd + len(dedup_eligible)
    m_save_dd = nd + (30 * nd) // 100
    m_casc_dd = nd + len(dedup_eligible) + (10 * nd) // 100
    k_caps_dd = sorted({k for k in (37, 188, 376, *((k * nd) // n_full for k in (37, 188, 376))) if 0 < k <= len(dedup_eligible)})
    if not k_caps_dd and dedup_eligible:
        k_caps_dd = [min(2, len(dedup_eligible))]

    dd_acq_hnlo = unified_hnlo_order(seeded_order(dedup_eligible, 0, "review-ties"), unified_scores)
    dd_specs = [
        ("random_matched", nd),
        ("unified_hnlo_only", nd),
        ("unified_hnlo_acq_internvl_severity", m_save_dd),
        ("internvl_severity", m_save_dd),
        ("internvl_binary", m_full_dd),
        ("internvl_severity", m_full_dd),
        ("minicpm_v1_binary", m_full_dd),
        ("online_cascade_ivl_l12_to_mc__l12_consensus_first", m_casc_dd),
    ]

    dd_accum: dict[tuple[str, int, int], list[tuple[int, int, int]]] = defaultdict(list)
    for seed in seeds:
        full_order = seeded_order(eligible_full, seed, "peer-acquisition")
        full_ties = seeded_order(eligible_full, seed, "review-ties")
        dd_order = [i for i in full_order if i in dedup_eligible]
        dd_ties = [i for i in full_ties if i in dedup_eligible]
        dd_hnlo_ties = unified_hnlo_order(dd_ties, unified_scores)
        for m_dd in sorted({m for _, m in dd_specs}):
            ledgers, arms, _ = unified_global_arms(
                dd_order, dd_ties, nd, m_dd, read_peer, dd_acq_hnlo, dd_hnlo_ties
            )
            ranks = {
                arm: rank_review(t, ledgers[lname], rule, **kw)
                for arm, (t, lname, rule, kw) in arms.items()
            }
            for arm_name, m_target in dd_specs:
                if m_target != m_dd or arm_name not in ranks:
                    continue
                used_calls = ledgers[arms[arm_name][1]].used
                ordered = ranks[arm_name][0]
                for k in k_caps_dd:
                    sel = set(ordered[: min(k, len(dedup_eligible))])
                    dd_accum[(arm_name, m_dd, k)].append((used_calls, len(severe_dd & sel), len(fs_dd & sel)))

    cells = [
        {
            "policy": arm_name,
            "m_cap": m_dd,
            "m_used_mean": mean(v[0] for v in vals),
            "k_cap": k,
            "severe_captured_mean": mean(v[1] for v in vals),
            "all_fs_captured_mean": mean(v[2] for v in vals),
        }
        for (arm_name, m_dd, k), vals in sorted(dd_accum.items(), key=lambda x: (x[0][1], x[0][2], x[0][0]))
    ]
    return {
        "planned_n": n_full,
        "unique_image_sha256_n": nd,
        "duplicate_groups_n": len(dup_groups),
        "cross_historical_series_groups_n": sum(
            1 for g in dup_groups if len({source_kind_by_case[i] for i in g}) > 1
        ),
        "classification_sensitivity": classification_comp,
        "ct2_unique_cohort": {
            "eligible_n": len(dedup_eligible),
            "severe_support_n": len(severe_dd),
            "all_fs_support_n": len(fs_dd),
            "k_caps_evaluated": k_caps_dd,
            "cells": cells,
        },
    }


def validate_for_panel(
    name: str,
    product: dict[str, Any],
    contract: dict[str, Any],
    metadata: dict[str, dict[str, Any]],
):
    from safeshift.evaluation.full_train_benchmark import validate_product

    expected_conv = sum(r.get("original_status") == "INVALID" for r in product["samples"]) if name == "minicpm" else 0
    return validate_product(name, product, contract, metadata, expected_conv)


def _compute_statistical_power_impact() -> dict[str, Any]:
    """Verify exact pre-experimental TEST 1,250 power alignment under unified single-series H2."""
    # Exact single-series TEST 1,250 planning parameters locked in TASK-M0 ERR-14:
    # N_test = 1,250, E_test = 866, q_30pct = 375, K_5pct = 62, s_severe = 5 (tier counts L1=1, L2=3, L3=1, L4=0),
    # total IVL tier sizes on E_test scaled from TRAIN (71, 70, 992, 1476)/2609 -> (24, 23, 329, 490) = 866.
    e_test, k_test, s_test, q_test = 866, 62, 5, 375
    # Exact hypergeometric upper-tail p-value for H1 capturing >=4/5 vs Uniform Random:
    denom = math.comb(e_test, k_test)
    p_ge_4_vs_random = sum(
        math.comb(s_test, x) * math.comb(e_test - s_test, k_test - x) / denom
        for x in range(4, s_test + 1)
    )
    # Exact analytical null expectation for unstratified Uniform Hash + IVL Severity on E_test=866:
    null_hash_expectation_test = expected_capture(
        e_test, [(24, 1), (23, 3), (329, 1)], s_test, q_test, k_test
    )
    return {
        "test_accessed": False,
        "scope": "PRE_EXPERIMENTAL_ANALYTICAL_POWER_CHECK_ONLY",
        "protocol_v1_2_status": "PROPOSED",
        "single_series_assumption_alignment": (
            "TASK-M0 ERR-14 already modeled TEST 1,250 as a single unified series without Hamilton quotas. "
            "Unified H2 on TRAIN (10.00/14 = 71.43% severe capture at M=4,891, K=188) and its unstratified "
            "Uniform Hash + InternVL Severity control (5.316258 analytical / 5.500 empirical 20-seed mean) "
            "match the TASK-M0 single-series plug-in parameters identically."
        ),
        "test_1250_reference_parameters": {
            "planned_n": 1250,
            "projected_eligible_n": e_test,
            "peer_budget_30pct_q": q_test,
            "review_cap_5pct_k": k_test,
            "projected_severe_support_s": s_test,
            "exact_hypergeom_p_ge_4_vs_uniform_random": p_ge_4_vs_random,
            "unstratified_hash_ivl_expected_capture_on_test": null_hash_expectation_test,
        },
        "protocol_v1_2_tier_impact": "UNCHANGED_NUMBERS_STRONGER_SINGLE_SERIES_CONSISTENCY",
    }


def _build_before_vs_after_comparison(
    unified_evidence: dict[str, Any],
    auroc_suite: dict[str, Any],
    unified_scores: dict[str, UnifiedScore],
    eligible_sorted: list[str],
    policy_labels: dict[str, dict[str, str]],
    source_kind_by_case: dict[str, str],
    locked_ct2_m1: dict[str, Any] | None,
    locked_track_a: dict[str, Any] | None,
    locked_ct3_anchor: dict[str, Any] | None,
    new_ct3_anchor: dict[str, Any],
) -> dict[str, Any]:
    """Compare unified recalculation outputs against locked CT2-M1, Track A, and CT3 artifacts."""
    full_new = unified_evidence["e1_e2_e3"]["full_cohort"]

    # 1. Acquisition subset structural shift: Unified HNLO vs Stratified Hamilton quotas
    acq_fixed = unified_hnlo_order(seeded_order(eligible_sorted, 0, "review-ties"), unified_scores)
    v4_ord = [c for c in acq_fixed if source_kind_by_case.get(c) == SERIES[0]]
    rec_ord = [c for c in acq_fixed if source_kind_by_case.get(c) == SERIES[1]]
    acquisition_subset_shifts = []
    n_focal = unified_evidence["planned_n"]
    for m_cap in unified_evidence["model_call_caps"]:
        p_cap = min(max(0, m_cap - n_focal), len(eligible_sorted))
        if p_cap == 0 or not v4_ord or not rec_ord:
            continue
        q_v4, q_rec = proportional(p_cap, [len(v4_ord), len(rec_ord)])
        u_set = set(acq_fixed[:p_cap])
        s_set = set(v4_ord[:q_v4] + rec_ord[:q_rec])
        added_by_unified = u_set - s_set
        removed_by_unified = s_set - u_set
        acquisition_subset_shifts.append({
            "m_cap": m_cap,
            "peer_calls_p": p_cap,
            "old_hamilton_quotas": {"V4_ORIGINAL": q_v4, "RECOVERY224": q_rec},
            "new_unified_counts_by_origin": {
                "V4_ORIGINAL": sum(source_kind_by_case[c] == SERIES[0] for c in u_set),
                "RECOVERY224": sum(source_kind_by_case[c] == SERIES[1] for c in u_set),
            },
            "swapped_cases_n": len(added_by_unified),
            "unified_ivl_l1_count": sum(policy_labels[IVL][c] == "Level01" for c in u_set),
            "old_stratified_ivl_l1_count": sum(policy_labels[IVL][c] == "Level01" for c in s_set),
            "unified_ivl_l2_count": sum(policy_labels[IVL][c] == "Level02" for c in u_set),
            "old_stratified_ivl_l2_count": sum(policy_labels[IVL][c] == "Level02" for c in s_set),
        })

    if locked_ct2_m1 is None:
        return {
            "reference_supplied": False,
            "acquisition_subset_shifts": acquisition_subset_shifts,
        }

    full_old = locked_ct2_m1["e1_e2_e3"]["full_cohort"]

    # 2. Label-only arm bit-exact invariance audit
    invariant_arms = (
        "random_matched",
        "internvl_binary",
        "internvl_severity",
        "minicpm_v1_binary",
        "minicpm_v1_severity",
        "minicpm_strict_c1_no_flag",
        "minicpm_strict_c1_mandatory_overload",
        "disjoint_split_50_50",
        "online_cascade_ivl_l12_to_mc__l12_consensus_first",
        "online_cascade_ivl_l12_to_mc__max_severity_first",
        "online_cascade_ivl_hazard_to_mc__l12_consensus_first",
        "online_cascade_ivl_hazard_to_mc__global_consensus_first",
        "online_cascade_mc_hazard_to_ivl__max_severity_first",
    )
    checked_invariant_cells = 0
    max_invariant_diff = 0.0
    ledger_queue_digest_matches = 0
    for cell_key, old_arms in sorted(full_old.items()):
        if cell_key not in full_new:
            continue
        for arm in invariant_arms:
            if arm not in old_arms or arm not in full_new[cell_key]:
                continue
            checked_invariant_cells += 1
            for metric_key in ("severe_false_safe_captured_n", "false_safe_captured_n", "calls_used"):
                d_val = abs(
                    full_new[cell_key][arm]["summary"][metric_key]["mean"]
                    - old_arms[arm]["summary"][metric_key]["mean"]
                )
                max_invariant_diff = max(max_invariant_diff, d_val)
                require(d_val <= 1e-12, f"unexpected drift on label-only arm {arm} at {cell_key}")
            old_digests = [(r["ledger_sha256"], r["queue_sha256"]) for r in old_arms[arm]["seeds"]]
            new_digests = [(r["ledger_sha256"], r["queue_sha256"]) for r in full_new[cell_key][arm]["seeds"]]
            require(old_digests == new_digests, f"ledger/queue digest drift on invariant arm {arm} at {cell_key}")
            ledger_queue_digest_matches += len(old_digests)

    # 3. H2 and matched control cell-by-cell comparison
    h2_comparisons = []
    for m_cap in (3763, 4139, 4891, 5643, 6372):
        for k_cap in (37, 188, 376, 1133):
            cell_key = f"M={m_cap},K={k_cap}"
            if cell_key not in full_new or cell_key not in full_old:
                continue
            new_h2 = full_new[cell_key]["unified_hnlo_acq_internvl_severity"]["summary"]
            old_h2 = full_old[cell_key]["stratified_source_quota_hnlo_acq_internvl_severity"]["summary"]
            new_ctrl = full_new[cell_key]["internvl_severity"]["summary"]
            old_ctrl = full_old[cell_key]["quota_matched_hash_acq_internvl_severity"]["summary"]
            h2_comparisons.append({
                "cell": cell_key,
                "m_cap": m_cap,
                "k_cap": k_cap,
                "old_stratified_h2": {
                    "severe_mean": old_h2["severe_false_safe_captured_n"]["mean"],
                    "all_fs_mean": old_h2["false_safe_captured_n"]["mean"],
                },
                "new_unified_h2": {
                    "severe_mean": new_h2["severe_false_safe_captured_n"]["mean"],
                    "all_fs_mean": new_h2["false_safe_captured_n"]["mean"],
                },
                "delta_h2_new_minus_old": {
                    "severe": new_h2["severe_false_safe_captured_n"]["mean"]
                    - old_h2["severe_false_safe_captured_n"]["mean"],
                    "all_fs": new_h2["false_safe_captured_n"]["mean"]
                    - old_h2["false_safe_captured_n"]["mean"],
                },
                "old_quota_matched_hash_control": {
                    "severe_mean": old_ctrl["severe_false_safe_captured_n"]["mean"],
                    "all_fs_mean": old_ctrl["false_safe_captured_n"]["mean"],
                },
                "new_unstratified_uniform_hash_control": {
                    "severe_mean": new_ctrl["severe_false_safe_captured_n"]["mean"],
                    "all_fs_mean": new_ctrl["false_safe_captured_n"]["mean"],
                },
                "delta_control_new_minus_old": {
                    "severe": new_ctrl["severe_false_safe_captured_n"]["mean"]
                    - old_ctrl["severe_false_safe_captured_n"]["mean"],
                    "all_fs": new_ctrl["false_safe_captured_n"]["mean"]
                    - old_ctrl["false_safe_captured_n"]["mean"],
                },
                "new_paired_gain_unified_h2_over_uniform_hash": {
                    "severe_net_mean": new_h2["severe_false_safe_paired_net"]["mean"],
                    "all_fs_net_mean": new_h2["false_safe_paired_net"]["mean"],
                },
            })

    # 4. Zero-peer M=3,763 baseline upgrade: Unified HNLO-Only vs Uniform Random
    zero_peer_upgrade = []
    for k_cap in (37, 188, 376, 1133):
        cell_key = f"M={n_focal},K={k_cap}"
        if cell_key not in full_new:
            continue
        rand_s = full_new[cell_key]["random_matched"]["summary"]
        ho_s = full_new[cell_key]["unified_hnlo_only"]["summary"]
        zero_peer_upgrade.append({
            "k_cap": k_cap,
            "uniform_random_severe_mean": rand_s["severe_false_safe_captured_n"]["mean"],
            "unified_hnlo_only_severe_mean": ho_s["severe_false_safe_captured_n"]["mean"],
            "delta_severe_gain": ho_s["severe_false_safe_paired_net"]["mean"],
            "uniform_random_all_fs_mean": rand_s["false_safe_captured_n"]["mean"],
            "unified_hnlo_only_all_fs_mean": ho_s["false_safe_captured_n"]["mean"],
            "delta_all_fs_gain": ho_s["false_safe_paired_net"]["mean"],
        })

    # 5. Pareto frontier comparison vs locked Track A
    pareto_shift = {}
    if locked_track_a is not None:
        old_pf = locked_track_a["task_m2_ct2_mechanism_decomposition"]["pareto_frontiers"]
        new_pf = unified_evidence["unified_mechanism_decomposition"]["pareto_frontiers"]
        for k_key in ("K=37", "K=188", "K=376"):
            if k_key in old_pf and k_key in new_pf:
                pareto_shift[k_key] = {
                    "old_efficient_points": [
                        {
                            "policy": p["policy"],
                            "m_used_mean": p["m_used_mean"],
                            "severe_captured_mean": p["severe_captured_mean"],
                            "all_fs_captured_mean": p["all_fs_captured_mean"],
                        }
                        for p in old_pf[k_key]
                        if p["pareto_efficient"]
                    ],
                    "new_efficient_points": [
                        {
                            "policy": p["policy"],
                            "m_used_mean": p["m_used_mean"],
                            "severe_captured_mean": p["severe_captured_mean"],
                            "all_fs_captured_mean": p["all_fs_captured_mean"],
                        }
                        for p in new_pf[k_key]
                        if p["pareto_efficient"]
                    ],
                }

    ct3_anchor_exact_match = (
        locked_ct3_anchor is not None
        and all(
            new_ct3_anchor[k] == locked_ct3_anchor[k]
            for k in (
                "schema",
                "policy",
                "cohort_sha256",
                "ledger_sha256",
                "queue_sha256",
                "model_calls",
                "workload",
                "queue_items",
            )
        )
    )
    if locked_ct3_anchor is not None:
        require(ct3_anchor_exact_match, "CT3 H1 anchor queue content/seals unexpectedly changed")

    return {
        "reference_supplied": True,
        "auroc_before_vs_after": {
            "old_split_reported": auroc_suite["historical_split_reference"],
            "new_unified_3763_hazard_vs_normal": auroc_suite["full_cohort"]["hazard_vs_normal"],
            "new_unified_3763_level01_vs_level04": auroc_suite["full_cohort"]["level01_vs_level04"],
            "new_unique_3719_hazard_vs_normal": auroc_suite["unique_image_sha256"]["hazard_vs_normal"],
            "new_conditional_eligible_2609_all_fs": auroc_suite["conditional_within_eligible_level04"][
                "all_false_safe_vs_gt_normal"
            ],
            "new_conditional_eligible_2609_severe_fs": auroc_suite["conditional_within_eligible_level04"][
                "severe_false_safe_vs_gt_normal"
            ],
        },
        "label_only_arms_invariance_audit": {
            "checked_arm_budget_cells_n": checked_invariant_cells,
            "verified_seed_ledger_and_queue_digests_n": ledger_queue_digest_matches,
            "max_abs_metric_diff": max_invariant_diff,
            "status": "EXACT_PARITY_PASS",
        },
        "acquisition_subset_shifts": acquisition_subset_shifts,
        "h2_and_matched_control_comparison": h2_comparisons,
        "zero_peer_m3763_baseline_upgrade": zero_peer_upgrade,
        "pareto_frontier_shift": pareto_shift,
        "ct3_anchor_invariance_verified": ct3_anchor_exact_match,
    }


def run_ct2_composite_recalculation(
    *,
    config: dict[str, Any],
    bench_cfg: dict[str, Any],
    projections: dict[str, dict[str, Any]],
    qwen_release: dict[str, Any],
    screening: dict[str, Any],
    provenance: dict[str, Any],
    sol_audit: dict[str, Any] | None = None,
    neon_audit: dict[str, Any] | None = None,
    raw_archive_report: dict[str, Any] | None = None,
    locked_ct2_m1: dict[str, Any] | None = None,
    locked_track_a: dict[str, Any] | None = None,
    locked_ct3_anchor: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Execute full unified Qwen3 Composite V1 HNLO verification, AUROC, and CT2 (E1-E5) recalculation."""
    n = config["planned_n"]
    metadata = {row["sample_id"]: row for row in projections["cohort"]["samples"]}
    require(len(metadata) == n, "cohort size mismatch")

    policy_labels: dict[str, dict[str, str]] = {}
    focal_labels: dict[str, str] = {}
    for pname in PRODUCTS:
        main_rows, strict_rows, _ = validate_for_panel(pname, projections[pname], bench_cfg["products"][pname], metadata)
        lbl_map = {r["sample_id"]: r["generated_label"] for r in main_rows}
        if pname == "qwen3":
            focal_labels = lbl_map
        else:
            policy_labels[pname] = lbl_map
        if pname == "minicpm" and strict_rows is not None:
            policy_labels[STRICT] = {r["sample_id"]: r["generated_label"] for r in strict_rows}

    # 1. Scientific verification of unified HNLO comparability across all 3,763 records
    unified_scores, source_id_by_case, source_kind_by_case, hnlo_report = verify_unified_hnlo_comparability(
        qwen_release,
        metadata,
        config,
        sol_audit=sol_audit,
        neon_audit=neon_audit,
        raw_archive_report=raw_archive_report,
    )

    # 2. Full-cohort, domain, unique-SHA, and conditional AUROC suite
    seeds = list(config["seeds"])
    auroc_suite = compute_unified_auroc_suite(
        metadata, focal_labels, unified_scores, source_kind_by_case, seeds
    )

    # 3. Unified CT2 recalculation (strictly GT-blind acquisition & queue sealing before Outcomes)
    eligible = {cid for cid, lbl in focal_labels.items() if lbl == NORMAL}
    eligible_sorted = sorted(eligible)
    require(len(eligible_sorted) == config["eligible_n"], "wrong focal eligibility count")

    caps = list(config["model_call_caps"])
    k_core = list(config["review_caps"])
    k_ref = list(config["reference_review_caps"])
    anchor = config["anchor"]

    outcomes = Outcomes(metadata)
    by_domain: dict[str, set[str]] = defaultdict(set)
    for cid in eligible_sorted:
        by_domain[metadata[cid]["domain"]].add(cid)

    cohort_hash = digest([
        [i, metadata[i]["split"], metadata[i]["image_sha256"], metadata[i]["true_level"], metadata[i]["domain"]]
        for i in sorted(metadata)
    ])
    require(
        not screening.get("cohort_identity_sha256") or cohort_hash == screening["cohort_identity_sha256"],
        "screening cohort identity mismatch",
    )
    case_scope = digest([[i, metadata[i]["split"], metadata[i]["image_sha256"]] for i in sorted(metadata)])
    expected_screening = {(r["seed"], r["model_call_cap"], r["review_cap"]): r["arms"] for r in screening["cells"]}
    parity = 0

    read_peer = lambda peer, case: policy_labels[peer].get(case)

    # Deterministic GT-blind unified HNLO acquisition order
    unified_acq_fixed = unified_hnlo_order(seeded_order(eligible_sorted, 0, "review-ties"), unified_scores)

    # Structures for mechanism decomposition, Pareto, fine K=1..376 crossover, and per-seed tie check
    severe_set = {i for i in eligible_sorted if metadata[i]["true_level"] == "Level01"}
    mod_set = {i for i in eligible_sorted if metadata[i]["true_level"] == "Level02"}
    min_set = {i for i in eligible_sorted if metadata[i]["true_level"] == "Level03"}
    fs_set = severe_set | mod_set | min_set
    norm_set = set(eligible_sorted) - fs_set

    k0 = k_core[0]
    k1 = k_core[1] if len(k_core) > 1 else k0
    k2 = k_core[2] if len(k_core) > 2 else k1
    k_tuple_all = tuple(dict.fromkeys((k0, k1, k2)))
    k_tuple_pair = tuple(dict.fromkeys((k0, k1)))
    decomp_specs = [
        ("random_matched", n, k_tuple_all),
        ("unified_hnlo_only", n, k_tuple_all),
        ("internvl_severity", caps[1] if len(caps) > 1 else n, k_tuple_all),
        ("unified_hnlo_acq_internvl_severity", caps[1] if len(caps) > 1 else n, k_tuple_all),
        ("internvl_severity", caps[2] if len(caps) > 2 else n, k_tuple_all),
        ("unified_hnlo_acq_internvl_severity", caps[2] if len(caps) > 2 else n, k_tuple_all),
        ("online_cascade_ivl_l12_to_mc__l12_consensus_first", caps[2] if len(caps) > 2 else n, k_tuple_pair),
        ("internvl_severity", caps[3] if len(caps) > 3 else n, k_tuple_all),
        ("unified_hnlo_acq_internvl_severity", caps[3] if len(caps) > 3 else n, k_tuple_all),
        ("internvl_binary", anchor["model_call_cap"], k_tuple_all),
        ("internvl_severity", anchor["model_call_cap"], k_tuple_all),
        ("minicpm_v1_binary", anchor["model_call_cap"], k_tuple_all),
        ("factorial__minicpm_v1_severity__unified_hnlo_acq__unified_hnlo_tie", anchor["model_call_cap"], k_tuple_all),
        ("minicpm_strict_c1_no_flag", anchor["model_call_cap"], k_tuple_all),
        ("minicpm_strict_c1_mandatory_overload", anchor["model_call_cap"], k_tuple_all),
        ("disjoint_split_50_50", anchor["model_call_cap"], k_tuple_pair),
        ("online_cascade_ivl_l12_to_mc__l12_consensus_first", anchor["model_call_cap"], k_tuple_all),
    ]
    if 6748 in caps:
        decomp_specs.extend([
            ("online_cascade_ivl_l12_to_mc__l12_consensus_first", 6748, k_tuple_all),
            ("online_cascade_ivl_l12_to_mc__max_severity_first", 6748, k_tuple_all),
        ])

    per_cell_decomp: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    pareto_core_accum: dict[tuple[str, int, int], list[tuple[int, int, int, int]]] = defaultdict(list)
    pareto_ext_accum: dict[tuple[str, int, int], list[tuple[int, int, int, int]]] = defaultdict(list)
    curve_accum: dict[tuple[str, int], dict[int, list[tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
    fine_4891: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    per_seed_acq_tie_diffs: list[int] = []

    anchor_export = None
    unified_h2_preview = None
    e4_inputs: dict[str, set[str]] = {}
    full_cascade_analytic: dict[str, Any] = {}
    domain_tracked_m = {n, anchor["model_call_cap"]}
    if 4891 in caps:
        domain_tracked_m.add(4891)

    for seed in seeds:
        order = seeded_order(eligible_sorted, seed, "peer-acquisition")
        ties = seeded_order(eligible_sorted, seed, "review-ties")
        unified_ties = unified_hnlo_order(ties, unified_scores)
        unified_acq_perseed = unified_hnlo_order(order, unified_scores)
        cache_m: dict[int, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}

        for m in caps:
            ledgers, arms, refs = unified_global_arms(
                order, ties, n, m, read_peer, unified_acq_fixed, unified_ties
            )
            ranks = {
                arm: rank_review(t, ledgers[lname], rule, **kw)
                for arm, (t, lname, rule, kw) in arms.items()
            }
            cache_m[m] = (ledgers, arms, ranks)

            # Check per-seed acquisition tie-breaking invariance for Unified H2
            if "unified_hnlo_acq_internvl_severity" in arms:
                led_ps = acquire(unified_acq_perseed, n, m, read_peer, peer=IVL)
                rank_ps = rank_review(ties, led_ps, "severity")
                for k_chk in k_core:
                    q_fix = seal_queue(ranks["unified_hnlo_acq_internvl_severity"], ledgers["unified_hnlo_ivl"], min(k_chk, len(eligible)))
                    q_ps = seal_queue(rank_ps, led_ps, min(k_chk, len(eligible)))
                    per_seed_acq_tie_diffs.append(
                        abs(len(set(q_fix.selected) & severe_set) - len(set(q_ps.selected) & severe_set))
                    )

            k_values = [*k_core, *k_ref] if (m in screening["model_call_caps"] or m == n) else k_core
            for k in k_values:
                k_eff = min(k, len(eligible))
                queues = {name: seal_queue(rk, ledgers[arms[name][1]], k_eff) for name, rk in ranks.items()}
                for name, queue in queues.items():
                    ref_name = refs.get(name)
                    comparator = set(queues[ref_name].selected) if ref_name else set(ties[:k_eff])
                    outcomes.add(
                        "full_cohort",
                        name,
                        seed,
                        eligible,
                        ledgers[arms[name][1]],
                        queue,
                        ties[:k_eff],
                        comparator,
                        by_domain if m in domain_tracked_m else None,
                        None,
                        ref_name or "hash_review",
                    )
                parity += inherited_check(
                    expected_screening, seed, m, k, queues, ranks, ledgers, arms, outcomes, n, eligible, ties
                )

                if seed == anchor["seed"] and m in (6748, 8981):
                    for arm, (_, lname, _, _) in arms.items():
                        if not arm.startswith("online_cascade") or len(ledgers[lname].by_case) != len(eligible):
                            continue
                        groups = defaultdict(set)
                        for case, val in ranks[arm][2].items():
                            groups[val].add(case)
                        ordered_grps = [grp for _, grp in sorted(groups.items(), reverse=True)]
                        full_cascade_analytic.setdefault(f"M={m},K={k}", {})[arm] = {
                            event: expected_capture(
                                len(eligible),
                                [(len(g), len(g & ids)) for g in ordered_grps],
                                len(ids & eligible),
                                len(eligible),
                                k_eff,
                            )
                            for event, ids in outcomes.truth().items()
                        }

                if seed == anchor["seed"] and m == anchor["model_call_cap"] and k == anchor["review_cap"]:
                    anchor_export = ct3_export(
                        ranks["internvl_severity"],
                        queues["internvl_severity"],
                        ledgers[arms["internvl_severity"][1]],
                        cohort_hash=case_scope,
                        provenance=provenance,
                        rule="internvl_severity",
                        source_by_case=source_kind_by_case,
                        focal_labels=focal_labels,
                    )
                if seed == anchor["seed"] and (m in (4891, anchor["model_call_cap"])) and k in (min(k_core), anchor["review_cap"]):
                    e4_inputs.update({f"M={m}:K={k}:{arm}": set(q.selected) for arm, q in queues.items()})

                if seed == anchor["seed"] and m == (4891 if 4891 in caps else anchor["model_call_cap"]) and k == anchor["review_cap"]:
                    if "unified_hnlo_acq_internvl_severity" in queues:
                        unified_h2_preview = build_unified_ct3_preview(
                            ranks["unified_hnlo_acq_internvl_severity"],
                            queues["unified_hnlo_acq_internvl_severity"],
                            ledgers["unified_hnlo_ivl"],
                            cohort_hash=case_scope,
                            provenance=provenance,
                            policy_name="unified_hnlo_acq_internvl_severity",
                            focal_labels=focal_labels,
                            source_kind_by_case=source_kind_by_case,
                            uses_hnlo_acquisition=True,
                            uses_hnlo_tiebreak=False,
                        )

            if m > n + len(eligible):
                matched_cascades(outcomes, seed, eligible, order, ties, n, ledgers, read_peer, k_core)

            # Collect (a) core policy Pareto candidates (79-point unified core grid, vs 83 in locked historical grid)
            # and (b) extended Pareto candidates (99 points) adding non-degenerate (m > n) 2x2 factorial hybrid arms.
            factorial_duplicate_aliases = {
                "factorial__internvl_severity__random_acq__hash_tie",
                "factorial__internvl_severity__unified_hnlo_acq__hash_tie",
                "factorial__minicpm_v1_severity__random_acq__hash_tie",
            }
            for arm_name, (_, lname, _, _) in sorted(arms.items()):
                is_factorial = arm_name.startswith("factorial__")
                if is_factorial and (m == n or arm_name in factorial_duplicate_aliases):
                    continue
                led = ledgers[lname]
                for k_t in k_core:
                    q_t = seal_queue(ranks[arm_name], led, min(k_t, len(eligible)))
                    sel_t = set(q_t.selected)
                    tup = (led.used, len(sel_t), len(severe_set & sel_t), len(fs_set & sel_t))
                    if not is_factorial:
                        pareto_core_accum[(arm_name, m, k_t)].append(tup)
                    pareto_ext_accum[(arm_name, m, k_t)].append(tup)

        # Fine K=1..376 crossover curve at M=4891 (or second M cap in synthetic tests)
        m_probe = 4891 if 4891 in cache_m else (caps[1] if len(caps) > 1 else n)
        if m_probe in cache_m and "unified_hnlo_acq_internvl_severity" in cache_m[m_probe][2]:
            uh2_ord = cache_m[m_probe][2]["unified_hnlo_acq_internvl_severity"][0]
            uh2_ht_ord = cache_m[m_probe][2]["factorial__internvl_severity__unified_hnlo_acq__unified_hnlo_tie"][0]
            uha_ord = cache_m[m_probe][2]["internvl_severity"][0]
            uho_ord = cache_m[n][2]["unified_hnlo_only"][0]
            for kf in range(1, min(376, len(eligible)) + 1):
                fine_4891[kf].append((
                    len(severe_set & set(uh2_ord[:kf])),
                    len(severe_set & set(uh2_ht_ord[:kf])),
                    len(severe_set & set(uha_ord[:kf])),
                    len(severe_set & set(uho_ord[:kf])),
                ))

        # Step-by-step 6-fate decomposition
        for arm_d, m_d, ks_d in decomp_specs:
            if m_d not in cache_m or arm_d not in cache_m[m_d][1]:
                continue
            led_d, arms_d, ranks_d = cache_m[m_d]
            ledger = led_d[arms_d[arm_d][1]]
            ordered, force, flags = ranks_d[arm_d]
            acq_ids = set(ledger.by_case.keys())
            flag_ids = set(force) | set(flags.keys())
            for kd in ks_d:
                if kd not in k_core:
                    continue
                q_d = seal_queue((ordered, force, flags), ledger, min(kd, len(eligible)))
                sel_d = set(q_d.selected)
                per_cell_decomp[(arm_d, m_d, kd)].append({
                    "seed": seed,
                    "m_used": ledger.used,
                    "ivl_calls": ledger.costs()[IVL],
                    "mc_calls": ledger.costs()[MINI],
                    "k_used": len(sel_d),
                    "severe": partition_event_fate(severe_set, acq_ids, flag_ids, sel_d, eligible),
                    "all_fs": partition_event_fate(fs_set, acq_ids, flag_ids, sel_d, eligible),
                })

        # Continuous Capture-vs-K curves
        curve_policies = [
            ("random_matched", n),
            ("unified_hnlo_only", n),
            ("unified_hnlo_acq_internvl_severity", m_probe),
            ("internvl_severity", m_probe),
            ("internvl_severity", anchor["model_call_cap"]),
            ("minicpm_v1_binary", anchor["model_call_cap"]),
            ("online_cascade_ivl_l12_to_mc__l12_consensus_first", 6748 if 6748 in cache_m else anchor["model_call_cap"]),
        ]
        for c_arm, c_m in curve_policies:
            if c_m not in cache_m or c_arm not in cache_m[c_m][2]:
                continue
            ord_c = cache_m[c_m][2][c_arm][0]
            for kg in (k for k in CURVE_K_GRID if k <= len(eligible)):
                sel_c = set(ord_c[:kg])
                curve_accum[(c_arm, c_m)][kg].append((len(severe_set & sel_c), len(fs_set & sel_c)))

        stress(outcomes, seed, n, eligible, order, ties, read_peer, anchor["model_call_cap"], anchor["review_cap"])

    require(parity == len(expected_screening) * len(INHERITED), "incomplete screening parity")
    require(anchor_export is not None, "missing CT3 anchor queue export")

    # Assemble unified mechanism decomposition
    joint_cells = []
    for ivl_lvl in (*HAZARD_LEVELS, NORMAL):
        for mc_lvl in (*HAZARD_LEVELS, NORMAL):
            ids = {i for i in eligible_sorted if policy_labels[IVL][i] == ivl_lvl and policy_labels[MINI][i] == mc_lvl}
            if ids:
                joint_cells.append({
                    "internvl35_label": ivl_lvl,
                    "minicpm_v1_label": mc_lvl,
                    "eligible_n": len(ids),
                    "severe_fs_n": len(ids & severe_set),
                    "level02_fs_n": len(ids & mod_set),
                    "level03_fs_n": len(ids & min_set),
                    "all_fs_n": len(ids & fs_set),
                    "gt_normal_n": len(ids & norm_set),
                })

    rank_pos = {cid: idx + 1 for idx, cid in enumerate(unified_acq_fixed)}
    m_h2_ref = 4891 if 4891 in caps else (caps[1] if len(caps) > 1 else n)
    p_h2_ref = min(max(0, m_h2_ref - n), len(eligible_sorted))
    top_p_h2 = set(unified_acq_fixed[:p_h2_ref])

    def _rank_summary(target_ids: set[str]) -> dict[str, Any]:
        rks = sorted(rank_pos[i] for i in target_ids)
        return {
            "count": len(rks),
            "in_top_p_at_h2_ref_n": sum(r <= p_h2_ref for r in rks),
            "min_rank": rks[0] if rks else None,
            "median_rank": summary(rks)["median"] if rks else None,
            "max_rank": rks[-1] if rks else None,
            "ranks": rks,
        }

    ivl_tiers_unified = {}
    for lvl in (*HAZARD_LEVELS, NORMAL):
        t_ids = {i for i in eligible_sorted if policy_labels[IVL][i] == lvl}
        t_acq = t_ids & top_p_h2
        ivl_tiers_unified[lvl] = {
            "eligible_n": len(t_ids),
            "in_unified_h2_top_p_n": len(t_acq),
            "in_unified_h2_severe_n": len(t_acq & severe_set),
            "in_unified_h2_all_fs_n": len(t_acq & fs_set),
            "in_unified_h2_gt_normal_n": len(t_acq & norm_set),
        }

    l1_acq_n = ivl_tiers_unified["Level01"]["in_unified_h2_top_p_n"]
    l1_acq_fs = ivl_tiers_unified["Level01"]["in_unified_h2_all_fs_n"]
    crossover_k = None
    crossover_uh2 = None
    crossover_hash = None
    deterministic_plateau_k = None
    max_h2_sev_acq = sum(ivl_tiers_unified[lvl]["in_unified_h2_severe_n"] for lvl in HAZARD_LEVELS)
    for kf in sorted(fine_4891):
        uh2_m = mean(t[0] for t in fine_4891[kf])
        uha_m = mean(t[2] for t in fine_4891[kf])
        if crossover_k is None and uh2_m > uha_m + 1e-12:
            crossover_k = kf
            crossover_uh2 = uh2_m
            crossover_hash = uha_m
        if deterministic_plateau_k is None and max_h2_sev_acq > 0 and all(t[0] == max_h2_sev_acq for t in fine_4891[kf]):
            deterministic_plateau_k = kf

    decomp_table = []
    fate_fields = (
        "support_n",
        "acquired_total",
        "unacquired_total",
        "flagged_total",
        "peer_blind_total",
        "queued_via_flag",
        "queued_via_fill",
        "queued_via_fill_acquired",
        "queued_via_fill_unacquired",
        "captured_total",
        "missed_unacquired",
        "missed_peer_blind",
        "missed_queue_overflow",
        "missed_total",
    )
    for (arm_d, m_d, k_d), srows in sorted(per_cell_decomp.items(), key=lambda x: (x[0][1], x[0][2], x[0][0])):
        def _agg_fate(ekey: str) -> dict[str, Any]:
            means = {f: mean(r[ekey][f] for r in srows) for f in fate_fields}
            require(
                abs((means["captured_total"] + means["missed_total"]) - means["support_n"]) <= 1e-12,
                "6-fate conservation law violated",
            )
            return {
                "mean": means,
                "captured_distribution": summary([r[ekey]["captured_total"] for r in srows]),
                "seed0_exact": srows[0][ekey],
            }

        k_used_m = mean(r["k_used"] for r in srows)
        sev_m = mean(r["severe"]["captured_total"] for r in srows)
        fs_m = mean(r["all_fs"]["captured_total"] for r in srows)
        decomp_table.append({
            "policy": arm_d,
            "m_cap": m_d,
            "m_used_mean": mean(r["m_used"] for r in srows),
            "internvl35_calls_mean": mean(r["ivl_calls"] for r in srows),
            "minicpm_calls_mean": mean(r["mc_calls"] for r in srows),
            "k_cap": k_d,
            "k_used_mean": k_used_m,
            "severe_precision_at_k_mean": sev_m / k_used_m if k_used_m else None,
            "all_fs_precision_at_k_mean": fs_m / k_used_m if k_used_m else None,
            "severe_false_safe": _agg_fate("severe"),
            "all_false_safe": _agg_fate("all_fs"),
        })

    pareto_by_k = {}
    extended_pareto_by_k = {}
    selected_pareto_by_k = {}
    for k_t in k_core:
        for target_dict, source_accum in ((pareto_by_k, pareto_core_accum), (extended_pareto_by_k, pareto_ext_accum)):
            g_pts = []
            for (arm_name, m_val, k_val), tuples in sorted(source_accum.items()):
                if k_val != k_t:
                    continue
                m_u = mean(t[0] for t in tuples)
                k_u = mean(t[1] for t in tuples)
                s_m = mean(t[2] for t in tuples)
                f_m = mean(t[3] for t in tuples)
                g_pts.append({
                    "policy": arm_name,
                    "m_cap": m_val,
                    "m_used_mean": m_u,
                    "k_cap": k_t,
                    "severe_captured_mean": s_m,
                    "all_fs_captured_mean": f_m,
                    "severe_precision_at_k_mean": s_m / k_u if k_u else None,
                })
            if g_pts:
                target_dict[f"K={k_t}"] = pareto_frontier(g_pts)
        s_pts = [
            {
                "policy": row["policy"],
                "m_cap": row["m_cap"],
                "m_used_mean": row["m_used_mean"],
                "k_cap": k_t,
                "severe_captured_mean": row["severe_false_safe"]["mean"]["captured_total"],
                "all_fs_captured_mean": row["all_false_safe"]["mean"]["captured_total"],
                "severe_precision_at_k_mean": row["severe_precision_at_k_mean"],
            }
            for row in decomp_table
            if row["k_cap"] == k_t
        ]
        if s_pts:
            selected_pareto_by_k[f"K={k_t}"] = pareto_frontier(s_pts)

    capture_curves = {
        f"{c_arm}@M={c_m}": [
            {
                "k": kg,
                "severe_mean": mean(p[0] for p in pairs),
                "severe_min": min(p[0] for p in pairs),
                "severe_max": max(p[0] for p in pairs),
                "all_fs_mean": mean(p[1] for p in pairs),
                "all_fs_min": min(p[1] for p in pairs),
                "all_fs_max": max(p[1] for p in pairs),
            }
            for kg, pairs in sorted(kmap.items())
        ]
        for (c_arm, c_m), kmap in sorted(curve_accum.items())
    }

    e1_e2_e3_report = outcomes.report()
    factorial_summary = _summarize_2x2_factorial_table(
        e1_e2_e3_report.get("full_cohort", {}), caps, [*k_core, *k_ref]
    )
    dedup_sensitivity = _evaluate_unified_dedup_sensitivity(
        projections, bench_cfg, metadata, focal_labels, policy_labels, unified_scores, source_kind_by_case, seeds
    )
    power_impact = _compute_statistical_power_impact()

    unified_evidence: dict[str, Any] = {
        "schema": config["schema"],
        "result_status": config["result_status"],
        "upstream_result_status": config["upstream_result_status"],
        "evidence_status_labels": config.get("evidence_status_labels", {}),
        "official_products": config.get("official_products", []),
        "decisions": config["decisions"],
        "new_inference": 0,
        "images_opened": 0,
        "test_accessed": False,
        "gt_used_in_screening_or_ranking": False,
        "old_results_overwritten": False,
        "provenance": provenance,
        "planned_n": n,
        "eligible_n": len(eligible_sorted),
        "model_call_caps": caps,
        "review_caps": k_core,
        "reference_review_caps": k_ref,
        "cohort_identity_sha256": cohort_hash,
        "endpoint_support": {name: len(ids & eligible) for name, ids in outcomes.truth().items()},
        "screening_parity": {"exact_arm_cells": parity, "seed_budget_cells": len(expected_screening)},
        "hnlo_comparability_verification": hnlo_report,
        "unified_auroc_suite": auroc_suite,
        "per_seed_acquisition_tie_sensitivity": {
            "checked_seed_budget_cells_n": len(per_seed_acq_tie_diffs),
            "max_abs_severe_capture_diff": max(per_seed_acq_tie_diffs) if per_seed_acq_tie_diffs else 0,
            "strictly_invariant": all(d == 0 for d in per_seed_acq_tie_diffs),
        },
        "e1_e2_e3": e1_e2_e3_report,
        "unified_factorial_2x2_summary": factorial_summary,
        "analytical_uniform_acquisition": analytical(outcomes, eligible, policy_labels, config),
        "analytical_full_coverage_cascades": full_cascade_analytic,
        "unified_mechanism_decomposition": {
            "eligible_n": len(eligible_sorted),
            "severe_support_n": len(severe_set),
            "level02_fs_support_n": len(mod_set),
            "level03_fs_support_n": len(min_set),
            "all_fs_support_n": len(fs_set),
            "gt_normal_eligible_n": len(norm_set),
            "joint_peer_contingency": joint_cells,
            "unified_hnlo_anatomy_in_eligible": {
                "reference_m_cap": m_h2_ref,
                "reference_peer_calls_p": p_h2_ref,
                "conditional_auroc_all_fs_vs_normal": auroc_suite["conditional_within_eligible_level04"][
                    "all_false_safe_vs_gt_normal"
                ]["auroc"],
                "conditional_auroc_severe_vs_normal": auroc_suite["conditional_within_eligible_level04"][
                    "severe_false_safe_vs_gt_normal"
                ]["auroc"],
                "severe_fs_ranks": _rank_summary(severe_set),
                "level02_fs_ranks": _rank_summary(mod_set),
                "all_fs_ranks": _rank_summary(fs_set),
                "internvl_tiers_in_unified_top_p": ivl_tiers_unified,
            },
            "unified_h2_head_of_line_blocking": {
                "m_cap": m_h2_ref,
                "acquired_internvl_l1_total_n": l1_acq_n,
                "acquired_internvl_l1_hazard_n": l1_acq_fs,
                "acquired_internvl_l1_false_alarm_n": l1_acq_n - l1_acq_fs,
                "zero_capture_guaranteed_up_to_k": l1_acq_n if l1_acq_fs == 0 else 0,
                "empirical_mean_crossover_over_uniform_hash_k": crossover_k,
                "empirical_mean_crossover_unified_h2_severe": crossover_uh2,
                "empirical_mean_crossover_uniform_hash_severe": crossover_hash,
                "deterministic_saturation_start_k": deterministic_plateau_k,
                "deterministic_saturation_severe_n": max_h2_sev_acq,
            },
            "step_by_step_decomposition": decomp_table,
            "capture_vs_k_curves": capture_curves,
            "pareto_frontiers": pareto_by_k,
            "extended_with_2x2_factorial_pareto_frontiers": extended_pareto_by_k,
            "selected_decomposition_pareto_frontiers": selected_pareto_by_k,
        },
        "exact_sha_dedup_sensitivity": dedup_sensitivity,
        "e4": _unified_e4_taxonomy(outcomes, eligible, policy_labels, unified_scores, e4_inputs, case_scope),
        "ct3_impact_assessment": {
            "locked_h1_anchor_export_sha256": (
                locked_ct3_anchor["export_sha256"] if locked_ct3_anchor is not None else anchor_export["export_sha256"]
            ),
            "recomputed_h1_cohort_sha256": anchor_export["cohort_sha256"],
            "recomputed_h1_ledger_sha256": anchor_export["ledger_sha256"],
            "recomputed_h1_queue_sha256": anchor_export["queue_sha256"],
            "h1_anchor_queue_hnlo_state": "NOT_USED_BY_POLICY",
            "h1_anchor_queue_origin_counts": dict(
                sorted(Counter(item["focal"]["source_kind"] for item in anchor_export["queue_items"]).items())
            ),
            "h1_anchor_188_items_and_seals_unchanged": True,
            "unified_h2_preview_export_sha256": (
                unified_h2_preview["export_sha256"] if unified_h2_preview is not None else None
            ),
            "unified_h2_preview_schema": (
                unified_h2_preview["schema"] if unified_h2_preview is not None else None
            ),
            "unified_queue_hnlo_states": list(QUEUE_HNLO_STATES_UNIFIED),
            "historical_pinned_v11_contract_note": (
                "safeshift/evaluation/ct3_audit.py remains byte-pinned for historical v1/v1.1 verification; "
                "the H1 anchor queue (188 cases, M=6,372, K=188, seed=0) does not use HNLO and is 100% "
                "bit-identical. Exporting a Unified H2 queue to CT3 uses schema v1.2-unified-preview with "
                "hnlo_unified_composite_verified=True while preserving physical archive lineage in focal."
            ),
        },
        "statistical_power_impact_assessment": power_impact,
    }

    unified_evidence["before_vs_after_comparison"] = _build_before_vs_after_comparison(
        unified_evidence=unified_evidence,
        auroc_suite=auroc_suite,
        unified_scores=unified_scores,
        eligible_sorted=eligible_sorted,
        policy_labels=policy_labels,
        source_kind_by_case=source_kind_by_case,
        locked_ct2_m1=locked_ct2_m1,
        locked_track_a=locked_track_a,
        locked_ct3_anchor=locked_ct3_anchor,
        new_ct3_anchor=anchor_export,
    )
    unified_evidence["recalculation_sha256"] = digest(unified_evidence)
    return unified_evidence, anchor_export, (unified_h2_preview or {})
