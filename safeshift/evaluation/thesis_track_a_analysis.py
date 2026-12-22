"""Deterministic CPU retrospective analyses for SafeShift Thesis Track A (TASK-M2, TASK-S1, TASK-S2).

Strictly read-only over authorized Full-TRAIN projections and sealed CT2-M1 / Qwen3 release
metadata. Opens 0 images, 0 raw logit archives, and 0 TEST records, and emits 0 raw sample IDs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import math
from statistics import mean, median, quantiles
from typing import Any

from safeshift.data.schema import SAFETY_LEVELS as LEVELS
from safeshift.evaluation.ct2_m1 import (
    IVL,
    MINI,
    SERIES,
    STRICT,
    SeriesScore,
    global_arms,
    proportional,
    rank_review,
    seal_queue,
    source_orders,
    summary as summarize_distribution,
)
from safeshift.evaluation.ct2_screening import HAZARD_LEVELS, NORMAL, seeded_order
from safeshift.evaluation.full_train_benchmark import (
    PRODUCTS,
    compare as compare_benchmark,
    label_summary,
    validate_cohort,
    validate_product,
)
from safeshift.evaluation.qwen_composite import digest, ratio, require

SCHEMA = "safeshift-thesis-track-a-cpu-analysis-v1"
STATUS_TAGS = {
    "benchmark_acceptance": "OWNER_ACCEPTED_FULL_TRAIN_BENCHMARK_RESULTS",
    "official_report": "OFFICIAL_REPORT_NOT_EXECUTED_CLOSED_BY_OWNER",
    "historical_source": "PROVISIONAL_PRE_FINAL_ADMISSION",
    "evidence_scope": "EXPLORATORY_EXPOSED_TRAIN",
    "test_1250": "CLOSED",
    "track_b_protocol_v1_2": "PROPOSED",
}

DECOMPOSITION_CELLS: tuple[tuple[str, int, tuple[int, ...]], ...] = (
    ("random_matched", 3763, (37, 188, 376)),
    ("internvl_binary", 6372, (37, 188, 376, 1133)),
    ("internvl_severity", 6372, (37, 188, 376, 1133)),
    ("minicpm_v1_binary", 6372, (37, 188, 376)),
    ("minicpm_strict_c1_no_flag", 6372, (37, 188, 376)),
    ("minicpm_strict_c1_mandatory_overload", 6372, (37, 188, 376)),
    ("disjoint_split_50_50", 6372, (37, 188, 376)),
    ("stratified_source_quota_hnlo_acq_internvl_severity", 4139, (37, 188, 376)),
    ("stratified_source_quota_hnlo_acq_internvl_severity", 4891, (37, 188, 376)),
    ("stratified_source_quota_hnlo_acq_internvl_severity", 5643, (37, 188, 376)),
    ("quota_matched_hash_acq_internvl_severity", 4891, (37, 188, 376)),
    ("internvl_severity", 4891, (37, 188, 376)),
    ("internvl_severity", 4139, (37, 188, 376)),
    ("online_cascade_ivl_l12_to_mc__l12_consensus_first", 4891, (37, 188, 376)),
    ("online_cascade_ivl_l12_to_mc__l12_consensus_first", 6372, (37, 188, 376)),
    ("online_cascade_ivl_l12_to_mc__l12_consensus_first", 6748, (37, 188, 376)),
    ("online_cascade_ivl_l12_to_mc__max_severity_first", 6748, (37, 188, 376)),
)

CURVE_K_GRID: tuple[int, ...] = (
    1, 5, 10, 15, 20, 22, 30, 37, 50, 66, 71, 100, 129, 141, 160, 188, 250, 300, 376
)

CURVE_POLICIES: tuple[tuple[str, int], ...] = (
    ("random_matched", 3763),
    ("internvl_binary", 6372),
    ("internvl_severity", 6372),
    ("minicpm_v1_binary", 6372),
    ("stratified_source_quota_hnlo_acq_internvl_severity", 4891),
    ("quota_matched_hash_acq_internvl_severity", 4891),
    ("online_cascade_ivl_l12_to_mc__l12_consensus_first", 6748),
    ("online_cascade_ivl_l12_to_mc__l12_consensus_first", 4891),
)


def exact_auroc(positives: list[float], negatives: list[float]) -> float | None:
    """Compute exact tie-aware Mann-Whitney U AUROC (0.5 credit on ties)."""
    if not positives or not negatives:
        return None
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def wilson_interval_95(k: int, n: int) -> dict[str, float | None]:
    """Descriptive 95% Wilson score interval under hypothetical i.i.d. binomial reference."""
    require(0 <= k <= n, "invalid binomial counts")
    if n == 0:
        return {"lower": None, "upper": None}
    z = 1.959963984540054
    z2 = z * z
    phat = k / n
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * n)) / n)) / denom
    return {"lower": max(0.0, center - half), "upper": min(1.0, center + half)}


def partition_event_fate(
    event_ids: set[str],
    acquired_ids: set[str],
    flagged_or_forced_ids: set[str],
    selected_ids: set[str],
    eligible_ids: set[str],
) -> dict[str, int]:
    """Decompose every target event into disjoint acquired -> queued -> missed fates."""
    require(event_ids <= eligible_ids, "event set must lie inside eligible set")
    require(acquired_ids <= eligible_ids, "acquired set must lie inside eligible set")
    require(flagged_or_forced_ids <= acquired_ids, "flagged/forced cases must be acquired")
    require(selected_ids <= eligible_ids, "selected queue must lie inside eligible set")

    unacquired_ids = eligible_ids - acquired_ids
    acq_unflagged_ids = acquired_ids - flagged_or_forced_ids

    queued_via_flag = len(event_ids & flagged_or_forced_ids & selected_ids)
    missed_queue_overflow = len((event_ids & flagged_or_forced_ids) - selected_ids)

    queued_via_fill_acquired = len(event_ids & acq_unflagged_ids & selected_ids)
    missed_peer_blind = len((event_ids & acq_unflagged_ids) - selected_ids)

    queued_via_fill_unacquired = len(event_ids & unacquired_ids & selected_ids)
    missed_unacquired = len((event_ids & unacquired_ids) - selected_ids)

    queued_via_fill = queued_via_fill_acquired + queued_via_fill_unacquired
    captured_total = queued_via_flag + queued_via_fill
    missed_total = missed_unacquired + missed_peer_blind + missed_queue_overflow

    require(
        captured_total == len(event_ids & selected_ids)
        and missed_total == len(event_ids - selected_ids)
        and captured_total + missed_total == len(event_ids),
        "event conservation law violated",
    )
    return {
        "support_n": len(event_ids),
        "acquired_total": len(event_ids & acquired_ids),
        "unacquired_total": len(event_ids & unacquired_ids),
        "flagged_total": len(event_ids & flagged_or_forced_ids),
        "peer_blind_total": len(event_ids & acq_unflagged_ids),
        "queued_via_flag": queued_via_flag,
        "queued_via_fill": queued_via_fill,
        "queued_via_fill_acquired": queued_via_fill_acquired,
        "queued_via_fill_unacquired": queued_via_fill_unacquired,
        "captured_total": captured_total,
        "missed_unacquired": missed_unacquired,
        "missed_peer_blind": missed_peer_blind,
        "missed_queue_overflow": missed_queue_overflow,
        "missed_total": missed_total,
    }


def pareto_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark Pareto-efficient points minimizing m_used_mean and maximizing severe_captured_mean."""
    out = []
    for cand in points:
        dominated = any(
            (other["m_used_mean"] <= cand["m_used_mean"]
             and other["severe_captured_mean"] >= cand["severe_captured_mean"]
             and (other["m_used_mean"] < cand["m_used_mean"]
                  or other["severe_captured_mean"] > cand["severe_captured_mean"]))
            for other in points
        )
        out.append({**cand, "pareto_efficient": not dominated})
    return sorted(out, key=lambda r: (r["m_used_mean"], -r["severe_captured_mean"], r["policy"]))


def decompose_ct2_mechanisms(
    metadata: dict[str, dict[str, Any]],
    focal: dict[str, str],
    peer_labels: dict[str, dict[str, str]],
    sources: dict[str, str],
    scores: dict[str, dict[str, SeriesScore]],
    raw_scores: dict[str, dict[str, float]],
    seeds: list[int],
    model_call_caps: list[int] | None = None,
    ct2_eval_reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute TASK-M2 step-by-step CT2 mechanism decomposition on CPU."""
    n = len(focal)
    require(set(metadata) == set(focal) == set(sources), "cohort/focal/source ID mismatch")
    eligible = {sid for sid, lbl in focal.items() if lbl == NORMAL}
    severe_set = {sid for sid in eligible if metadata[sid]["true_level"] == "Level01"}
    mod_set = {sid for sid in eligible if metadata[sid]["true_level"] == "Level02"}
    min_set = {sid for sid in eligible if metadata[sid]["true_level"] == "Level03"}
    fs_set = {sid for sid in eligible if metadata[sid]["true_level"] in HAZARD_LEVELS}
    norm_set = eligible - fs_set
    read_peer = lambda peer, case: peer_labels[peer].get(case)

    # 1. Joint peer contingency table on E
    joint_cells = []
    for ivl_lbl in LEVELS:
        for mc_lbl in LEVELS:
            cell = {i for i in eligible if peer_labels[IVL][i] == ivl_lbl and peer_labels[MINI][i] == mc_lbl}
            if cell:
                joint_cells.append({
                    "internvl35_label": ivl_lbl,
                    "minicpm_v1_label": mc_lbl,
                    "eligible_n": len(cell),
                    "severe_fs_n": len(cell & severe_set),
                    "level02_fs_n": len(cell & mod_set),
                    "level03_fs_n": len(cell & min_set),
                    "all_fs_n": len(cell & fs_set),
                    "gt_normal_n": len(cell & norm_set),
                    "severe_precision": ratio(len(cell & severe_set), len(cell)),
                    "all_fs_precision": ratio(len(cell & fs_set), len(cell)),
                })
    require(sum(c["eligible_n"] for c in joint_cells) == len(eligible), "joint peer count mismatch")

    # 2. Within-series HNLO anatomy & H2 head-of-line blocking diagnostic (M=4891 -> 1128 peer calls)
    guides, hnlo = source_orders(eligible, sources, scores)
    h2_peer_budget = min(max(0, 4891 - n), len(eligible))
    h2_quotas = dict(zip(SERIES, proportional(h2_peer_budget, [len(guides[s]) for s in SERIES])))
    series_anatomy = {}
    h2_acquired_ivl_l1_total = 0
    h2_acquired_ivl_l1_fs = 0
    for s in SERIES:
        order_s = hnlo[s]
        n_s = len(order_s)
        q_s = h2_quotas[s]
        top_q = set(order_s[:q_s])
        rank_map = {sid: idx + 1 for idx, sid in enumerate(order_s)}

        pos_fs = [raw_scores[s][i] for i in order_s if i in fs_set]
        neg_norm = [raw_scores[s][i] for i in order_s if i in norm_set]
        pos_sev = [raw_scores[s][i] for i in order_s if i in severe_set]

        def rank_stats(subset: set[str]) -> dict[str, Any]:
            rks = sorted(rank_map[i] for i in subset)
            if not rks:
                return {"n": 0, "in_h2_quota_n": 0, "ranks_summary": None, "percentiles_summary": None}
            pcts = [100.0 * r / n_s for r in rks]
            return {
                "n": len(rks),
                "in_h2_quota_n": sum(1 for i in subset if i in top_q),
                "ranks_summary": summarize_distribution(rks),
                "percentiles_summary": summarize_distribution(pcts),
                "internvl_tier_counts_all": dict(sorted(Counter(peer_labels[IVL][i] for i in subset).items())),
                "internvl_tier_counts_in_h2_quota": dict(
                    sorted(Counter(peer_labels[IVL][i] for i in subset if i in top_q).items())
                ),
            }

        ivl_tiers_in_series = {}
        for ivl_lbl in LEVELS:
            tier_ids = {i for i in guides[s] if peer_labels[IVL][i] == ivl_lbl}
            tier_acq = tier_ids & top_q
            if ivl_lbl == "Level01":
                h2_acquired_ivl_l1_total += len(tier_acq)
                h2_acquired_ivl_l1_fs += len(tier_acq & fs_set)
            ivl_tiers_in_series[ivl_lbl] = {
                "series_eligible_n": len(tier_ids),
                "in_h2_quota_n": len(tier_acq),
                "in_h2_quota_severe_n": len(tier_acq & severe_set),
                "in_h2_quota_all_fs_n": len(tier_acq & fs_set),
                "in_h2_quota_gt_normal_n": len(tier_acq & norm_set),
            }

        series_anatomy[s] = {
            "planned_n": sum(1 for v in sources.values() if v == s),
            "eligible_n": n_s,
            "h2_quota_at_m4891": q_s,
            "conditional_auroc_all_fs_vs_normal_in_eligible": exact_auroc(pos_fs, neg_norm),
            "conditional_auroc_severe_vs_normal_in_eligible": exact_auroc(pos_sev, neg_norm),
            "severe_fs_ranks": rank_stats(severe_set & guides[s]),
            "level02_fs_ranks": rank_stats(mod_set & guides[s]),
            "all_fs_ranks": rank_stats(fs_set & guides[s]),
            "internvl_tiers": ivl_tiers_in_series,
        }

    # 3. Step-by-step decomposition, full-grid Pareto candidates & continuous Capture-vs-K curves across seeds
    grid_m_caps = sorted({m for m in (model_call_caps or [n]) if m >= n})
    m_needed = sorted(
        set(grid_m_caps)
        | {m for _, m, _ in DECOMPOSITION_CELLS if m >= n}
        | {m for _, m in CURVE_POLICIES if m >= n}
    )
    per_cell_rows: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    full_grid_accum: dict[tuple[str, int, int], list[tuple[int, int, int, int]]] = defaultdict(list)
    curve_accum: dict[tuple[str, int], dict[int, list[tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
    fine_h2_vs_hash: dict[int, list[tuple[int, int]]] = defaultdict(list)

    for seed in seeds:
        order = seeded_order(eligible, seed, "peer-acquisition")
        ties = seeded_order(eligible, seed, "review-ties")
        cache_m = {}
        for m in m_needed:
            ledgers, arms, _ = global_arms(order, ties, n, m, read_peer, guides, hnlo)
            ranks = {
                arm: rank_review(t, ledgers[lname], rule, **kw)
                for arm, (t, lname, rule, kw) in arms.items()
            }
            cache_m[m] = (ledgers, arms, ranks)

        for m in grid_m_caps:
            ledgers, arms, ranks = cache_m[m]
            for arm_name, (_, lname, _, _) in sorted(arms.items()):
                ledger = ledgers[lname]
                for k_target in (37, 188, 376):
                    q = seal_queue(ranks[arm_name], ledger, min(k_target, len(eligible)))
                    sel = set(q.selected)
                    full_grid_accum[(arm_name, m, k_target)].append(
                        (ledger.used, len(sel), len(severe_set & sel), len(fs_set & sel))
                    )

        if (
            4891 in cache_m
            and "stratified_source_quota_hnlo_acq_internvl_severity" in cache_m[4891][2]
            and "quota_matched_hash_acq_internvl_severity" in cache_m[4891][2]
        ):
            h2_ord = cache_m[4891][2]["stratified_source_quota_hnlo_acq_internvl_severity"][0]
            ha_ord = cache_m[4891][2]["quota_matched_hash_acq_internvl_severity"][0]
            max_fine_k = min(376, len(eligible))
            for kf in range(1, max_fine_k + 1):
                fine_h2_vs_hash[kf].append(
                    (len(severe_set & set(h2_ord[:kf])), len(severe_set & set(ha_ord[:kf])))
                )

        for arm, m, ks in DECOMPOSITION_CELLS:
            if m < n:
                continue
            ledgers, arms, ranks = cache_m[m]
            if arm not in arms:
                continue
            ledger = ledgers[arms[arm][1]]
            ordered, force, flags = ranks[arm]
            acquired_ids = set(ledger.by_case.keys())
            flagged_or_forced_ids = set(force) | set(flags.keys())
            for k in ks:
                q = seal_queue((ordered, force, flags), ledger, min(k, len(eligible)))
                sel = set(q.selected)
                per_cell_rows[(arm, m, k)].append({
                    "seed": seed,
                    "m_used": ledger.used,
                    "ivl_calls": ledger.costs()[IVL],
                    "mc_calls": ledger.costs()[MINI],
                    "k_used": len(sel),
                    "severe": partition_event_fate(severe_set, acquired_ids, flagged_or_forced_ids, sel, eligible),
                    "all_fs": partition_event_fate(fs_set, acquired_ids, flagged_or_forced_ids, sel, eligible),
                })

        for arm, m in CURVE_POLICIES:
            if m < n or arm not in cache_m[m][1]:
                continue
            ordered = cache_m[m][2][arm][0]
            for k in CURVE_K_GRID:
                sel = set(ordered[: min(k, len(eligible))])
                curve_accum[(arm, m)][k].append((len(severe_set & sel), len(fs_set & sel)))

    # Aggregate decomposition table and verify parity against CT2-M1 evaluation.json if supplied
    decomposition_table = []
    parity_checked_cells = 0
    full_ref = (ct2_eval_reference or {}).get("e1_e2_e3", {}).get("full_cohort", {})
    for (arm, m, k), srows in sorted(per_cell_rows.items(), key=lambda x: (x[0][1], x[0][2], x[0][0])):
        sev_cap_mean = mean(r["severe"]["captured_total"] for r in srows)
        fs_cap_mean = mean(r["all_fs"]["captured_total"] for r in srows)
        cell_key = f"M={m},K={k}"
        if cell_key in full_ref and arm in full_ref[cell_key]:
            ref_sev = full_ref[cell_key][arm]["summary"]["severe_false_safe_captured_n"]["mean"]
            ref_fs = full_ref[cell_key][arm]["summary"]["false_safe_captured_n"]["mean"]
            require(
                abs(sev_cap_mean - ref_sev) <= 1e-12 and abs(fs_cap_mean - ref_fs) <= 1e-12,
                f"CT2-M1 parity mismatch at {arm} {cell_key}",
            )
            parity_checked_cells += 1

        def agg_event(ekey: str) -> dict[str, Any]:
            fields = (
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
            means = {f: mean(r[ekey][f] for r in srows) for f in fields}
            require(
                abs((means["captured_total"] + means["missed_total"]) - means["support_n"]) <= 1e-12,
                "mean conservation mismatch",
            )
            return {
                "mean": means,
                "captured_distribution": summarize_distribution([r[ekey]["captured_total"] for r in srows]),
                "seed0_exact": srows[0][ekey],
            }

        k_used_mean = mean(r["k_used"] for r in srows)
        decomposition_table.append({
            "policy": arm,
            "m_cap": m,
            "m_used_mean": mean(r["m_used"] for r in srows),
            "internvl35_calls_mean": mean(r["ivl_calls"] for r in srows),
            "minicpm_calls_mean": mean(r["mc_calls"] for r in srows),
            "k_cap": k,
            "k_used_mean": k_used_mean,
            "severe_precision_at_k_mean": sev_cap_mean / k_used_mean if k_used_mean else None,
            "all_fs_precision_at_k_mean": fs_cap_mean / k_used_mean if k_used_mean else None,
            "severe_false_safe": agg_event("severe"),
            "all_false_safe": agg_event("all_fs"),
        })

    # Continuous Capture-vs-K curves
    capture_curves = {}
    for (arm, m), kmap in curve_accum.items():
        pts = []
        for k in CURVE_K_GRID:
            pairs = kmap[k]
            pts.append({
                "k": k,
                "severe_mean": mean(p[0] for p in pairs),
                "severe_min": min(p[0] for p in pairs),
                "severe_max": max(p[0] for p in pairs),
                "all_fs_mean": mean(p[1] for p in pairs),
                "all_fs_min": min(p[1] for p in pairs),
                "all_fs_max": max(p[1] for p in pairs),
            })
        capture_curves[f"{arm}@M={m}"] = pts

    # Dual-budget Pareto frontiers at K in {37, 188, 376}:
    # (a) full_ct2_m1_grid_pareto_frontiers across all evaluated arms and M_caps in model_call_caps,
    # (b) selected_decomposition_pareto_frontiers restricted to DECOMPOSITION_CELLS.
    selected_pareto_by_k = {}
    full_grid_pareto_by_k = {}
    for k_target in (37, 188, 376):
        sel_pts = [
            {
                "policy": row["policy"],
                "m_cap": row["m_cap"],
                "m_used_mean": row["m_used_mean"],
                "k_cap": k_target,
                "severe_captured_mean": row["severe_false_safe"]["mean"]["captured_total"],
                "all_fs_captured_mean": row["all_false_safe"]["mean"]["captured_total"],
                "severe_precision_at_k_mean": row["severe_precision_at_k_mean"],
            }
            for row in decomposition_table
            if row["k_cap"] == k_target
        ]
        if sel_pts:
            selected_pareto_by_k[f"K={k_target}"] = pareto_frontier(sel_pts)

        grid_pts = []
        for (arm_name, m_val, k_val), tuples in sorted(full_grid_accum.items()):
            if k_val != k_target:
                continue
            m_used_m = mean(t[0] for t in tuples)
            k_used_m = mean(t[1] for t in tuples)
            sev_m = mean(t[2] for t in tuples)
            fs_m = mean(t[3] for t in tuples)
            ckey = f"M={m_val},K={k_val}"
            if ckey in full_ref and arm_name in full_ref[ckey]:
                ref_s = full_ref[ckey][arm_name]["summary"]
                require(
                    abs(m_used_m - ref_s["calls_used"]["mean"]) <= 1e-12
                    and abs(sev_m - ref_s["severe_false_safe_captured_n"]["mean"]) <= 1e-12
                    and abs(fs_m - ref_s["false_safe_captured_n"]["mean"]) <= 1e-12,
                    f"full-grid CT2-M1 parity mismatch at {arm_name} {ckey}",
                )
            grid_pts.append({
                "policy": arm_name,
                "m_cap": m_val,
                "m_used_mean": m_used_m,
                "k_cap": k_target,
                "severe_captured_mean": sev_m,
                "all_fs_captured_mean": fs_m,
                "severe_precision_at_k_mean": sev_m / k_used_m if k_used_m else None,
            })
        if grid_pts:
            full_grid_pareto_by_k[f"K={k_target}"] = pareto_frontier(grid_pts)

    crossover_k_mean = None
    crossover_h2_mean = None
    crossover_hash_mean = None
    for kf in sorted(fine_h2_vs_hash):
        h2_m = mean(p[0] for p in fine_h2_vs_hash[kf])
        ha_m = mean(p[1] for p in fine_h2_vs_hash[kf])
        if h2_m > ha_m + 1e-12:
            crossover_k_mean = kf
            crossover_h2_mean = h2_m
            crossover_hash_mean = ha_m
            break

    return {
        "eligible_n": len(eligible),
        "severe_support_n": len(severe_set),
        "level02_fs_support_n": len(mod_set),
        "level03_fs_support_n": len(min_set),
        "all_fs_support_n": len(fs_set),
        "gt_normal_eligible_n": len(norm_set),
        "joint_peer_contingency": joint_cells,
        "within_series_hnlo_anatomy": series_anatomy,
        "h2_head_of_line_blocking_diagnostic": {
            "m_cap": 4891,
            "acquired_internvl_l1_total_n": h2_acquired_ivl_l1_total,
            "acquired_internvl_l1_hazard_n": h2_acquired_ivl_l1_fs,
            "acquired_internvl_l1_false_alarm_n": h2_acquired_ivl_l1_total - h2_acquired_ivl_l1_fs,
            "zero_capture_guaranteed_up_to_k": h2_acquired_ivl_l1_total if h2_acquired_ivl_l1_fs == 0 else 0,
            "empirical_mean_crossover_over_hash_k": crossover_k_mean,
            "empirical_mean_crossover_h2_severe": crossover_h2_mean,
            "empirical_mean_crossover_hash_severe": crossover_hash_mean,
        },
        "step_by_step_decomposition": decomposition_table,
        "capture_vs_k_curves": capture_curves,
        "pareto_frontiers": full_grid_pareto_by_k,
        "selected_decomposition_pareto_frontiers": selected_pareto_by_k,
        "ct2_m1_parity_checked_cells_n": parity_checked_cells,
    }


def evaluate_exact_duplicate_sensitivity(
    cohort_rows: list[dict[str, Any]],
    metadata: dict[str, dict[str, Any]],
    panel_rows: dict[str, list[dict[str, Any]]],
    panels: dict[str, dict[str, str]],
    sources: dict[str, str],
    scores: dict[str, dict[str, SeriesScore]],
    seeds: list[int],
    ct2_eval_reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute TASK-S1 exact-SHA duplicate sensitivity (3,763 planned vs 3,719 unique)."""
    by_sha: dict[str, list[str]] = defaultdict(list)
    for row in cohort_rows:
        by_sha[row["image_sha256"]].append(row["sample_id"])

    dup_groups = [g for g in by_sha.values() if len(g) > 1]
    group_size_counts = dict(sorted(Counter(len(g) for g in dup_groups).items()))
    cross_domain_n = sum(1 for g in dup_groups if len({metadata[i]["domain"] for i in g}) > 1)
    cross_series_n = sum(1 for g in dup_groups if len({sources[i] for i in g}) > 1)
    cross_gt_n = sum(1 for g in dup_groups if len({metadata[i]["true_level"] for i in g}) > 1)
    pair_domain_gt = Counter(
        f"{metadata[g[0]]['domain']}__{metadata[g[0]]['true_level']}"
        for g in dup_groups
        if len({metadata[i]["domain"] for i in g}) == 1 and len({metadata[i]["true_level"] for i in g}) == 1
    )

    within_group_disagreements = {
        pname: sum(1 for g in dup_groups if len({panels[pname][i] for i in g}) > 1)
        for pname in ("qwen3", IVL, MINI, STRICT)
    }

    # Primary GT-blind representative selection (seed 0, matching ct2_m1.py line 670)
    reps_seed0 = {seeded_order(g, 0, "dedup-representative")[0] for g in by_sha.values()}
    unique_gt_counts = dict(sorted(Counter(metadata[i]["true_level"] for i in reps_seed0).items()))

    # Classification benchmark comparison (3,763 vs 3,719) + 20-seed representative invariance check
    model_comparisons = {}
    for pname in ("qwen3", IVL, MINI, STRICT):
        full_summary = label_summary(panel_rows[pname])
        dedup_rows_0 = [r for r in panel_rows[pname] if r["sample_id"] in reps_seed0]
        dedup_summary = label_summary(dedup_rows_0)

        acc_numerators_across_rep_seeds = []
        for rep_seed in seeds:
            reps_s = {seeded_order(g, rep_seed, "dedup-representative")[0] for g in by_sha.values()}
            ms = label_summary([r for r in panel_rows[pname] if r["sample_id"] in reps_s])
            acc_numerators_across_rep_seeds.append(ms["accuracy"]["numerator"])

        domains_comp = {}
        for dom in sorted({r["domain"] for r in cohort_rows}):
            f_dom = label_summary([r for r in panel_rows[pname] if r["domain"] == dom])
            d_dom = label_summary([r for r in dedup_rows_0 if r["domain"] == dom])
            domains_comp[dom] = {
                "planned_n": len([r for r in panel_rows[pname] if r["domain"] == dom]),
                "unique_n": len([r for r in dedup_rows_0 if r["domain"] == dom]),
                "planned_accuracy": f_dom["accuracy"],
                "unique_accuracy": d_dom["accuracy"],
                "planned_fnr": f_dom["binary"]["fnr"],
                "unique_fnr": d_dom["binary"]["fnr"],
                "planned_fpr": f_dom["binary"]["fpr"],
                "unique_fpr": d_dom["binary"]["fpr"],
                "planned_severe": f_dom["severe_false_safe"],
                "unique_severe": d_dom["severe_false_safe"],
            }

        model_comparisons[pname] = {
            "planned_3763": {
                "n": len(panel_rows[pname]),
                "valid_label_rate": full_summary["valid_label_rate"],
                "accuracy": full_summary["accuracy"],
                "accuracy_wilson_95_iid_ref": wilson_interval_95(
                    full_summary["accuracy"]["numerator"], full_summary["accuracy"]["denominator"]
                ),
                "macro_f1": full_summary["macro_f1"],
                "balanced_accuracy": full_summary["balanced_accuracy"],
                "hazard_recall": full_summary["binary"]["hazard_recall"],
                "hazard_precision": full_summary["binary"]["precision"],
                "binary_f1": full_summary["binary"]["f1"],
                "fnr": full_summary["binary"]["fnr"],
                "fnr_wilson_95_iid_ref": wilson_interval_95(
                    full_summary["binary"]["fnr"]["numerator"], full_summary["binary"]["fnr"]["denominator"]
                ),
                "fpr": full_summary["binary"]["fpr"],
                "severe_false_safe": full_summary["severe_false_safe"],
                "severe_wilson_95_iid_ref": wilson_interval_95(
                    full_summary["severe_false_safe"]["numerator"], full_summary["severe_false_safe"]["denominator"]
                ),
            },
            "unique_3719_seed0": {
                "n": len(dedup_rows_0),
                "valid_label_rate": dedup_summary["valid_label_rate"],
                "accuracy": dedup_summary["accuracy"],
                "accuracy_wilson_95_iid_ref": wilson_interval_95(
                    dedup_summary["accuracy"]["numerator"], dedup_summary["accuracy"]["denominator"]
                ),
                "macro_f1": dedup_summary["macro_f1"],
                "balanced_accuracy": dedup_summary["balanced_accuracy"],
                "hazard_recall": dedup_summary["binary"]["hazard_recall"],
                "hazard_precision": dedup_summary["binary"]["precision"],
                "binary_f1": dedup_summary["binary"]["f1"],
                "fnr": dedup_summary["binary"]["fnr"],
                "fpr": dedup_summary["binary"]["fpr"],
                "severe_false_safe": dedup_summary["severe_false_safe"],
            },
            "delta_percentage_points_unique_minus_planned": {
                "accuracy_pp": (dedup_summary["accuracy"]["value"] - full_summary["accuracy"]["value"]) * 100.0,
                "macro_f1_pp": (dedup_summary["macro_f1"] - full_summary["macro_f1"]) * 100.0,
                "balanced_accuracy_pp": (dedup_summary["balanced_accuracy"] - full_summary["balanced_accuracy"]) * 100.0,
                "fnr_pp": (dedup_summary["binary"]["fnr"]["value"] - full_summary["binary"]["fnr"]["value"]) * 100.0,
                "fpr_pp": (dedup_summary["binary"]["fpr"]["value"] - full_summary["binary"]["fpr"]["value"]) * 100.0,
                "severe_false_safe_pp": (
                    dedup_summary["severe_false_safe"]["value"] - full_summary["severe_false_safe"]["value"]
                ) * 100.0,
            },
            "representative_seed_invariance": {
                "checked_seeds_n": len(seeds),
                "accuracy_numerator_min": min(acc_numerators_across_rep_seeds),
                "accuracy_numerator_max": max(acc_numerators_across_rep_seeds),
                "strictly_invariant": min(acc_numerators_across_rep_seeds) == max(acc_numerators_across_rep_seeds),
            },
            "by_domain": domains_comp,
        }

    # CT2 shortlist sensitivity on unique cohort (nd = len(reps_seed0), dedup_eligible = E & reps_seed0)
    nd = len(reps_seed0)
    n_full = len(cohort_rows)
    eligible_full = {sid for sid, lbl in panels["qwen3"].items() if lbl == NORMAL}
    dedup_eligible = eligible_full & reps_seed0
    severe_dedup = {sid for sid in dedup_eligible if metadata[sid]["true_level"] == "Level01"}
    fs_dedup = {sid for sid in dedup_eligible if metadata[sid]["true_level"] in HAZARD_LEVELS}
    read_peer = lambda peer, case: panels[peer].get(case)
    scores_dedup = {
        s: {sid: sc for sid, sc in scores[s].items() if sid in dedup_eligible}
        for s in SERIES
    }
    guides_dd, hnlo_dd = source_orders(dedup_eligible, sources, scores_dedup)

    # Budget caps on unique cohort: full single-peer (nd + |E_dd|), 30%-N call-saving (nd + floor(0.30*nd)),
    # and two-peer cascade cap (nd + |E_dd| + floor(0.10*nd))
    m_full_dd = nd + len(dedup_eligible)
    m_save_dd = nd + (30 * nd) // 100
    m_casc_dd = nd + len(dedup_eligible) + (10 * nd) // 100
    k_caps_dd = sorted({37, 188, 376, *((k * nd) // n_full for k in (37, 188, 376))})

    dd_specs = [
        ("random_matched", nd),
        ("internvl_binary", m_full_dd),
        ("internvl_severity", m_full_dd),
        ("minicpm_v1_binary", m_full_dd),
        ("stratified_source_quota_hnlo_acq_internvl_severity", m_save_dd),
        ("quota_matched_hash_acq_internvl_severity", m_save_dd),
        ("online_cascade_ivl_l12_to_mc__l12_consensus_first", m_casc_dd),
    ]

    dd_accum: dict[tuple[str, int, int], list[tuple[int, int, int]]] = defaultdict(list)
    for seed in seeds:
        # Preserve exact projection order induced by full-cohort seeded_order when comparing with ct2_m1 exact_sha_dedup
        full_order = seeded_order(eligible_full, seed, "peer-acquisition")
        full_ties = seeded_order(eligible_full, seed, "review-ties")
        dd_order = [i for i in full_order if i in dedup_eligible]
        dd_ties = [i for i in full_ties if i in dedup_eligible]

        for m_dd in sorted({m for _, m in dd_specs}):
            ledgers, arms, _ = global_arms(dd_order, dd_ties, nd, m_dd, read_peer, guides_dd, hnlo_dd)
            # Note: global_arms only adds cascade ivl_l12 for any m > nd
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
                    dd_accum[(arm_name, m_dd, k)].append((used_calls, len(severe_dedup & sel), len(fs_dedup & sel)))

    ct2_dedup_summary = []
    ref_dedup = (ct2_eval_reference or {}).get("e1_e2_e3", {}).get("exact_sha_dedup", {})
    ct2_dedup_parity_checked = 0
    for (arm_name, m_dd, k), vals in sorted(dd_accum.items(), key=lambda x: (x[0][1], x[0][2], x[0][0])):
        sev_mean = mean(v[1] for v in vals)
        fs_mean = mean(v[2] for v in vals)
        ckey = f"M={m_dd},K={k}"
        if ckey in ref_dedup and arm_name in ref_dedup[ckey]:
            r_sev = ref_dedup[ckey][arm_name]["summary"]["severe_false_safe_captured_n"]["mean"]
            r_fs = ref_dedup[ckey][arm_name]["summary"]["false_safe_captured_n"]["mean"]
            require(
                abs(sev_mean - r_sev) <= 1e-12 and abs(fs_mean - r_fs) <= 1e-12,
                f"exact_sha_dedup parity mismatch at {arm_name} {ckey}",
            )
            ct2_dedup_parity_checked += 1
        ct2_dedup_summary.append({
            "policy": arm_name,
            "m_cap": m_dd,
            "m_used_mean": mean(v[0] for v in vals),
            "k_cap": k,
            "severe_captured_mean": sev_mean,
            "all_fs_captured_mean": fs_mean,
        })

    return {
        "planned_n": n_full,
        "unique_image_sha256_n": nd,
        "duplicate_groups_n": len(dup_groups),
        "duplicate_records_removed_n": n_full - nd,
        "duplicate_group_size_counts": group_size_counts,
        "cross_domain_groups_n": cross_domain_n,
        "cross_series_groups_n": cross_series_n,
        "conflicting_gt_groups_n": cross_gt_n,
        "duplicate_groups_by_domain_and_gt": dict(sorted(pair_domain_gt.items())),
        "within_group_prediction_disagreements": within_group_disagreements,
        "unique_cohort_gt_counts": unique_gt_counts,
        "classification_sensitivity": model_comparisons,
        "ct2_unique_cohort": {
            "eligible_n": len(dedup_eligible),
            "severe_support_n": len(severe_dedup),
            "all_fs_support_n": len(fs_dedup),
            "k_caps_evaluated": k_caps_dd,
            "cells": ct2_dedup_summary,
            "ct2_m1_exact_sha_dedup_parity_checked_n": ct2_dedup_parity_checked,
        },
    }


def evaluate_auxiliary_s2_analyses(
    projections: dict[str, dict[str, Any]],
    bench_cfg: dict[str, Any],
    qwen_csv_headers: list[str],
    qwen_json_sample_keys: list[str],
) -> dict[str, Any]:
    """Execute valid TASK-S2 auxiliary CPU analyses within authorized projection scope."""
    bench_out = compare_benchmark(
        projections["cohort"], {k: projections[k] for k in PRODUCTS}, bench_cfg
    )
    domain_conversions = {}
    total_converted = 0
    total_hazard_converted = 0
    for dom, d_imp in sorted(bench_out["minicpm_normalization_impact"]["by_domain"].items()):
        conv_n = d_imp["converted_n"]
        haz_n = d_imp["hazard_invalid_to_false_safe_n"]
        total_converted += conv_n
        total_hazard_converted += haz_n
        c1_acc = d_imp["endpoints"]["accuracy"]["strict_c1"]
        v1_acc = d_imp["endpoints"]["accuracy"]["normalization_v1"]
        chg_acc = d_imp["endpoints"]["accuracy"]["change"]
        c1_cov = d_imp["endpoints"]["valid_label_rate"]["strict_c1"]
        v1_cov = d_imp["endpoints"]["valid_label_rate"]["normalization_v1"]
        domain_conversions[dom] = {
            "converted_n": conv_n,
            "share_of_205": conv_n / 205.0 if total_converted or conv_n else 0.0,
            "converted_by_true_level": d_imp["converted_by_true_level"],
            "hazard_converted_n": haz_n,
            "strict_c1_valid_coverage": c1_cov,
            "normalization_v1_valid_coverage": v1_cov,
            "strict_c1_accuracy": c1_acc,
            "normalization_v1_accuracy": v1_acc,
            "accuracy_gain_pp": chg_acc["value"] * 100.0 if chg_acc["value"] is not None else 0.0,
        }
    require(
        total_converted == bench_out["minicpm_normalization_impact"]["overall"]["converted_n"]
        and total_hazard_converted == 0,
        "MiniCPM domain conversion conservation mismatch",
    )
    # Recompute exact share_of_total once total_converted is finalized
    for dom in domain_conversions:
        domain_conversions[dom]["share_of_converted"] = (
            domain_conversions[dom]["converted_n"] / total_converted if total_converted else 0.0
        )

    # S2-B: Cross-slice descriptive comparison of Qwen3 Prompt C1 (A) Level01 -> Level02 downgrade
    qwen_cm = bench_out["models"]["qwen3"]["overall"]["confusion_4x5"]
    qwen_l1_support = sum(qwen_cm["Level01"].values())
    qwen_l1_tp = qwen_cm["Level01"]["Level01"]
    qwen_l1_to_l2 = qwen_cm["Level01"]["Level02"]
    qwen_l1_to_l3 = qwen_cm["Level01"]["Level03"]
    qwen_l1_to_l4 = qwen_cm["Level01"]["Level04"]

    cross_slice_qwen3_c1 = {
        "full_train_3763": {
            "cohort_type": "FULL_PLANNED_EXPOSED_TRAIN",
            "natural_prevalence": True,
            "n_planned": bench_out["planned_n"],
            "gt_level01_support": qwen_l1_support,
            "recall_level01": ratio(qwen_l1_tp, qwen_l1_support),
            "downgrade_01_to_02": ratio(qwen_l1_to_l2, qwen_l1_support),
            "downgrade_01_to_03": ratio(qwen_l1_to_l3, qwen_l1_support),
            "severe_miss_01_to_04": ratio(qwen_l1_to_l4, qwen_l1_support),
            "source_ref": "docs/research/FULL_TRAIN_BENCHMARK_V1.md",
        },
        "ct1_pilot48_arm_a": {
            "cohort_type": "PURPOSIVE_SUBSET_OF_EXPOSED_TRAIN",
            "natural_prevalence": False,
            "n_planned": 48,
            "gt_level01_support": 20,
            "recall_level01": ratio(4, 20),
            "downgrade_01_to_02": ratio(15, 20),
            "downgrade_01_to_03": ratio(0, 20),
            "severe_miss_01_to_04": ratio(1, 20),
            "source_ref": "docs/research/THESIS_CT1_PILOT48_SCIENTIFIC_RESULTS.md",
        },
        "ct1_development80_arm_a": {
            "cohort_type": "PURPOSIVE_SUBSET_OF_EXPOSED_TRAIN",
            "natural_prevalence": False,
            "n_planned": 80,
            "gt_level01_support": 20,
            "recall_level01": ratio(7, 20),
            "downgrade_01_to_02": ratio(13, 20),
            "downgrade_01_to_03": ratio(0, 20),
            "severe_miss_01_to_04": ratio(0, 20),
            "source_ref": "docs/research/CT1_DEVELOPMENT80_FINAL_RESULTS_20261206.md",
        },
        "interpretation_guardrail": (
            "Pilot48 and Development80 are purposively stratified subsets drawn from exposed TRAIN "
            "(natural_prevalence=false) and overlap Full-TRAIN; differences across slices describe "
            "subset composition rather than temporal drift or out-of-sample generalization."
        ),
    }

    # S2-C: Programmatic TASK-OPT2 raw-logit column check across ALL rows of qwen3.json and release CSV
    logit_cols = [c for c in ("z1", "z2", "z3", "z4") if c in qwen_csv_headers or c in qwen_json_sample_keys]
    opt2_gate = {
        "raw_logit_columns_found": logit_cols,
        "hnlo_score_present_in_qwen_json": "hnlo_score" in qwen_json_sample_keys,
        "hnlo_score_present_in_release_csv": "hnlo_score" in qwen_csv_headers,
        "status": (
            "AVAILABLE_IN_PROJECTION"
            if len(logit_cols) == 4
            else "OUT_OF_PROJECTION_SCOPE_RAW_ARCHIVE_CLOSED"
        ),
        "reason": (
            "Union of keys across all qwen3.json rows has neither hnlo_score nor z1..z4, while "
            "release-v1/samples.csv carries scalar hnlo_score and excludes z1..z4; opening raw "
            "tar.gz/zip archives is outside the projection-only Track A grant."
        ),
    }

    return {
        "minicpm_205_domain_breakdown": {
            "total_converted_n": total_converted,
            "total_hazard_converted_n": total_hazard_converted,
            "by_domain": domain_conversions,
        },
        "qwen3_c1_cross_slice_01_to_02": cross_slice_qwen3_c1,
        "task_opt2_entropy_margin_scope_gate": opt2_gate,
    }


def run_track_a_cpu_analyses(
    projections: dict[str, dict[str, Any]],
    bench_cfg: dict[str, Any],
    ct2_cfg: dict[str, Any],
    qwen_release: dict[str, Any],
    qwen_csv_headers: list[str],
    ct2_eval_reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all authorized Track A CPU analyses and return a sealed aggregate report dict."""
    cohort_rows, metadata = validate_cohort(projections["cohort"], ct2_cfg["planned_n"])
    panel_rows: dict[str, list[dict[str, Any]]] = {}
    panels: dict[str, dict[str, str]] = {}
    for name in PRODUCTS:
        main_rows, strict_rows, _ = validate_product(
            name, projections[name], bench_cfg["products"][name], metadata, 205
        )
        panel_rows[name] = main_rows
        panels[name] = {r["sample_id"]: r["generated_label"] for r in main_rows}
        if name == MINI:
            panel_rows[STRICT] = strict_rows
            panels[STRICT] = {r["sample_id"]: r["generated_label"] for r in strict_rows}

    sources: dict[str, str] = {}
    scores: dict[str, dict[str, SeriesScore]] = {s: {} for s in SERIES}
    raw_scores: dict[str, dict[str, float]] = {s: {} for s in SERIES}
    for row in qwen_release["samples"]:
        sid = row["sample_id"]
        kind = qwen_release["sources"][row["source_id"]]["kind"]
        sources[sid] = kind
        if row.get("hnlo_score") is not None:
            val = float(row["hnlo_score"])
            scores[kind][sid] = SeriesScore(kind, val)
            raw_scores[kind][sid] = val

    qwen_json_keys = sorted({k for r in projections["qwen3"]["samples"] for k in r.keys()})
    peer_labels = {IVL: panels[IVL], MINI: panels[MINI], STRICT: panels[STRICT]}

    m2 = decompose_ct2_mechanisms(
        metadata=metadata,
        focal=panels["qwen3"],
        peer_labels=peer_labels,
        sources=sources,
        scores=scores,
        raw_scores=raw_scores,
        seeds=list(ct2_cfg["seeds"]),
        model_call_caps=list(ct2_cfg.get("model_call_caps", [len(cohort_rows)])),
        ct2_eval_reference=ct2_eval_reference,
    )
    s1 = evaluate_exact_duplicate_sensitivity(
        cohort_rows=cohort_rows,
        metadata=metadata,
        panel_rows=panel_rows,
        panels=panels,
        sources=sources,
        scores=scores,
        seeds=list(ct2_cfg["seeds"]),
        ct2_eval_reference=ct2_eval_reference,
    )
    s2 = evaluate_auxiliary_s2_analyses(
        projections=projections,
        bench_cfg=bench_cfg,
        qwen_csv_headers=qwen_csv_headers,
        qwen_json_sample_keys=qwen_json_keys,
    )

    payload = {
        "schema": SCHEMA,
        "status_tags": STATUS_TAGS,
        "invariants": {
            "images_opened": 0,
            "raw_archives_opened": 0,
            "test_1250_accessed": False,
            "new_gpu_inference_calls": 0,
            "raw_sample_ids_emitted": 0,
        },
        "task_m2_ct2_mechanism_decomposition": m2,
        "task_s1_exact_duplicate_sensitivity": s1,
        "task_s2_auxiliary_analyses": s2,
    }
    return {**payload, "analysis_sha256": digest(payload)}
