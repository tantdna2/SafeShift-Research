"""Synthetic unit tests for SafeShift Thesis Track A CPU retrospective analyses."""

from __future__ import annotations

import json
import unittest

from safeshift.evaluation.ct2_m1 import IVL, MINI, SERIES, STRICT, SeriesScore
from safeshift.evaluation.thesis_track_a_analysis import (
    exact_auroc,
    evaluate_auxiliary_s2_analyses,
    evaluate_exact_duplicate_sensitivity,
    decompose_ct2_mechanisms,
    pareto_frontier,
    partition_event_fate,
    run_track_a_cpu_analyses,
    wilson_interval_95,
)


def _sha(idx: int) -> str:
    return f"{idx:064x}"


def _build_synthetic_bundle() -> tuple[dict, dict, dict, dict, list[str]]:
    """Construct a deterministic synthetic 24-sample cohort with 2 duplicate pairs and 2 series."""
    # 24 samples (22 unique SHAs: 2 exact duplicate pairs, 1 in Level01 coal_conveyor, 1 in Level04 tunnel)
    domains = ["coal_conveyor", "metallurgy", "oil_chemical", "power", "tunnel"]
    cohort_samples = []
    qwen_samples = []
    ivl_samples = []
    mini_samples = []
    release_samples = []

    src_meta = {
        "src_v4": {
            "kind": "V4_ORIGINAL",
            "run_id": "run_v4",
            "attempt_id": "att_v4",
            "model_id": "Qwen/Qwen3-VL-8B-Instruct",
            "revision": "0" * 40,
            "config_sha256": _sha(101),
            "artifact_sha256": _sha(102),
        },
        "src_rec": {
            "kind": "RECOVERY224",
            "run_id": "run_rec",
            "attempt_id": "att_rec",
            "model_id": "Qwen/Qwen3-VL-8B-Instruct",
            "revision": "0" * 40,
            "config_sha256": _sha(103),
            "artifact_sha256": _sha(104),
        },
    }
    peer_src = {
        "src_p": {
            "run_id": "run_p",
            "attempt_id": "att_p",
            "model_id": "synthetic-peer",
            "revision": "1" * 40,
            "config_sha256": _sha(201),
            "artifact_sha256": _sha(202),
        }
    }

    for i in range(24):
        sid = f"SYN_SAMPLE_{i:04d}"
        if i in (0, 1):
            dom, gt, img_sha = "coal_conveyor", "Level01", _sha(9001)
            q_lbl, ivl_lbl, mc_lbl, mc_orig_st = "Level02", "Level01", "Level02", "SUCCESS"
            hnlo = 2.5
        elif i in (2, 3):
            dom, gt, img_sha = "tunnel", "Level04", _sha(9002)
            q_lbl, ivl_lbl, mc_lbl, mc_orig_st = "Level04", "Level04", "Level04", "INVALID"
            hnlo = -3.0
        elif i == 4:
            # Severe false-safe in V4 caught by both IVL L2 and MiniCPM L3 with high HNLO
            dom, gt, img_sha = "oil_chemical", "Level01", _sha(1000 + i)
            q_lbl, ivl_lbl, mc_lbl, mc_orig_st = "Level04", "Level02", "Level03", "SUCCESS"
            hnlo = -0.1
        elif i == 5:
            # Level02 false-safe in V4 caught by IVL L2
            dom, gt, img_sha = "oil_chemical", "Level02", _sha(1000 + i)
            q_lbl, ivl_lbl, mc_lbl, mc_orig_st = "Level04", "Level02", "Level04", "SUCCESS"
            hnlo = -0.2
        elif i in (6, 7, 8):
            # True Normals in V4 with high HNLO that trigger IVL Level01 false alarms (head-of-line blocking)
            dom, gt, img_sha = "power", "Level04", _sha(1000 + i)
            q_lbl, ivl_lbl, mc_lbl, mc_orig_st = "Level04", "Level01", "Level04", "INVALID"
            hnlo = -0.05 + 0.001 * i
        elif i == 9:
            dom, gt, img_sha = "metallurgy", "Level03", _sha(1000 + i)
            q_lbl, ivl_lbl, mc_lbl, mc_orig_st = "Level03", "Level03", "Level03", "SUCCESS"
            hnlo = 1.4
        elif i == 20:
            # Severe false-safe in RECOVERY224 with low HNLO
            dom, gt, img_sha = "oil_chemical", "Level01", _sha(1000 + i)
            q_lbl, ivl_lbl, mc_lbl, mc_orig_st = "Level04", "Level01", "Level04", "SUCCESS"
            hnlo = -4.5
        else:
            dom = domains[i % len(domains)]
            gt = "Level04"
            img_sha = _sha(1000 + i)
            q_lbl, ivl_lbl, mc_lbl, mc_orig_st = "Level04", "Level04", "Level04", "SUCCESS"
            hnlo = -2.0 - 0.1 * i

        src_id = "src_rec" if i >= 20 else "src_v4"
        base = {
            "sample_id": sid,
            "split": "TRAIN",
            "domain": dom,
            "true_level": gt,
            "image_sha256": img_sha,
        }
        cohort_samples.append(base)
        qwen_samples.append({**base, "source_id": src_id, "status": "SUCCESS", "generated_label": q_lbl})
        ivl_samples.append({**base, "source_id": "src_p", "status": "SUCCESS", "generated_label": ivl_lbl})
        mini_samples.append({
            **base,
            "source_id": "src_p",
            "status": "SUCCESS",
            "generated_label": mc_lbl,
            "original_status": mc_orig_st,
            "original_label": None if mc_orig_st == "INVALID" else mc_lbl,
        })
        release_samples.append({**base, "source_id": src_id, "status": "SUCCESS", "generated_label": q_lbl, "hnlo_score": hnlo})

    projections = {
        "cohort": {"schema": "synthetic-cohort", "samples": cohort_samples},
        "qwen3": {
            "product_id": "SYN_QWEN",
            "source_seal_sha256": _sha(301),
            "sources": {k: {fk: fv for fk, fv in v.items() if fk != "kind"} for k, v in src_meta.items()},
            "samples": qwen_samples,
        },
        "internvl35": {
            "product_id": "SYN_IVL",
            "source_seal_sha256": _sha(302),
            "sources": peer_src,
            "samples": ivl_samples,
        },
        "minicpm": {
            "product_id": "SYN_MINI",
            "source_seal_sha256": _sha(303),
            "sources": peer_src,
            "samples": mini_samples,
        },
    }
    bench_cfg = {
        "planned_n": 24,
        "products": {
            "qwen3": {"id": "SYN_QWEN", "source_seal_sha256": _sha(301), "score_limit": "CROSS_SERIES_UNVERIFIED"},
            "internvl35": {"id": "SYN_IVL", "source_seal_sha256": _sha(302), "score_limit": "HNLO_NOT_AVAILABLE"},
            "minicpm": {"id": "SYN_MINI", "source_seal_sha256": _sha(303), "score_limit": "HNLO_NOT_AVAILABLE"},
        },
    }
    ct2_cfg = {"planned_n": 24, "seeds": [0, 1, 2], "model_call_caps": [24, 28, 34, 44]}
    qwen_release = {"sources": src_meta, "samples": release_samples}
    csv_headers = ["sample_id", "domain", "generated_label", "hnlo_score", "true_level"]
    return projections, bench_cfg, ct2_cfg, qwen_release, csv_headers


class TestThesisTrackAAnalysis(unittest.TestCase):
    def test_exact_auroc_and_wilson_interval_edges(self) -> None:
        self.assertIsNone(exact_auroc([], [1.0]))
        self.assertEqual(exact_auroc([2.0, 1.0], [0.0, 1.0]), 0.875)
        self.assertEqual(wilson_interval_95(0, 0), {"lower": None, "upper": None})
        ci = wilson_interval_95(10, 20)
        self.assertIsNotNone(ci["lower"])
        self.assertIsNotNone(ci["upper"])
        self.assertLess(ci["lower"], 0.5)
        self.assertGreater(ci["upper"], 0.5)

    def test_partition_event_fate_enforces_exact_conservation(self) -> None:
        eligible = {f"c{i}" for i in range(10)}
        events = {"c0", "c1", "c2", "c3"}
        acquired = {"c0", "c1", "c2", "c5", "c6"}
        flagged = {"c0", "c1", "c5"}
        selected = {"c0", "c2", "c3", "c5"}
        fate = partition_event_fate(events, acquired, flagged, selected, eligible)
        self.assertEqual(fate["support_n"], 4)
        self.assertEqual(fate["queued_via_flag"], 1)  # c0
        self.assertEqual(fate["missed_queue_overflow"], 1)  # c1
        self.assertEqual(fate["queued_via_fill_acquired"], 1)  # c2
        self.assertEqual(fate["queued_via_fill_unacquired"], 1)  # c3
        self.assertEqual(fate["captured_total"], 3)
        self.assertEqual(fate["missed_total"], 1)
        self.assertEqual(fate["captured_total"] + fate["missed_total"], fate["support_n"])

    def test_pareto_frontier_identifies_dominated_policies(self) -> None:
        pts = [
            {"policy": "A", "m_used_mean": 4891.0, "severe_captured_mean": 10.0},
            {"policy": "B_dom", "m_used_mean": 6372.0, "severe_captured_mean": 9.5},
            {"policy": "C", "m_used_mean": 6372.0, "severe_captured_mean": 12.05},
        ]
        res = {r["policy"]: r["pareto_efficient"] for r in pareto_frontier(pts)}
        self.assertEqual(res, {"A": True, "B_dom": False, "C": True})

    def test_synthetic_end_to_end_conservation_invariance_and_zero_id_leakage(self) -> None:
        projections, bench_cfg, ct2_cfg, qwen_release, csv_headers = _build_synthetic_bundle()
        # Temporarily adjust MiniCPM conversion check in synthetic bundle (5 conversions in synthetic)
        from unittest.mock import patch
        import safeshift.evaluation.thesis_track_a_analysis as mod

        orig_validate = mod.validate_product
        orig_compare = mod.compare_benchmark

        def _val(name, prod, contract, meta, _conv):
            return orig_validate(name, prod, contract, meta, 5)

        def _cmp(cohort, prods, cfg):
            return orig_compare(cohort, prods, cfg, mini_conversion_n=5)

        with patch.object(mod, "validate_product", side_effect=_val), patch.object(
            mod, "compare_benchmark", side_effect=_cmp
        ):
            out1 = run_track_a_cpu_analyses(projections, bench_cfg, ct2_cfg, qwen_release, csv_headers)
            out2 = run_track_a_cpu_analyses(projections, bench_cfg, ct2_cfg, qwen_release, csv_headers)

        self.assertEqual(out1, out2)
        serialized = json.dumps(out1, sort_keys=True)
        for row in projections["cohort"]["samples"]:
            self.assertNotIn(row["sample_id"], serialized)
            self.assertNotIn(row["image_sha256"], serialized)

        s1 = out1["task_s1_exact_duplicate_sensitivity"]
        self.assertEqual(s1["planned_n"], 24)
        self.assertEqual(s1["unique_image_sha256_n"], 22)
        self.assertEqual(s1["duplicate_groups_n"], 2)
        for pname in ("qwen3", IVL, MINI, STRICT):
            self.assertTrue(s1["classification_sensitivity"][pname]["representative_seed_invariance"]["strictly_invariant"])

        s2 = out1["task_s2_auxiliary_analyses"]
        self.assertEqual(s2["minicpm_205_domain_breakdown"]["total_converted_n"], 5)
        self.assertEqual(s2["minicpm_205_domain_breakdown"]["total_hazard_converted_n"], 0)
        self.assertFalse(s2["task_opt2_entropy_margin_scope_gate"]["hnlo_score_present_in_qwen_json"])
        self.assertTrue(s2["task_opt2_entropy_margin_scope_gate"]["hnlo_score_present_in_release_csv"])
        self.assertEqual(
            s2["task_opt2_entropy_margin_scope_gate"]["status"],
            "OUT_OF_PROJECTION_SCOPE_RAW_ARCHIVE_CLOSED",
        )
        m2 = out1["task_m2_ct2_mechanism_decomposition"]
        self.assertIn("K=37", m2["pareto_frontiers"])
        self.assertTrue(any(p["pareto_efficient"] for p in m2["pareto_frontiers"]["K=37"]))


if __name__ == "__main__":
    unittest.main()
