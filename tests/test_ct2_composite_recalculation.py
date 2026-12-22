"""Synthetic and adversarial unit tests for unified Qwen3 Composite V1 recalculation."""

from __future__ import annotations

import ast
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from safeshift.evaluation import ct3_audit
from safeshift.evaluation.ct2_composite_recalculation import (
    UNIFIED_PRODUCT_ID,
    UnifiedScore,
    exact_auroc_with_delong,
    pairwise_auroc_oracle,
    run_ct2_composite_recalculation,
    unified_global_arms,
    unified_hnlo_order,
    verify_unified_hnlo_comparability,
)
from safeshift.evaluation.ct2_m1 import IVL, MINI, acquire, rank_review, seal_queue
from scripts import run_ct2_composite_recalculation as cli

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha(idx: int) -> str:
    return f"{idx:064x}"


def _build_synthetic_recalc_bundle() -> dict:
    """Deterministic 24-sample synthetic cohort with 2 exact-SHA pairs (1 cross-series) and 0 real data."""
    domains = ["coal_conveyor", "metallurgy", "oil_chemical", "power", "tunnel"]
    rev = "a" * 40
    src_meta = {
        "v4_s0": {
            "kind": "V4_ORIGINAL",
            "run_id": "syn_run_v4",
            "attempt_id": "att_v4",
            "model_id": "Qwen/Qwen3-VL-8B-Instruct",
            "revision": rev,
            "config_sha256": _sha(101),
            "artifact_sha256": _sha(102),
            "archive_sha256": _sha(103),
            "manifest_sha256": _sha(104),
            "samples_sha256": _sha(105),
        },
        "recovery224": {
            "kind": "RECOVERY224",
            "run_id": "syn_run_rec",
            "attempt_id": "att_rec",
            "model_id": "Qwen/Qwen3-VL-8B-Instruct",
            "revision": rev,
            "config_sha256": _sha(106),
            "artifact_sha256": _sha(107),
            "archive_sha256": _sha(108),
            "manifest_sha256": _sha(109),
            "samples_sha256": _sha(110),
        },
    }
    peer_src = {
        "peer_0": {
            "run_id": "syn_peer",
            "attempt_id": "att_peer",
            "model_id": "synthetic-peer-vlm",
            "revision": "b" * 40,
            "config_sha256": _sha(201),
            "artifact_sha256": _sha(202),
        }
    }

    cohort_rows = []
    qwen_rows = []
    ivl_rows = []
    mini_rows = []
    release_rows = []

    for i in range(24):
        sid = f"SYN_CASE_{i:04d}"
        src_id = "recovery224" if i >= 18 else "v4_s0"
        if i in (0, 1):
            # Same-unit exact-SHA duplicate pair (predicted Hazard)
            dom, gt, img_sha = "coal_conveyor", "Level01", _sha(9101)
            q_lbl, ivl_lbl, mc_lbl, mc_orig = "Level02", "Level01", "Level02", "SUCCESS"
            hnlo = 6.25
        elif i in (2, 19):
            # Cross-series exact-SHA duplicate pair (v4_s0 vs recovery224, identical raw HNLO)
            dom, gt, img_sha = "tunnel", "Level04", _sha(9102)
            q_lbl, ivl_lbl, mc_lbl, mc_orig = "Level04", "Level04", "Level04", "INVALID"
            hnlo = -4.125
        elif i in (4, 5, 18):
            # Severe false-safes in E with high unified HNLO and InternVL Level02 flags (one in recovery224)
            dom, gt, img_sha = "oil_chemical", "Level01", _sha(2000 + i)
            q_lbl, ivl_lbl, mc_lbl, mc_orig = "Level04", "Level02", ("Level03" if i == 4 else "Level04"), "SUCCESS"
            hnlo = -0.15 - 0.05 * i
        elif i in (6, 7):
            # Moderate Level02 false-safes with high HNLO, peer blind (caught by Unified HNLO-Only!)
            dom, gt, img_sha = "power", "Level02", _sha(2000 + i)
            q_lbl, ivl_lbl, mc_lbl, mc_orig = "Level04", "Level04", "Level04", "SUCCESS"
            hnlo = -0.12 - 0.02 * i
        elif i in (8, 9):
            # True Normal cases with high HNLO triggering InternVL Level01 false alarms
            dom, gt, img_sha = "power", "Level04", _sha(2000 + i)
            q_lbl, ivl_lbl, mc_lbl, mc_orig = "Level04", "Level01", "Level04", "INVALID"
            hnlo = 0.20 - 0.03 * i
        elif i in (20, 21):
            # Explicit hazards in recovery224 so batch hazard prevalence differs from v4_s0
            dom, gt, img_sha = "oil_chemical", "Level01", _sha(2000 + i)
            q_lbl, ivl_lbl, mc_lbl, mc_orig = "Level01", "Level01", "Level01", "SUCCESS"
            hnlo = 11.0 + 0.5 * i
        else:
            dom = domains[i % len(domains)]
            gt = "Level04"
            img_sha = _sha(2000 + i)
            q_lbl, ivl_lbl, mc_lbl, mc_orig = "Level04", "Level04", "Level04", "SUCCESS"
            hnlo = -5.0 - 0.25 * i

        base = {
            "sample_id": sid,
            "split": "TRAIN",
            "domain": dom,
            "true_level": gt,
            "image_sha256": img_sha,
        }
        cohort_rows.append(base)
        qwen_rows.append({**base, "source_id": src_id, "status": "SUCCESS", "generated_label": q_lbl})
        ivl_rows.append({**base, "source_id": "peer_0", "status": "SUCCESS", "generated_label": ivl_lbl})
        mini_rows.append({
            **base,
            "source_id": "peer_0",
            "status": "SUCCESS",
            "generated_label": mc_lbl,
            "original_status": mc_orig,
            "original_label": None if mc_orig == "INVALID" else mc_lbl,
        })
        release_rows.append({
            **base,
            "source_id": src_id,
            "source_ordinal": i,
            "status": "SUCCESS",
            "generated_label": q_lbl,
            "hnlo_score": hnlo,
        })

    eligible_n = sum(r["generated_label"] == "Level04" for r in qwen_rows)
    projections = {
        "cohort": {"schema": "synthetic-cohort", "samples": cohort_rows},
        "qwen3": {
            "product_id": UNIFIED_PRODUCT_ID,
            "source_seal_sha256": _sha(301),
            "sources": {k: {fk: fv for fk, fv in v.items() if fk != "kind"} for k, v in src_meta.items()},
            "samples": qwen_rows,
        },
        "internvl35": {
            "product_id": "SYN_IVL",
            "source_seal_sha256": _sha(302),
            "sources": peer_src,
            "samples": ivl_rows,
        },
        "minicpm": {
            "product_id": "SYN_MINI",
            "source_seal_sha256": _sha(303),
            "sources": peer_src,
            "samples": mini_rows,
        },
    }
    bench_cfg = {
        "planned_n": 24,
        "products": {
            "qwen3": {"id": UNIFIED_PRODUCT_ID, "source_seal_sha256": _sha(301), "score_limit": "UNIFIED_VERIFIED"},
            "internvl35": {"id": "SYN_IVL", "source_seal_sha256": _sha(302), "score_limit": "HNLO_NOT_AVAILABLE"},
            "minicpm": {"id": "SYN_MINI", "source_seal_sha256": _sha(303), "score_limit": "HNLO_NOT_AVAILABLE"},
        },
    }
    config = {
        "schema": "safeshift-ct2-composite-recalculation-v1-synthetic",
        "result_status": "SYNTHETIC_ONLY",
        "upstream_result_status": "SYNTHETIC_ONLY",
        "official_products": [UNIFIED_PRODUCT_ID, "SYN_IVL", "SYN_MINI"],
        "decisions": {"SYN-1": "Synthetic test"},
        "planned_n": 24,
        "eligible_n": eligible_n,
        "model_call_caps": [24, 30, 34, 24 + eligible_n],
        "review_caps": [2, 5, 8],
        "reference_review_caps": [10],
        "anchor": {"model_call_cap": 24 + eligible_n, "review_cap": 5, "seed": 0},
        "seeds": [0, 1, 2],
        "raw_gate": {
            "step": 7,
            "prefix_ids": [4913, 82, 38618, 8274, 3252, 4449, 15],
            "candidate_ids": [16, 17, 18, 19],
            "mass_min": 0.999999,
            "abs_tolerance": 1e-12,
        },
    }
    qwen_release = {"sources": src_meta, "samples": release_rows}
    screening = {"cells": [], "model_call_caps": []}
    return {
        "config": config,
        "bench_cfg": bench_cfg,
        "projections": projections,
        "qwen_release": qwen_release,
        "screening": screening,
        "provenance": {"synthetic": True},
    }


class TestUnifiedScoreAndAUROC(unittest.TestCase):
    def test_stdlib_only_and_no_hardcoded_drive_paths(self) -> None:
        checked = (
            REPO_ROOT / "safeshift/evaluation/ct2_composite_recalculation.py",
            REPO_ROOT / "scripts/run_ct2_composite_recalculation.py",
            REPO_ROOT / "configs/analysis/ct2_composite_recalculation.v1.json",
        )
        abs_win = re.compile(r"(?<![A-Za-z])[A-Za-z]:(?:\\(?![sSdDwWbBnrt])|/)")
        for path in checked:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(abs_win.search(text), f"Hardcoded drive path in {path.name}")
            if path.suffix == ".py":
                allowed_internal = {"safeshift", "scripts"} if path.parent.name == "scripts" else {"safeshift"}
                parsed = ast.parse(text)
                for node in ast.walk(parsed):
                    mods = [item.name for item in node.names] if isinstance(node, ast.Import) else ()
                    if isinstance(node, ast.ImportFrom):
                        self.assertEqual(node.level, 0)
                        mods = [node.module]
                    for mod in mods:
                        pkg = mod.split(".", 1)[0]
                        self.assertTrue(pkg in sys.stdlib_module_names or pkg in allowed_internal, mod)

    def test_unified_score_comparisons_and_guards(self) -> None:
        a = UnifiedScore(UNIFIED_PRODUCT_ID, 1.5)
        b = UnifiedScore(UNIFIED_PRODUCT_ID, -2.0)
        other_prod = UnifiedScore("OTHER_PRODUCT", 0.0)
        self.assertGreater(a, b)
        self.assertEqual(a - b, 3.5)
        self.assertTrue(a.positive())
        self.assertFalse(b.positive())
        with self.assertRaisesRegex(ValueError, "common verified product"):
            _ = a < other_prod
        with self.assertRaisesRegex(ValueError, "rescaling is forbidden"):
            _ = a / 2.0
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaisesRegex(ValueError, "invalid unified HNLO"):
                UnifiedScore(UNIFIED_PRODUCT_ID, bad)

    def test_auroc_matches_pairwise_oracle_and_monotone_invariance(self) -> None:
        pos = [3.2, 1.0, 1.0, -0.5, 4.8]
        neg = [1.0, -2.0, -3.5, 0.0, 2.1, -1.1]
        res = exact_auroc_with_delong(pos, neg)
        oracle = pairwise_auroc_oracle(pos, neg)
        self.assertIsNotNone(oracle)
        self.assertAlmostEqual(res["auroc"], oracle, places=12)
        self.assertTrue(res["oracle_verified"])
        self.assertLessEqual(0.0, res["ci95_lower"])
        self.assertGreaterEqual(1.0, res["ci95_upper"])

        transformed_pos = [2.75 * x - 9.4 for x in pos]
        transformed_neg = [2.75 * x - 9.4 for x in neg]
        res_trans = exact_auroc_with_delong(transformed_pos, transformed_neg)
        self.assertAlmostEqual(res["auroc"], res_trans["auroc"], places=12)
        self.assertAlmostEqual(res["delong_se"], res_trans["delong_se"], places=12)


class TestComparabilityGateAndGTBlindness(unittest.TestCase):
    def test_comparability_gate_rejects_cross_unit_duplicate_drift_and_revision_mismatch(self) -> None:
        bundle = _build_synthetic_recalc_bundle()
        meta = {r["sample_id"]: r for r in bundle["projections"]["cohort"]["samples"]}
        scores, _, _, rep = verify_unified_hnlo_comparability(
            bundle["qwen_release"], meta, bundle["config"]
        )
        self.assertEqual(rep["status"], "VERIFIED_UNIFIED_COMPARABLE")
        self.assertEqual(len(scores), 24)
        self.assertTrue(rep["exact_sha256_duplicate_natural_experiment"]["all_pairs_exact_zero"])
        self.assertGreater(
            rep["negative_control_per_batch_zscore"]["per_series_zscore_induced_abs_diff_max"],
            0.0,
        )

        # Inject an artificial +0.05 batch calibration offset into the cross-series duplicate in recovery224
        drifted = deepcopy(bundle["qwen_release"])
        for row in drifted["samples"]:
            if row["sample_id"] == "SYN_CASE_0019":
                row["hnlo_score"] += 0.05
        with self.assertRaisesRegex(ValueError, "exact-SHA duplicate score mismatch"):
            verify_unified_hnlo_comparability(drifted, meta, bundle["config"])

        # Inject a model revision mismatch between v4_s0 and recovery224
        bad_rev = deepcopy(bundle["qwen_release"])
        bad_rev["sources"]["recovery224"]["revision"] = "c" * 40
        with self.assertRaisesRegex(ValueError, "immutable revision"):
            verify_unified_hnlo_comparability(bad_rev, meta, bundle["config"])

    def test_unpurchased_mutation_and_truth_erasure_invariance(self) -> None:
        order = ["c0", "c1", "c2", "c3", "c4", "c5"]
        scores = {c: UnifiedScore(UNIFIED_PRODUCT_ID, float(10 - i)) for i, c in enumerate(order)}
        acq_ord = unified_hnlo_order(order, scores)
        ivl_base = {"c0": "Level02", "c1": "Level04", "c2": "Level01", "c3": "Level04", "c4": "Level02", "c5": "Level04"}
        mini_base = dict.fromkeys(order, "Level04")

        def run_with(ivl_map):
            read_fn = lambda p, c: (ivl_map if p == IVL else mini_base)[c]
            leds, arms, _ = unified_global_arms(order, order, 6, 9, read_fn, acq_ord, acq_ord)
            rk = rank_review(arms["unified_hnlo_acq_internvl_severity"][0], leds["unified_hnlo_ivl"], "severity")
            q = seal_queue(rk, leds["unified_hnlo_ivl"], 2)
            return leds["unified_hnlo_ivl"].sha256, q.sha256

        # Mutate unpurchased tail c4, c5 (since cap=9 purchases only 3 cases: c0, c1, c2)
        ivl_mutated = {**ivl_base, "c4": "Level01", "c5": "Level01"}
        self.assertEqual(run_with(ivl_base), run_with(ivl_mutated))

        # Full pipeline truth erasure / label flip invariance check
        bundle = _build_synthetic_recalc_bundle()
        ev1, anc1, prev1 = run_ct2_composite_recalculation(**bundle)

        flipped = deepcopy(bundle)
        for proj_name in ("cohort", "qwen3", "internvl35", "minicpm"):
            for row in flipped["projections"][proj_name]["samples"]:
                row["true_level"] = "Level04" if row["true_level"] == "Level01" else "Level01"
        for row in flipped["qwen_release"]["samples"]:
            row["true_level"] = "Level04" if row["true_level"] == "Level01" else "Level01"

        ev2, anc2, prev2 = run_ct2_composite_recalculation(**flipped)
        self.assertNotEqual(ev1["endpoint_support"], ev2["endpoint_support"])
        self.assertEqual(anc1["queue_sha256"], anc2["queue_sha256"])
        self.assertEqual(prev1["queue_sha256"], prev2["queue_sha256"])

        cell = "M=30,K=5"
        for arm in ("unified_hnlo_acq_internvl_severity", "internvl_severity"):
            s1 = [(r["ledger_sha256"], r["queue_sha256"]) for r in ev1["e1_e2_e3"]["full_cohort"][cell][arm]["seeds"]]
            s2 = [(r["ledger_sha256"], r["queue_sha256"]) for r in ev2["e1_e2_e3"]["full_cohort"][cell][arm]["seeds"]]
            self.assertEqual(s1, s2)

    def test_end_to_end_reproducibility_zero_leakage_and_cli_overwrite_guard(self) -> None:
        bundle = _build_synthetic_recalc_bundle()
        ev1, _, prev1 = run_ct2_composite_recalculation(**bundle)
        ev2, _, prev2 = run_ct2_composite_recalculation(**bundle)
        self.assertEqual(ev1, ev2)
        self.assertEqual(prev1, prev2)
        ct3_audit._check_private(prev1)

        serialized = json.dumps(ev1, sort_keys=True) + json.dumps(prev1, sort_keys=True)
        for row in bundle["projections"]["cohort"]["samples"]:
            self.assertNotIn(row["sample_id"], serialized)
            self.assertNotIn(row["image_sha256"], serialized)

        # At M=24 (0 peer calls), Unified HNLO-Only captures more false-safes than Uniform Random
        m0_cell = ev1["e1_e2_e3"]["full_cohort"]["M=24,K=5"]
        self.assertGreater(
            m0_cell["unified_hnlo_only"]["summary"]["false_safe_captured_n"]["mean"],
            m0_cell["random_matched"]["summary"]["false_safe_captured_n"]["mean"],
        )
        decomp_rows = ev1["unified_mechanism_decomposition"]["step_by_step_decomposition"]
        self.assertGreater(len(decomp_rows), 10)
        for drow in decomp_rows:
            for ekey in ("severe_false_safe", "all_false_safe"):
                m_dict = drow[ekey]["mean"]
                self.assertAlmostEqual(
                    m_dict["captured_total"] + m_dict["missed_total"],
                    m_dict["support_n"],
                    places=12,
                )
        self.assertIn("K=5", ev1["unified_mechanism_decomposition"]["pareto_frontiers"])

        # Guarded CLI write-once and overwrite refusal
        storage = REPO_ROOT / "data/processed"
        storage.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=storage, prefix="ct2-comp-recalc-test-") as tmp:
            out_dir = Path(tmp) / "fresh-run"
            rel_out = out_dir.relative_to(REPO_ROOT).as_posix()
            argv = [
                "--input-dir", "fixture",
                "--screening-v1", "fixture",
                "--qwen3-release-dir", "fixture",
                "--output-dir", rel_out,
            ]
            with patch.object(cli, "load_inputs", return_value=(bundle, {"locked_paths_and_pins": []})) as mocked, \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(argv), 0)
                first_bytes = (out_dir / "ct2_composite_recalculation.json").read_bytes()
                # Second call to same output directory must fail closed with exit code 2 without modifying bytes
                self.assertEqual(cli.main(argv), 2)
                self.assertEqual((out_dir / "ct2_composite_recalculation.json").read_bytes(), first_bytes)
                mocked.assert_called_once()


if __name__ == "__main__":
    unittest.main()
