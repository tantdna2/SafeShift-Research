"""Synthetic CT3-M1 contract tests and read-only TRAIN anchor verification."""

import ast
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from safeshift.evaluation import ct2_m1
from safeshift.evaluation import ct3_audit as audit
from safeshift.evaluation.qwen_composite import digest
from safeshift.evaluation.triage import SourceIdentity
from scripts.run_ct3_queue_audit import render_html

ROOT = Path(__file__).resolve().parents[1]
ANCHOR = ROOT / "data/processed/withheld/ct3_anchor_queue_summary.json"
CLI = ROOT / "scripts/run_ct3_queue_audit.py"


def rehash(export):
    export["export_sha256"] = digest({k: v for k, v in export.items() if k != "export_sha256"})
    return export


def fixture(kind):
    cases = {"v1": ("synthetic-minimal",), "v11": ("alpha", "beta", "gamma", "delta"),
             "overload": ("synthetic-overload-1", "synthetic-overload-2")}[kind]
    cohort = digest(["synthetic-ct3", list(cases)])
    observations = {
        ("alpha", ct2_m1.IVL): "Level01", ("alpha", ct2_m1.MINI): "INVALID",
        ("beta", ct2_m1.IVL): "Level04", ("beta", ct2_m1.MINI): None,
        ("gamma", ct2_m1.MINI): "TECHNICAL_ERROR", ("delta", ct2_m1.MINI): "Level04",
    }
    ledger = ct2_m1.acquire(
        cases, len(cases), {"v1": 1, "v11": 10, "overload": 4}[kind],
        lambda peer, case: observations.get((case, peer), "INVALID"),
        peer=ct2_m1.IVL if kind == "overload" else None,
        mode="split" if kind == "v11" else "single",
    )
    ranked = ct2_m1.rank_review(cases, ledger, "severity", mandatory=kind == "overload")
    queue = ct2_m1.seal_queue(ranked, ledger, 1 if kind == "overload" else len(cases))
    identity = SourceIdentity("synthetic/MiniCPM", "fixture-revision", "fixture-implementation",
                              digest("fixture-config"), "fixture-run", "fixture-series", "fixture-attempt")
    artifact = digest("fixture-artifact")
    original = audit.execution_lineage(identity, status="INVALID", label="INVALID",
                                       artifact_sha256=artifact, original_strict_c1_label="INVALID")
    provenance = {"products": {ct2_m1.MINI: {"synthetic": {
        key: original[key] for key in ("model_id", "revision", "config_sha256", "artifact_sha256")
    }}}}
    base = ct2_m1.ct3_export(ranked, queue, ledger, cohort_hash=cohort, provenance=provenance,
                            rule="stratified_hnlo_acquisition" if kind == "v11" else "synthetic_fixture",
                            source_by_case=dict.fromkeys(cases, "SYNTHETIC"),
                            focal_labels=dict.fromkeys(cases, "Level04"))
    if kind != "v11":
        return base
    ids = [row["audit_case_id"] for row in base["queue_items"]]
    base["queue_items"][2]["reason"] = "HNLO_ACQUISITION"
    rehash(base)
    hnlo = tuple(audit.QUEUE_HNLO_STATES[i] for i in (1, 2, 0, 3))
    return audit.build_ct3_v11_export(
        base_export=base, hnlo_by_case=dict(zip(ids, hnlo)),
        op_case_keys={case: f"{i:032x}" for i, case in enumerate(ids, 1)},
        lineage_by_case={ids[0]: {
            "original_execution": original,
            "cpu_derived": {"derivation_id": "Normalization-V1", "decision_ref": "SYNTHETIC-DECISION",
                            "source_seal_sha256": artifact, "derived_label": "Level04"},
        }},
    )


def grant_for(queue, role, scope):
    body = {"role": role, "cohort_sha256": queue["cohort_sha256"], "scope": scope}
    return {**body, "grant_sha256": digest(body)}


def payload(queue, decision="DEFER_ADJUDICATION"):
    return {"audit_case_id": queue["queue_items"][0]["audit_case_id"], "reviewer_code": "fixture-reviewer",
            "policy_or_rubric_version": "fixture-v1", "reason_code": "SYNTHETIC_REVIEW",
            "reviewer_decision": decision, "timestamp_utc": "2026-12-07T02:03:04Z"}


def write_fixture(path, value):
    path.write_bytes(audit.canonical_bytes(value) + b"\n")
    return path


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def leaves(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from leaves(child)
    elif isinstance(value, list):
        for child in value:
            yield from leaves(child)
    else:
        yield value


class CT3AuditTests(unittest.TestCase):
    def setUp(self):
        self.queue = fixture("v11")
        self.minimal = fixture("v1")
        self.overload = fixture("overload")
        if ANCHOR.exists():
            self.assertEqual(file_sha(ANCHOR), audit.ANCHOR_FILE_SHA256)
            self.addCleanup(lambda: self.assertEqual(file_sha(ANCHOR), audit.ANCHOR_FILE_SHA256))

    def scratch(self):
        root = ROOT / "data/processed"
        root.mkdir(parents=True, exist_ok=True)
        temp = TemporaryDirectory(prefix="ct3-test-", dir=root)
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def cli(self, *args, code=0):
        before = file_sha(ANCHOR) if ANCHOR.exists() else None
        result = subprocess.run([sys.executable, "-B", str(CLI), *map(str, args)], cwd=ROOT,
                                capture_output=True, check=False)
        if before is not None:
            self.assertEqual(file_sha(ANCHOR), before)
        self.assertEqual(result.returncode, code, result.stderr.decode("utf-8"))
        return result

    def assert_halt(self, code, operation, *args, **kwargs):
        with self.assertRaises(audit.AuditError) as caught:
            operation(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)
        return caught.exception

    def test_three_tiers_six_peer_states_and_four_hnlo_states(self):
        report = audit.audit_report(self.queue)
        self.assertEqual(report["result_status"], audit.SYNTHETIC)
        self.assertEqual(report["audit_id_custody"], "OP_CASE_KEY_DERIVED")
        self.assertFalse(report["hnlo_cross_series_pooled"])
        cases = report["cases"]
        self.assertEqual({case["hnlo_state"] for case in cases}, set(audit.QUEUE_HNLO_STATES))
        self.assertEqual(report["reason_counts"]["HNLO_ACQUISITION"], 1)
        self.assertEqual(cases[0]["audit_case_id"],
                         digest(["ct3-v1.1-op-case", self.queue["cohort_sha256"], f"{1:032x}"]))
        self.assertNotIn(f"{1:032x}", audit.canonical_bytes(report).decode())
        self.assertEqual({peer["state"] for case in cases for peer in case["cpu_derived"]["peers"].values()},
                         {"UNQUERIED_PEER", "PEER_NORMAL", "PEER_HAZARD", "PEER_INVALID",
                          "PEER_TECHNICAL_ERROR", "PURCHASED_OUTPUT_MISSING"})
        case = cases[0]
        self.assertEqual(case["original_execution"]["original_strict_c1_label"], "INVALID")
        self.assertEqual(case["cpu_derived"]["derived_label"], "Level04")
        self.assertEqual(case["field_status"]["cpu_derived"]["derived_label"], "conflict")
        self.assertEqual(case["field_status"]["human_reviewer_decisions"], "unavailable")
        for case in cases:
            self.assertLessEqual(set(leaves(case["field_status"])), set(audit.EVIDENCE_STATE_FLAGS))
            for peer in case["cpu_derived"]["peers"].values():
                if peer["state"] == "UNQUERIED_PEER":
                    self.assertIsNone(peer["label"])
        self.assertEqual(len(audit.audit_report(self.queue, filter_by="conflict")["cases"]), 1)

    def test_minimal_v1_and_overload(self):
        report = audit.audit_report(self.minimal)
        self.assertEqual(report["schema"], audit.V1)
        self.assertEqual(report["readiness_state"], audit.METADATA_ONLY)
        over = audit.audit_report(self.overload, filter_by="overload")
        self.assertEqual(over["budget"]["capacity_status"], "OVERLOAD")
        self.assertEqual(over["budget"]["mandatory_backlog_n"], 1)
        self.assertEqual(over["cases"][0]["reason"], "PURCHASED_ABSTENTION")


    def test_pinned_registry_format_and_exact_file(self):
        directory = self.scratch()
        path = write_fixture(directory / "queue.json", self.queue)
        key = file_sha(path)
        entry = asdict(audit._PINNED_QUEUE_SEALS[key])
        subset = write_fixture(directory / "seals.json", {key: entry})
        receipt = self.cli("verify", "--queue", path, "--seal-registry", subset)
        self.assertEqual(json.loads(receipt.stdout)["verified_cases_n"], 4)
        for registry in ({key: {**entry, "trusted": True}}, {"a" * 64: entry}, {key: {}}):
            with self.subTest(registry=registry):
                self.assert_halt("UNTRUSTED_OR_UNPINNED_SEAL", audit.EvidenceIntegrityGate, registry)
        self.assert_halt("UNTRUSTED_OR_UNPINNED_SEAL", audit.EvidenceIntegrityGate({}).load, path)
        path.write_bytes(path.read_bytes() + b"\n")
        self.assert_halt("UNTRUSTED_OR_UNPINNED_SEAL", audit.EvidenceIntegrityGate().load, path)

    def test_mutated_export_and_order_and_self_declared_seals(self):
        for change in ("rank", "order", "signature", "ledger_sha256", "cohort_sha256", "queue_sha256"):
            with self.subTest(change=change):
                tampered = deepcopy(self.queue)
                code = "EXPORT_SHA256_MISMATCH"
                if change == "rank":
                    tampered["queue_items"][0]["rank"] = 2
                elif change == "order":
                    tampered["queue_items"][:2] = reversed(tampered["queue_items"][:2])
                    self.assertNotEqual(digest(tampered["queue_items"]), digest(self.queue["queue_items"]))
                elif change == "signature":
                    tampered["export_sha256"] = "e" * 64
                else:
                    tampered[change] = "a" * 64
                    tampered.update(approved=True, trusted=True)
                    rehash(tampered)
                    code = "UNTRUSTED_OR_UNPINNED_SEAL"
                self.assert_halt(code, audit.audit_report, tampered)
        swapped = deepcopy(self.queue)
        swapped["queue_items"][:2] = reversed(swapped["queue_items"][:2])
        for rank, row in enumerate(swapped["queue_items"], 1):
            row["rank"] = rank
        self.assert_halt("UNTRUSTED_OR_UNPINNED_SEAL", audit.audit_report, rehash(swapped))

    def test_multiturn_persistence_and_receipts(self):
        directory = self.scratch()
        path = directory / "review.jsonl"
        first_receipt, second_receipt = directory / "head1.json", directory / "head2.json"
        first = audit.AppendOnlyReviewLog(path, self.queue).append(payload(self.queue),
                                                                   head_receipt_out=first_receipt)
        first_bytes = path.read_bytes()
        before = sorted(directory.iterdir())
        verified = audit.verify_review_event_chain(audit.read_review_log(path), self.queue,
                                                   trusted_head=audit.read_json(first_receipt))
        self.assertEqual(verified, (first,))
        self.assertEqual(list(sorted(directory.iterdir())), before)
        self.assertEqual(path.read_bytes(), first_bytes)
        second = audit.AppendOnlyReviewLog(path, self.queue).append(
            payload(self.queue, "ESCALATE_HAZARD_L1"), trusted_head=audit.read_json(first_receipt),
            head_receipt_out=second_receipt,
        )
        events = audit.read_review_log(path)
        self.assertEqual([row["sequence"] for row in events], [1, 2])
        self.assertEqual(second["prev_event_sha256"], first["event_sha256"])
        self.assertEqual(second["evidence_snapshot_sha256"], first["evidence_snapshot_sha256"])
        self.assertTrue(path.read_bytes().startswith(first_bytes))
        report = audit.audit_report(self.queue, events=events, trusted_head=audit.read_json(second_receipt))
        self.assertEqual(report["chain_head_anchoring"], audit.ANCHORED)
        case = report["cases"][0]
        self.assertEqual(case["human_reviewer_decisions"], (first, second))
        self.assertEqual(case["field_status"]["human_reviewer_decisions"], "conflict")
        self.assertEqual(case["evidence_snapshot_sha256"], first["evidence_snapshot_sha256"])

    def test_hash_chain_and_snapshot_tampering(self):
        directory = self.scratch()
        path = directory / "review.jsonl"
        log = audit.AppendOnlyReviewLog(path, self.queue)
        first = log.append(payload(self.queue))
        second = log.append(payload(self.queue, "ESCALATE_HAZARD_L1"))
        for change in ({"reason_code": "replaced"}, {"prev_event_sha256": "b" * 64},
                       {"event_sha256": "c" * 64}, {"reviewer_decision": "UNRECOGNIZED"},
                       {"sequence": 3}):
            with self.subTest(change=change):
                raw = b"".join(audit.canonical_bytes(row) + b"\n"
                               for row in (first, {**second, **change}))
                path.write_bytes(raw)
                code = "CHAIN_TAMPERED" if {"prev_event_sha256", "reviewer_decision"} & change.keys() else (
                    "LOG_TRUNCATED_OR_CORRUPT")
                self.assert_halt(code, log.append, payload(self.queue))
                self.assertEqual(path.read_bytes(), raw)
                self.assertFalse(log.lock_path.exists())
        self.assert_halt("LOG_TRUNCATED_OR_CORRUPT", audit.verify_review_event_chain,
                         (second, first), self.queue)
        self.assert_halt("CHAIN_TAMPERED", audit.verify_review_event_chain,
                         ({k: v for k, v in first.items() if k != "reason_code"},), self.queue)
        wrong_snapshot = ct2_m1.append_review_event(
            self.queue, (), {**payload(self.queue), "evidence_snapshot_sha256": "d" * 64},
        )
        self.assert_halt("EVIDENCE_SNAPSHOT_MISMATCH", audit.verify_review_event_chain,
                         (wrong_snapshot,), self.queue)

    def test_tail_deletion_anchored_and_unanchored(self):
        directory = self.scratch()
        path, receipt = directory / "review.jsonl", directory / "head.json"
        log = audit.AppendOnlyReviewLog(path, self.queue)
        log.append(payload(self.queue))
        one_line = path.read_bytes()
        log.append(payload(self.queue), head_receipt_out=receipt)
        head = audit.read_json(receipt)
        self.assert_halt("LOG_TAIL_DELETED_OR_HEAD_MISMATCH", audit.verify_review_event_chain,
                         audit.read_review_log(path), self.queue,
                         trusted_head={**head, "receipt_sha256": "a" * 64})
        queue_path = write_fixture(directory / "queue.json", self.queue)
        for truncated in (one_line, b""):
            with self.subTest(remaining_lines=truncated.count(b"\n")):
                path.write_bytes(truncated)
                result = self.cli("verify", "--queue", queue_path, "--review-log", path,
                                  "--trusted-head-receipt", receipt, code=2)
                self.assertEqual(json.loads(result.stderr)["code"], "LOG_TAIL_DELETED_OR_HEAD_MISMATCH")
                report = audit.audit_report(self.queue, events=audit.read_review_log(path))
                self.assertEqual(report["chain_head_anchoring"], audit.UNANCHORED)
                self.assertIn("whole-event tail deletion", report["warnings"][0])
                self.assertEqual(path.read_bytes(), truncated)
        path.unlink()
        self.assert_halt("LOG_TAIL_DELETED_OR_HEAD_MISMATCH", log.append, payload(self.queue),
                         trusted_head=head)
        self.assertFalse(path.exists())

    def test_truncated_invalid_utf8_blank_duplicate_and_lock_contention(self):
        directory = self.scratch()
        path = directory / "review.jsonl"
        log = audit.AppendOnlyReviewLog(path, self.queue)
        log.append(payload(self.queue))
        complete = path.read_bytes()
        for raw in (complete[:-1], complete + b'{"sequence":', b"\xff\n", b"\n",
                    b'{"sequence":1,"sequence":2}\n'):
            with self.subTest(raw=raw[-24:]):
                path.write_bytes(raw)
                self.assert_halt("LOG_TRUNCATED_OR_CORRUPT", log.append, payload(self.queue))
                self.assertEqual(path.read_bytes(), raw)
                self.assertFalse(log.lock_path.exists())
        path.write_bytes(complete)
        log.lock_path.write_bytes(b"other-writer")
        self.assert_halt("LOCK_CONTENTION", log.append, payload(self.queue))
        self.assertEqual(log.lock_path.read_bytes(), b"other-writer")
        self.assertEqual(path.read_bytes(), complete)



    def test_role_grants_are_pinned_scoped_and_require_anchoring(self):
        inspector = grant_for(self.queue, "audit_inspector", "SYNTHETIC_TRACE_SUMMARY")
        post_lock = grant_for(self.queue, "post_lock_evaluator", "POST_LOCK_READINESS_SUMMARY")
        filtered = audit.audit_report(self.queue, role="audit_inspector", grant=inspector)
        self.assertEqual(filtered["synthetic_trace_summary"]["cases_with_original_execution_n"], 1)
        self.assertEqual(filtered["access_control_scope"], audit.ACCESS_CONTROL_SCOPE)
        self.assert_halt("UNTRUSTED_OR_UNPINNED_SEAL", audit.audit_report,
                         self.minimal, role="audit_inspector", grant=inspector)
        for role in audit.VALID_ROLES:
            with self.subTest(role=role):
                fake = grant_for(self.queue, role, "SELF_DECLARED")
                for grant in (fake, {**fake, "approved": True}, {**inspector, "approved": True}):
                    error = self.assert_halt("UNTRUSTED_OR_UNPINNED_SEAL", audit.audit_report,
                                             self.queue, role=role, grant=grant)
                    self.assertEqual(error.status, "ACCESS_DENIED")
                self.assert_halt("IMAGE_AUDIT_FORBIDDEN_IN_CT3_M1", audit.RoleAccessGate().authorize,
                                 role, self.queue, readiness_state=audit.IMAGE_AUTHORIZED)
        self.assert_halt("UNTRUSTED_OR_UNPINNED_SEAL", audit.audit_report,
                         self.queue, role="audit_inspector", grant=post_lock)
        self.assert_halt("TRUSTED_HEAD_REQUIRED", audit.audit_report,
                         self.queue, role="post_lock_evaluator", grant=post_lock, events=())
        activated = rehash({**self.queue, "readiness_state": audit.IMAGE_AUTHORIZED})
        self.assert_halt("IMAGE_AUDIT_FORBIDDEN_IN_CT3_M1", audit.audit_report, activated)
        head = audit.TrustedLogHead._create(self.queue, ())
        report = audit.audit_report(self.queue, role="post_lock_evaluator", grant=post_lock,
                                    events=(), trusted_head=head)
        self.assertTrue(report["post_lock_readiness_summary"]["log_head_verified"])
        self.assertEqual(report["post_lock_readiness_summary"]["L1_L3_receipts"], "unavailable")

    def test_anchor_read_only_and_append_denial(self):
        if not ANCHOR.exists():
            self.skipTest("local Git-ignored TRAIN anchor is absent")
        queue = audit.EvidenceIntegrityGate().load(ANCHOR)
        report = audit.audit_report(queue)
        self.assertEqual(report["result_status"], "EXPLORATORY_EXPOSED_TRAIN")
        self.assertEqual(report["upstream_result_status"], "PROVISIONAL_PRE_FINAL_ADMISSION")
        self.assertEqual(report["audit_id_custody"], "INTERNAL_CUSTODY_ONLY")
        self.assertEqual(len(report["cases"]), 188)
        self.assertEqual(report["provenance"]["field_status"]["products"], "verified")
        for case in report["cases"]:
            self.assertEqual(case["visual_evidence_status"], audit.NO_IMAGE)
            self.assertEqual(case["hnlo_state"], "NOT_USED_BY_POLICY")
            self.assertEqual(set(case["original_execution"].values()), {None})
            self.assertEqual(set(case["field_status"]["original_execution"].values()), {"unavailable"})
            self.assertEqual(case["field_status"]["cpu_derived"]["derivation_id"], "unavailable")
            self.assertEqual(case["field_status"]["human_reviewer_decisions"], "unavailable")
            self.assertLessEqual(set(leaves(case["field_status"])), set(audit.EVIDENCE_STATE_FLAGS))
        self.assertEqual(report["review_events_n"], 0)
        path = self.scratch() / "real-review.jsonl"
        self.assert_halt("REAL_DATA_REVIEW_LOG_FORBIDDEN_IN_CT3_M1",
                         audit.AppendOnlyReviewLog, path, queue)
        failure = self.cli("append-decision", "--queue", ANCHOR, "--review-log", path,
                           "--audit-case-id", "e" * 64, "--reviewer-code", "fixture-reviewer",
                           "--policy-version", "fixture-v1", "--decision", "DEFER_ADJUDICATION",
                           "--reason-code", "SYNTHETIC_REVIEW", "--timestamp-utc", "2026-12-07T02:03:04Z",
                           code=2)
        self.assertEqual(json.loads(failure.stderr)["code"], "REAL_DATA_REVIEW_LOG_FORBIDDEN_IN_CT3_M1")
        self.assertEqual(list(path.parent.iterdir()), [])

    def test_cli_render_determinism_escaping_and_no_overwrite(self):
        directory = self.scratch()
        queue_path = write_fixture(directory / "queue.json", self.queue)
        log_path = directory / "review.jsonl"
        first_head = directory / "head.json"
        args = ("append-decision", "--queue", queue_path, "--review-log", log_path,
                "--audit-case-id", self.queue["queue_items"][0]["audit_case_id"],
                "--reviewer-code", "fixture-reviewer", "--policy-version", "fixture-v1",
                "--decision", "DEFER_ADJUDICATION", "--reason-code", "SYNTHETIC_REVIEW",
                "--timestamp-utc", "2026-12-07T02:03:04Z", "--head-receipt-out", first_head)
        self.cli(*args)
        before = log_path.read_bytes()
        self.assertEqual(json.loads(self.cli(*args, code=2).stderr)["code"], "OUTPUT_ALREADY_EXISTS")
        self.assertEqual(log_path.read_bytes(), before)
        render = ("render-report", "--queue", queue_path, "--review-log", log_path,
                  "--trusted-head-receipt", first_head, "--format", "json,md,html", "--output-dir")
        run1, run2 = directory / "run1", directory / "run2"
        self.cli(*render, run1)
        self.cli(*render, run2)
        for ext in ("json", "md", "html"):
            self.assertEqual((run1 / f"report.{ext}").read_bytes(), (run2 / f"report.{ext}").read_bytes())
        self.assertEqual(json.loads(self.cli(*render, run1, code=2).stderr)["code"], "OUTPUT_ALREADY_EXISTS")
        existing = run1 / "report.json"
        before = existing.read_bytes()
        result = self.cli("verify", "--queue", queue_path, "--output", existing, code=2)
        self.assertEqual(json.loads(result.stderr)["code"], "OUTPUT_ALREADY_EXISTS")
        self.assertEqual(existing.read_bytes(), before)
        injected = '<script>alert(1)</script>" onload="evil()'
        html = render_html({"provenance": injected, "error_code": injected,
                            "cases": [{"rank": injected, "audit_case_id": injected}]})
        self.assertNotIn("<script>", html)
        self.assertNotIn(' onload="evil()', html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;&quot;", html)
        self.assertIn("default-src 'none'; style-src 'unsafe-inline';", html)
        self.assertIn("Content-Security-Policy", html)

    def test_allowed_paths_and_stdlib(self):
        scratch = self.scratch()
        self.assertTrue(scratch.is_relative_to(ROOT / "data/processed"))
        for source in (ROOT / "safeshift/evaluation/ct3_audit.py", CLI):
            tree = ast.parse(source.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module]
                for name in names:
                    self.assertTrue(name.startswith("safeshift.") or name in sys.stdlib_module_names, name)
        for path in (ROOT.parent / "data/processed/refused.json", ROOT / "outside.json",
                     scratch / "safe.json:stream", scratch / ".." / ".." / "outside.json"):
            with self.subTest(path=path):
                self.assert_halt("OUTPUT_PATH_FORBIDDEN", audit.output_path, path)


if __name__ == "__main__":
    unittest.main()
