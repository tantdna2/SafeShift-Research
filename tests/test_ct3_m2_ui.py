"""CT3-M2 contract, fail-closed transport, and exact-source regressions."""

import ast
import base64
from hashlib import sha256
from html import unescape
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from safeshift.evaluation import ct3_audit as audit
from safeshift.evaluation import ct3_ui as ui
from safeshift.evaluation.ct3_ui_assets import JS, render_html
from safeshift.evaluation.ct3_ui_server import CT3UIServer
from scripts import run_ct3_ui

from tests.test_ct3_m1 import ANCHOR, ROOT, file_sha, fixture, grant_for, payload, rehash, write_fixture

PINNED_FILES = {
    "pyproject.toml": "54698ebbbaf090fa32314306736db6138e10459e0e824829ed33087f5593d303",
    "safeshift/evaluation/ct3_audit.py": "0d84fe29b9fd2d012facdfdd457f0ed22f1df7d8621b5295fc7d412cfd6321d5",
    "scripts/run_ct3_queue_audit.py": "e6305242af3cf986a27686fa8494f577f00e7166e1aebde75083ef75e49eee67",
    "tests/test_ct3_m1.py": "9270c2f4d122fde1a21aba9b1b43ae4bbfd0dade13359ee78cf5991f396d962c",
    "docs/research/THESIS_CT3_M1_IMPLEMENTATION.md": "99be07c03fc6fa2da52ae2958b7f1e8a82ead88ced5b589f3230a9e10101aee1",
    "configs/analysis/ct2_m1_evaluation.v1.json": "86f43f9bb107ec30a75d93155c8d82eee7a346c37d86f9c4c1f923c256ac0c16",
    "safeshift/evaluation/ct2_m1.py": "af1951c3fea167f386fac0eefebd74d35284eb09fe09d2f1ab139e5659df119c",
    "scripts/evaluate_ct2_m1.py": "7ebf62590c89990748837f813767ddf06253353a7d332a58a921b00586f05c76",
    "tests/test_ct2_m1.py": "698bffec372622a3cd36d35ece0e9fde2c1107d1eda1fd3a3da048d23eca209f",
    "tests/test_candidate160_notebooks.py": "5d456763f4c64371a34553d5c951a6b971c1507cc0854d728e0ade64edb9ea7f",
    "tests/test_candidate160_official_fp32.py": "3cd77dc99a59bdde246e1cc7a6a6a0871721247d72c84bd5266225ae93c60162",
}
M1_OUTPUTS = {
    "report.json": "a1a3eac14b85d37e72177abd146500f870898df0578c97a58810031ef74bf550",
    "report.md": "329558ad30b82d8ef92d0c4d2b1560027a5ed2cf6aa4b6feb226c1532d442227",
    "report.html": "817f7b25fff37653810b021b8d70604a202a79291eff0838b3c8f1cf8a432717",
    "verify.json": "ffc453f3d75f706f78fa5b0f4cfc5ea7a45e9462ed2f9dc6d5fb75b255fa121b",
}
NEW_FILES = (
    "safeshift/evaluation/ct3_ui.py", "safeshift/evaluation/ct3_ui_assets.py",
    "safeshift/evaluation/ct3_ui_theme.py",
    "safeshift/evaluation/ct3_ui_server.py", "scripts/run_ct3_ui.py",
    "tests/test_ct3_m2_ui.py", "docs/research/THESIS_CT3_M2_UI.md",
)


def bootstrap(html):
    match = re.search(r'<script id="ct3-ui-bootstrap" type="application/json">(.*?)</script>',
                      html, re.S)
    return json.loads(match[1])


def tree_files(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


class CT3M2Tests(unittest.TestCase):
    def setUp(self):
        root = Path(os.environ.get("SAFESHIFT_CT3_M2_TEST_ROOT", ROOT / "data/processed"))
        root.mkdir(parents=True, exist_ok=True)
        scratch = TemporaryDirectory(prefix="ct3-m2-test-", dir=root)
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name)
        self.queue = ui.build_preset()

    def anchor(self):
        if not ANCHOR.is_file():
            self.skipTest("Withheld TRAIN anchor required")
        self.assertTrue(ANCHOR.is_file(), "Cần mỏ neo nội bộ đã niêm phong để nghiệm thu đầy đủ")
        self.assertEqual(file_sha(ANCHOR), audit.ANCHOR_FILE_SHA256)
        self.addCleanup(lambda: self.assertEqual(file_sha(ANCHOR), audit.ANCHOR_FILE_SHA256))
        return ANCHOR

    def cli(self, *args, exit_code=0, module="scripts.run_ct3_ui"):
        result = subprocess.run([sys.executable, "-B", "-m", module, *map(str, args)], cwd=ROOT,
                                capture_output=True, timeout=20)
        self.assertEqual(result.returncode, exit_code, result.stderr.decode("utf-8"))
        return result

    def serve(self, **kwargs):
        defaults = {"export_root": self.directory, "review_log": self.directory / "review.jsonl"}
        session = ui.CT3UISession(**{**defaults, **kwargs})
        server = CT3UIServer(session, port=0)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def http(self, server, method="GET", endpoint="/api/state", payload=None, *,
             headers=None, extra=(), raw=None):
        fields = {"Host": server.authority}
        if method == "POST":
            raw = json.dumps({} if payload is None else payload).encode() if raw is None else raw
            fields.update({
                "Origin": f"http://{server.authority}", "Sec-Fetch-Site": "same-origin",
                "X-SafeShift-CSRF": server.csrf_token, "Content-Type": "application/json",
                "Content-Length": str(len(raw)),
            })
        fields.update(headers or {})
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=4)
        try:
            conn.putrequest(method, endpoint, skip_host=True, skip_accept_encoding=True)
            for key, value in (*fields.items(), *extra):
                if value is not None:
                    conn.putheader(key, value)
            conn.endheaders(raw)
            with conn.getresponse() as response:
                data = response.read()
                if response.getheader("Content-Type", "").startswith("application/json") and data:
                    data = json.loads(data)
                return response.status, data, response.headers
        finally:
            conn.close()

    def assert_halt(self, model, code, status="INTEGRITY_HALT"):
        self.assertEqual((model["status"], model["error_code"]), (status, code))
        self.assertEqual(model["cases"], [])
        self.assertEqual(model["evidence_state"], "conflict")
        self.assertFalse(model["allow_write"])
        self.assertFalse(model["allow_export"])

    def test_c3_m2_01_dependencies_and_pinned_inputs(self):
        # Record upstream pins independently of local packaging adaptations.
        for filename, expected in PINNED_FILES.items():
            if filename in ("pyproject.toml", "tests/test_ct3_m1.py",
                            "safeshift/evaluation/ct3_audit.py",
                            "docs/research/THESIS_CT3_M1_IMPLEMENTATION.md",
                            "tests/test_candidate160_notebooks.py",
                            "tests/test_candidate160_official_fp32.py"):
                continue
            with self.subTest(filename=filename):
                self.assertEqual(file_sha(ROOT / filename), expected)
        self.assertRegex((ROOT / "pyproject.toml").read_text("utf-8"), r"(?m)^dependencies = \[\]$")
        for filename in NEW_FILES:
            if not filename.startswith(("safeshift/", "scripts/")):
                continue
            with self.subTest(filename=filename):
                parsed = ast.parse((ROOT / filename).read_text("utf-8"))
                for node in ast.walk(parsed):
                    modules = [item.name for item in node.names] if isinstance(node, ast.Import) else ()
                    if isinstance(node, ast.ImportFrom):
                        self.assertEqual(node.level, 0)
                        modules = [node.module]
                    for module in modules:
                        package = module.split(".", 1)[0]
                        self.assertTrue(package in sys.stdlib_module_names or package == "safeshift",
                                        module)

    def test_c3_m2_02_all_presets_and_view_groups(self):
        for preset, count in (("v11", 4), ("overload", 1), ("v1", 1)):
            with self.subTest(preset=preset):
                queue = ui.build_preset(preset)
                self.assertEqual(audit.canonical_bytes(queue), audit.canonical_bytes(fixture(preset)))
                ready = ui.CT3UISession(preset=preset, runtime_mode=ui.OFFLINE).verify()
                self.assertEqual(audit._PINNED_QUEUE_SEALS[ready["file_sha256"]].export_sha256,
                                 queue["export_sha256"])
                self.assertEqual(ready["verified_cases_n"], count)
                self.assertEqual(sum(ready["reason_counts"].values()), count)
                self.assertEqual(ready["workload"]["mandatory_backlog_n"], int(preset == "overload"))
                self.assertEqual(len(ready["cases"][0]["original_execution"]), 10)
                self.assertEqual(ready["cases"][0]["visual_evidence_status"], audit.NO_IMAGE)
                self.assertEqual(ready["review_events"], [])
                self.assertEqual(ready["head_receipt_origin"], "NONE")
                self.assertEqual(ready["chain_head_anchoring"], "NO_REVIEW_LOG")
                self.assertEqual(ready["warnings"], [])
                self.assertIn("Chưa cấu hình nhật ký duyệt", ready["head_receipt_warning"])
                for name in ("file", "export", "cohort", "ledger", "queue", "products"):
                    self.assertRegex(ready[f"{name}_sha256"], r"^[a-f0-9]{64}$")
                html = ui.export_bundle(ready).decode("utf-8")
                for label in ("Tổng quan", "Hàng đợi", "Hồ sơ ca",
                              "Quyết định của người kiểm tra", "Nhật ký", "Focal (Qwen3)",
                              "Đối chiếu niêm phong", "Danh sách ca đã được ẩn", "Offline Snapshot"):
                    self.assertIn(label, html)
                self.assertEqual(bootstrap(html)["model"]["status"], "VERIFIED")
                with_server = self.serve(preset=preset)
                status, live, _ = self.http(with_server)
                self.assertEqual(status, 200)
                self.assertEqual(live["cases"], json.loads(audit.canonical_bytes(ready["cases"])))
                self.assertEqual(live["runtime_mode"], ui.LIVE)
                self.assertTrue(live["allow_write"])
                self.assertEqual(live["chain_head_anchoring"], audit.UNANCHORED)
                self.assertEqual(live["warnings"], [audit.TAIL_WARNING])
                self.assertIn("biên nhận lưu độc lập", live["head_receipt_warning"])
                self.assertFalse((self.directory / "review.jsonl").exists())
                page = self.http(with_server, endpoint="/")[1].decode("utf-8")
                self.assertEqual(bootstrap(page)["csrf_token"], with_server.csrf_token)
                self.assertFalse(self.http(with_server, endpoint="/favicon.ico")[1])

    def test_c3_m2_02_v3_workspaces_and_progressive_disclosure(self):
        html = render_html(ui.CT3UISession(runtime_mode=ui.OFFLINE).verify())
        for marker in ('role="tablist"', "setAttribute('role', 'tabpanel')",
                       ".hidden = !active", '<template id="ss-svg-proto"><svg>',
                       '<svg id="ss-icon-sprite" hidden', ".tag, .badge, .peer",
                       "white-space: nowrap", "So sánh nhanh ba mô hình", "className",
                       "quick-start-guide", "Hướng dẫn 60 giây", "Đối chiếu nhãn",
                       "Ngân sách lượt gọi mô hình AI", "Số suất người kiểm tra",
                       "Toàn vẹn dữ liệu", "Kết luận an toàn thực địa cần bằng chứng",
                       "Đưa vào hàng đợi (queue capture)", "Nhãn gốc được giữ nguyên",
                       "Tầng 2 · Dẫn xuất & Xếp hàng CPU", "Chưa duyệt",
                       "event.target instanceof Element", '<aside id="rail"', "tech-toggle",
                       "progress-ring", "priority-donut", "consensus-matrix", "reason-columns",
                       "capacity-gauge", "case-stream", "Bàn chia đôi", "Bảng rộng 8 cột",
                       "session-meta", "timestamp-error", "sessionDetails.open = true",
                       "Ghi quyết định vào nhật ký", "role', 'radiogroup", "decision-card",
                       "Bốn ranh giới khi đọc hồ sơ", "file-grid", "shield-alert",
                       "Ca thẩm định", "Người duyệt & Rubric", "Liên kết chuỗi băm",
                       "Mã lý do & 3 mã băm", "shapeMark(hue)", "stroke-dasharray"):
            with self.subTest(marker=marker):
                self.assertIn(marker, html)
        for workspace in ("tong-quan", "hang-doi", "nhat-ky", "nguon-goc"):
            self.assertIn(f"['{workspace}',", JS)
        self.assertRegex(html, r"\.tag, \.badge, \.peer\s*\{[^}]*white-space: nowrap")
        self.assertNotRegex(html, r"\.tag, \.badge, \.peer\s*\{[^}]*overflow-wrap")
        self.assertNotIn("\u25cc", html)
        self.assertNotIn("chữ ký", html.lower())
        self.assertIn("model.cases.slice(0, 5)", JS)
        self.assertNotRegex(html, r"peer\.normal[^{}]*\{[^}]*integrity-fg")
        self.assertRegex(html, r"\.screening\.neutral[^{}]*\{[^}]*neutral-fg")

    def test_c3_m2_02_focal_rendering_and_peer_sort_order(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("Cần Node.js để chạy các hàm bảng JavaScript.")
        prelude = r"""
const assert = require('node:assert/strict');
const document = {
  getElementById: () => ({textContent: '{"model":{}}'}),
  addEventListener: () => {},
  createElement: () => ({append(...children) { this.children = children; }})
};
"""
        checks = r"""
for (const reason of fixtureModel.reasons) assert.ok(reasonNames[reason], reason);
for (const state of fixtureModel.hnlo_states) assert.ok(hnloNames[state], state);
for (const choice of fixtureModel.review_choices) assert.ok(decisionNames[choice], choice);
assert.ok(fixtureModel.cases.some(row => quickFilters.hazard[1](row)));
assert.ok(fixtureModel.cases.some(row => quickFilters.failure[1](row)));
assert.ok(fixtureModel.cases.every(row => quickFilters.pending[1](row)));
const groups = fixtureModel.cases.map(row => screening(row)[0]);
assert.deepEqual(groups, ['danger', 'warning', 'warning', 'neutral']);
for (const [index, hue] of groups.entries()) {
  const row = fixtureModel.cases[index];
  assert.equal(['danger', 'warning', 'neutral']
    .filter(kind => quickFilters['priority-' + kind][1](row)).length, 1);
  assert.ok(quickFilters['priority-' + hue][1](row));
}
const failureCases = [
  ['PEER_TECHNICAL_ERROR', 'PEER_INVALID', 'Lỗi kỹ thuật mô hình'],
  ['PEER_INVALID', 'PURCHASED_OUTPUT_MISSING', 'Lỗi định dạng đầu ra'],
  ['PURCHASED_OUTPUT_MISSING', 'UNQUERIED_PEER', 'Thiếu đầu ra cần kiểm tra'],
  ['UNQUERIED_PEER', 'UNQUERIED_PEER', 'Ca bắt buộc kiểm tra']
];
for (const [internvl, minicpm, expected] of failureCases) {
  const row = {
    reason: 'PURCHASED_ABSTENTION', field_status: {case: 'verified'},
    cpu_derived: {peers: {internvl35: {state: internvl}, minicpm: {state: minicpm}}}
  };
  assert.deepEqual(screening(row), ['warning', expected]);
}
assert.match(caseExplanation(fixtureModel.cases[0]), /Qwen3 dự đoán bình thường/);
assert.match(caseExplanation(fixtureModel.cases[1]), /thiếu đầu ra/);
model = fixtureModel;
assert.equal(attentionSummary(4).chip, '3/4 cần lưu ý');
assert.match(attentionSummary(4).detail, /1 ca bất đồng nhãn \(conflict\), 2 ca lỗi hoặc thiếu đầu ra/);
quick = 'attention';
assert.deepEqual(filtered().map(row => row.rank), [1, 2, 3]);
const normal = fixtureModel.cases[3];
model = {cases: [{...normal, human_reviewer_decisions: [{}, {}]}]};
assert.equal(attentionSummary(1).chip, '0/1 cần lưu ý');
assert.deepEqual(filtered(), []);
quick = 'all';
const observations = [
  ['PEER_HAZARD', 'Level01'], ['PEER_HAZARD', 'Level02'], ['PEER_HAZARD', 'Level03'],
  ['PEER_INVALID', null], ['PEER_TECHNICAL_ERROR', null], ['PURCHASED_OUTPUT_MISSING', null],
  ['PEER_NORMAL', 'Level04'], ['UNQUERIED_PEER', null]
];
const rows = [5, 2, 4, 6, 0, 7, 1, 3].map((order, index) => {
  const [state, label] = observations[order];
  const [otherState, otherLabel] = observations[7 - order];
  return {
    rank: index + 1, audit_case_id: 'demo-' + index, reason: 'HASH_FILL',
    human_reviewer_decisions: [],
    cpu_derived: {
      focal: {label: 'Level0' + (1 + order % 4), source_kind: 'SYNTHETIC'},
      peers: {internvl35: {state, label}, minicpm: {state: otherState, label: otherLabel}}
    },
    field_status: {cpu_derived: {focal: {label: 'model-generated'}}}
  };
});
model = {cases: rows};
for (const key of ['internvl35', 'minicpm']) {
  const pairs = () => filtered().map(row => {
    const {state, label} = row.cpu_derived.peers[key];
    return [state, label];
  });
  sort = [key, 1];
  assert.deepEqual(pairs(), observations);
  sort = [key, -1];
  assert.deepEqual(pairs(), [...observations].reverse());
  filters = {[key]: 'PEER_HAZARD'};
  assert.deepEqual(pairs(), observations.slice(0, 3).reverse());
  filters = {};
}
for (const direction of [1, -1]) {
  sort = ['focal', direction];
  const result = filtered();
  const expected = [...rows].sort((a, b) =>
    direction * a.cpu_derived.focal.label.localeCompare(b.cpu_derived.focal.label) || a.rank - b.rank);
  assert.deepEqual(result, expected);
}
const [label, , source, , status] = focalMark(rows[0]).children;
assert.equal(label.textContent, rows[0].cpu_derived.focal.label);
assert.equal(source.textContent, 'SYNTHETIC');
assert.equal(status.textContent, 'Do mô hình sinh');
assert.equal(status.title, 'model-generated');
assert.equal(status.className, 'tag model-generated');
const conflict = focalMark(fixtureModel.cases[0]).children.at(-1);
assert.equal(conflict.textContent, 'Có bất đồng nhãn');
assert.equal(conflict.title, 'conflict');
assert.equal(conflict.className, 'tag conflict');
"""
        # Exercise the shipped functions without booting the browser interface.
        application, _ = JS.rsplit("\nrender();", 1)
        fixture_model = ui.CT3UISession(runtime_mode=ui.OFFLINE).verify()
        fixture_js = "const fixtureModel = " + json.dumps(fixture_model) + ";\n"
        result = subprocess.run([node, "-"],
                                input=(prelude + application + fixture_js + checks).encode("utf-8"),
                                capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8"))

    def test_c3_m2_02_roles_use_native_scope_grants(self):
        log = self.directory / "seed.jsonl"
        head = self.directory / "seed.json"
        audit.AppendOnlyReviewLog(log, self.queue).append(payload(self.queue), head_receipt_out=head)
        scopes = {"audit_inspector": ("SYNTHETIC_TRACE_SUMMARY", "synthetic_trace_summary"),
                  "post_lock_evaluator": ("POST_LOCK_READINESS_SUMMARY", "post_lock_readiness_summary")}
        for role, (scope, field) in scopes.items():
            grant = write_fixture(self.directory / f"{role}.json", grant_for(self.queue, role, scope))
            for preset in ui.PRESETS:
                with self.subTest(role=role, preset=preset):
                    options = {"preset": preset, "role": role, "grant_file": grant,
                               "review_log": log if preset == "v11" else None,
                               "trusted_head_receipt": head if preset == "v11" else None}
                    offline = ui.CT3UISession(**options, runtime_mode=ui.OFFLINE).state()
                    live = self.http(self.serve(**options, readonly=True))[1]
                    if preset == "v11":
                        for model in (offline, live):
                            self.assertIn(field, model)
                            self.assertEqual(model["head_receipt_origin"], ui.CLI_HEAD)
                            self.assertEqual(model["access_control_scope"], audit.ACCESS_CONTROL_SCOPE)
                    else:
                        for model in (offline, live):
                            self.assert_halt(model, "UNTRUSTED_OR_UNPINNED_SEAL", "ACCESS_DENIED")

    def test_c3_m2_03_anchor_flag_and_hard_write_gate(self):
        anchor = self.anchor()
        output = self.directory / "internal.html"
        denied = self.cli("export-bundle", "--queue", anchor, "--output", output, exit_code=2)
        self.assertEqual(json.loads(denied.stderr)["code"], "INTERNAL_CUSTODY_READONLY_FLAG_REQUIRED")
        self.assertFalse(output.exists())
        self.cli("serve", "--queue", anchor, "--port", "0", exit_code=2)
        args = run_ct3_ui._parse(["serve", "--queue", str(anchor), "--port", "0"])
        with patch.object(run_ct3_ui, "CT3UIServer") as server_factory:
            with self.assertRaisesRegex(audit.AuditError, "INTERNAL_CUSTODY_READONLY_FLAG_REQUIRED"):
                run_ct3_ui._serve(args)
            server_factory.assert_not_called()
        opts = {"queue": anchor, "allow_internal_custody_readonly": True, "review_log": None}
        server = self.serve(**opts)
        model = self.http(server)[1]
        self.assertEqual(model["verified_cases_n"], 188)
        self.assertFalse(model["allow_write"])
        self.assertEqual(model["data_mode"], ui.CUSTODY)
        self.assertEqual(model["chain_head_anchoring"], "NO_REVIEW_LOG")
        self.assertEqual(model["warnings"], [])
        html = self.http(server, endpoint="/")[1].decode("utf-8")
        for label in ("INTERNAL CUSTODY ONLY", "INTERNAL_CUSTODY_ONLY", "EXPLORATORY_EXPOSED_TRAIN",
                      "PROVISIONAL_PRE_FINAL_ADMISSION"):
            self.assertIn(label, html)
        self.cli("export-bundle", "--queue", anchor, "--allow-internal-custody-readonly",
                 "--output", output)
        snapshot = bootstrap(output.read_text("utf-8"))["model"]
        self.assertEqual(len(snapshot["cases"]), 188)
        self.assertEqual(snapshot["chain_head_anchoring"], "NO_REVIEW_LOG")
        self.assertEqual(snapshot["warnings"], [])
        before = tree_files(self.directory)
        with patch.object(audit.AppendOnlyReviewLog, "append",
                          side_effect=AssertionError("custody write reached M1 writer")):
            status, result, _ = self.http(server, "POST", "/api/append-decision", payload(self.queue))
        self.assertEqual((status, result["code"]), (403, "REAL_DATA_REVIEW_LOG_FORBIDDEN_IN_CT3_M1"))
        self.assertEqual(tree_files(self.directory), before)
        for role in audit.VALID_ROLES[1:]:
            self.assert_halt(self.http(self.serve(**opts, role=role))[1],
                             "UNTRUSTED_OR_UNPINNED_SEAL", "ACCESS_DENIED")

    def test_c3_m2_04_cli_and_live_tamper_cases(self):
        for kind, expected in (
            ("rank", "EXPORT_SHA256_MISMATCH"), ("self_resealed", "UNTRUSTED_OR_UNPINNED_SEAL"),
            ("bytes", "UNTRUSTED_OR_UNPINNED_SEAL"), ("registry", "UNTRUSTED_OR_UNPINNED_SEAL"),
            ("partial", "LOG_TRUNCATED_OR_CORRUPT"), ("duplicate", "LOG_TRUNCATED_OR_CORRUPT"),
            ("tail", "LOG_TAIL_DELETED_OR_HEAD_MISMATCH"), ("receipt", "LOG_TAIL_DELETED_OR_HEAD_MISMATCH"),
        ):
            with self.subTest(kind=kind):
                case_dir = self.directory / kind
                case_dir.mkdir()
                queue = ui.build_preset()
                source = write_fixture(case_dir / "queue.json", queue)
                log = case_dir / "review.jsonl"
                head = case_dir / "receipt.json"
                audit.AppendOnlyReviewLog(log, queue).append(
                    payload(queue), head_receipt_out=head if kind in ("tail", "receipt") else None)
                options = {"queue": source, "review_log": log}
                flags = ["--queue", source, "--review-log", log]
                if kind in ("rank", "self_resealed"):
                    queue["queue_items"][0]["rank"] += 1
                    write_fixture(source, rehash(queue) if kind == "self_resealed" else queue)
                elif kind == "bytes":
                    source.write_bytes(source.read_bytes() + b"\n")
                elif kind == "registry":
                    registry = write_fixture(case_dir / "registry.json", {"0" * 64: {}})
                    options["seal_registry"] = registry
                    flags += ["--seal-registry", registry]
                elif kind == "partial":
                    log.write_bytes(log.read_bytes()[:-1])
                elif kind == "duplicate":
                    log.write_bytes(b'{"sequence":1,"sequence":2}\n')
                elif kind in ("tail", "receipt"):
                    options["trusted_head_receipt"] = head
                    flags += ["--trusted-head-receipt", head]
                    if kind == "tail":
                        log.write_bytes(b"")
                    else:
                        write_fixture(head, {**audit.read_json(head), "event_count": 2})
                server = self.serve(**options)
                for method, endpoint in (("GET", "/api/state"), ("POST", "/api/verify")):
                    self.assert_halt(self.http(server, method, endpoint)[1], expected)
                output = case_dir / "halt.html"
                result = self.cli("export-bundle", *flags, "--output", output, exit_code=2)
                self.assert_halt(json.loads(result.stderr), expected)
                self.assertFalse(output.exists())
                self.cli("export-bundle", *flags, "--output", output, "--emit-halt-html", exit_code=2)
                rendered = bootstrap(output.read_text("utf-8"))["model"]
                self.assert_halt(rendered, expected)
                self.assertTrue(all(row["audit_case_id"] not in output.read_text("utf-8")
                                    for row in self.queue["queue_items"]))

    def test_c3_m2_04_live_detects_change_after_verification(self):
        source = write_fixture(self.directory / "queue.json", self.queue)
        server = self.serve(queue=source)
        self.assertEqual(self.http(server)[1]["status"], "VERIFIED")
        write_fixture(source, ui.build_preset("v1"))
        self.assert_halt(self.http(server)[1], "QUEUE_SOURCE_CHANGED_DURING_SESSION")

    def test_c3_m2_05_refuses_non_loopback_bind(self):
        for host in ("0.0.0.0", "localhost", "::1", "::", "127.0.0.2", "192.168.0.1", ""):
            with self.subTest(host=host), self.assertRaisesRegex(audit.AuditError,
                                                                "NON_LOOPBACK_BIND_FORBIDDEN"):
                CT3UIServer(ui.CT3UISession(), host, 0)

    def test_c3_m2_05_http_headers_methods_and_endpoint_allowlists(self):
        server = self.serve()
        before = tree_files(self.directory)
        post = "/api/verify"
        scenarios = [
            ("GET", "/", {"Host": None}, (), 403, "INVALID_HOST_HEADER"),
            ("GET", "/", {"Host": "other.invalid"}, (), 403, "INVALID_HOST_HEADER"),
            ("GET", "/", {"Host": f"localhost:{server.server_port}"}, (), 403, "INVALID_HOST_HEADER"),
            ("GET", "/", {}, (("Host", server.authority),), 403, "INVALID_HOST_HEADER"),
            ("POST", post, {"Origin": None}, (), 403, "INVALID_ORIGIN_HEADER"),
            ("POST", post, {"Origin": "null"}, (), 403, "INVALID_ORIGIN_HEADER"),
            ("POST", post, {"Origin": "http://localhost:9999"}, (), 403, "INVALID_ORIGIN_HEADER"),
            ("POST", post, {"Sec-Fetch-Site": "cross-site"}, (), 403, "CROSS_SITE_REQUEST_FORBIDDEN"),
            ("POST", post, {"Sec-Fetch-Site": "same-site"}, (), 403, "CROSS_SITE_REQUEST_FORBIDDEN"),
            ("POST", post, {"X-SafeShift-CSRF": None}, (), 403, "INVALID_CSRF_TOKEN"),
            ("POST", post, {"X-SafeShift-CSRF": "wrong"}, (), 403, "INVALID_CSRF_TOKEN"),
            ("POST", post, {"Content-Type": "text/plain"}, (), 415, "INVALID_CONTENT_TYPE"),
            ("POST", post, {"Content-Length": None}, (), 400, "REQUEST_BODY_INVALID_OR_TOO_LARGE"),
            ("POST", post, {"Content-Length": "8193"}, (), 413, "REQUEST_BODY_INVALID_OR_TOO_LARGE"),
            ("POST", post, {}, (("Content-Length", "2"),), 400, "REQUEST_BODY_INVALID_OR_TOO_LARGE"),
            ("POST", post, {"Transfer-Encoding": "chunked"}, (), 400, "REQUEST_BODY_INVALID_OR_TOO_LARGE"),
        ]
        for method in ("PUT", "DELETE", "OPTIONS"):
            scenarios.append((method, post, {}, (), 405, "METHOD_NOT_ALLOWED"))
        for endpoint in ("/unknown", "/../api/verify", "//api/verify", "/%2e%2e/api/verify", post + "?x=1"):
            scenarios.append(("POST", endpoint, {}, (), 404, "ENDPOINT_NOT_FOUND"))
        for method, route, headers, extra, status, code in scenarios:
            with self.subTest(method=method, route=route, headers=headers, extra=extra):
                actual, result, _ = self.http(server, method, route, headers=headers, extra=extra)
                self.assertEqual((actual, result["code"]), (status, code))
        for raw in (b'{"key":0,"key":1}', b'{"key":NaN}', b'{"key":Infinity}', b'\xff'):
            self.assertEqual(self.http(server, "POST", post, raw=raw)[1]["code"], "INVALID_REQUEST_JSON")
        for endpoint, record in (
            (post, []), (post, {"unknown": True}), ("/api/export-bundle", {"path": "outside"}),
            ("/api/append-decision", {**payload(self.queue), "queue": "outside"}),
            ("/api/append-decision", {**payload(self.queue), "reviewer_code": []}),
            ("/api/append-decision", {}),
        ):
            actual, result, _ = self.http(server, "POST", endpoint, record)
            self.assertEqual((actual, result["code"]), (400, "INVALID_PAYLOAD_SCHEMA"))
        self.assertEqual(tree_files(self.directory), before)
        self.assertEqual(self.http(server, "POST", post,
                                   headers={"Content-Type": "application/json; charset=UTF-8",
                                            "Sec-Fetch-Site": None})[0], 200)

    def test_c3_m2_05_early_post_rejections_drain_without_windows_rst(self):
        server = self.serve()
        before = tree_files(self.directory)
        post = "/api/verify"
        scenarios = (
            ("POST", post, {"Host": "other.invalid"}, b"{}", 403, "INVALID_HOST_HEADER"),
            ("POST", post, {"Origin": None}, b"{}", 403, "INVALID_ORIGIN_HEADER"),
            ("POST", post, {"X-SafeShift-CSRF": "wrong"}, b"{}", 403, "INVALID_CSRF_TOKEN"),
            ("POST", post, {"Content-Type": "text/plain"}, b"{}", 415, "INVALID_CONTENT_TYPE"),
            ("POST", "/../api/verify", {}, b"{}", 404, "ENDPOINT_NOT_FOUND"),
            ("PUT", post, {"Content-Length": "2"}, b"{}", 405, "METHOD_NOT_ALLOWED"),
            ("POST", post, {}, b"x" * 16384, 413, "REQUEST_BODY_INVALID_OR_TOO_LARGE"),
        )
        for attempt in range(1, 26):
            for method, route, headers, raw, status, code in scenarios:
                with self.subTest(attempt=attempt, method=method, route=route, code=code):
                    actual, result, response_headers = self.http(
                        server, method, route, headers=headers, raw=raw)
                    self.assertEqual((actual, result), (status, {
                        "status": "SECURITY_REJECTED", "code": code,
                    }))
                    self.assertEqual(response_headers.get("Connection"), "close")
        self.assertEqual(tree_files(self.directory), before)

    def test_c3_m2_05_safe_dom_data_boundary_and_csp(self):
        # Inert parser sentinels cover tag boundaries and handler attribute spellings.
        marker = "</script><script>marker</script><img onerror=marker><svg onload=marker>&\u2028\u2029"
        server = self.serve()
        for model, token, directive in ((ui.CT3UISession(runtime_mode=ui.OFFLINE).verify(), None, "none"),
                                        (server.session.verify(), server.csrf_token, "self")):
            with self.subTest(mode=model["runtime_mode"]):
                html = render_html({**model, "sentinel": marker}, csrf_token=token)
                self.assertNotIn(marker, html)
                self.assertEqual(bootstrap(html)["model"]["sentinel"], marker)
                for literal in (r"\u003c/script", r"\u0026", r"\u2028", r"\u2029"):
                    self.assertIn(literal, html)
                self.assertEqual(html.count("<script "), 2)
                script = re.search(r'<script id="ct3-ui-app">(.*?)</script>', html, re.S)[1]
                expected = base64.b64encode(sha256(script.encode("utf-8")).digest()).decode()
                csp = unescape(re.search(r'Content-Security-Policy" content="([^"]+)"', html)[1])
                self.assertIn(f"script-src 'sha256-{expected}';", csp)
                self.assertIn(f"connect-src '{directive}';", csp)
                if token:
                    header = self.http(server, endpoint="/")[2]["Content-Security-Policy"]
                    self.assertIn("frame-ancestors 'none';", header)
                    self.assertEqual(header.replace(" frame-ancestors 'none';", ""), csp)
                else:
                    self.assertNotIn("csrf_token", bootstrap(html))
                self.assertNotIn("frame-ancestors", csp)
                self.assertNotIn("chữ ký", html.lower())
                for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write",
                                  "eval(", "Function(", "https://", "http://", "cdn.", "sendBeacon("):
                    self.assertNotIn(forbidden, html)

    def test_c3_m2_06_review_lifecycle_export_and_tail_detection(self):
        server = self.serve()
        endpoint = "/api/append-decision"
        initial = self.http(server)[1]
        for decision in ("DEFER_ADJUDICATION", "ESCALATE_HAZARD_L1"):
            status, result, _ = self.http(server, "POST", endpoint, payload(self.queue, decision))
            self.assertEqual(status, 201, result)
        verified = self.http(server, "POST", "/api/verify")[1]
        self.assertEqual(verified["review_events_n"], 2)
        self.assertEqual(verified["reviewed_cases_n"], 1)
        self.assertEqual(verified["head_receipt_origin"], ui.SIDE_CAR)
        self.assertEqual(verified["trusted_head"]["event_count"], 2)
        self.assertEqual(verified["chain_head_anchoring"], audit.ANCHORED)
        self.assertEqual(verified["cases"][0]["field_status"]["human_reviewer_decisions"], "conflict")
        first, second = verified["review_events"]
        self.assertEqual(second["prev_event_sha256"], first["event_sha256"])
        self.assertEqual({event["evidence_snapshot_sha256"] for event in (first, second)},
                         {initial["cases"][0]["evidence_snapshot_sha256"]})
        status, result, _ = self.http(server, "POST", "/api/export-bundle")
        self.assertEqual(status, 201)
        dest = self.directory / result["bundle"]
        self.assertEqual(set(tree_files(dest)), set(map(Path, ("ui_bundle.html", "report.json",
                                                             "report.md", "verify.json"))))
        snapshot = bootstrap((dest / "ui_bundle.html").read_text("utf-8"))["model"]
        self.assertEqual(snapshot["review_events"], verified["review_events"])
        self.assertFalse(snapshot["allow_write"])
        log = self.directory / "review.jsonl"
        log.write_bytes(log.read_bytes().splitlines(keepends=True)[0])
        self.assert_halt(self.http(server)[1], "LOG_TAIL_DELETED_OR_HEAD_MISMATCH")

    def test_c3_m2_06_failing_append_preserves_existing_files(self):
        log = self.directory / "review.jsonl"
        audit.AppendOnlyReviewLog(log, self.queue).append(payload(self.queue))
        server = self.serve()
        request = "/api/append-decision"
        lock = log.with_name("review.jsonl.lock")
        for scenario, status, expected in (
            ("lock", 409, "LOCK_CONTENTION"), ("payload", 400, "INVALID_REVIEW_PAYLOAD"),
            ("unknown", 400, "UNKNOWN_AUDIT_CASE_ID"), ("log", 409, "LOG_TRUNCATED_OR_CORRUPT"),
        ):
            with self.subTest(scenario=scenario):
                value = payload(self.queue)
                if scenario == "lock":
                    lock.write_bytes(b"held")
                elif scenario == "payload":
                    value["reviewer_decision"] = "INVALID_CHOICE"
                elif scenario == "unknown":
                    value["audit_case_id"] = "0" * 64
                else:
                    log.write_bytes(log.read_bytes()[:-1])
                before = tree_files(self.directory)
                actual, result, _ = self.http(server, "POST", request, value)
                self.assertEqual((actual, result["code"]), (status, expected))
                self.assertEqual(tree_files(self.directory), before)
                if scenario == "lock":
                    lock.unlink()

    def test_c3_m2_06_sidecar_failure_never_retries(self):
        server = self.serve()
        endpoint = "/api/append-decision"
        with patch.object(audit, "write_fresh", side_effect=OSError("sidecar write")) as writer:
            status, result, _ = self.http(server, "POST", endpoint, payload(self.queue))
            self.assertEqual(status, 409)
            self.assertEqual(result, {"status": "INTEGRITY_HALT", "code": ui.PERSISTED_ERROR,
                                      "event_persisted": True, "retry_forbidden": True})
            self.assertEqual(writer.call_count, 1)
        log = self.directory / "review.jsonl"
        before = tree_files(self.directory)
        self.assertEqual(len(audit.read_review_log(log)), 1)
        self.assert_halt(self.http(server)[1], ui.PERSISTED_ERROR)
        self.assertEqual(self.http(server, "POST", endpoint, payload(self.queue))[1], result)
        self.assertEqual(tree_files(self.directory), before)

    def test_c3_m2_07_deterministic_utf8_export_and_privacy(self):
        anchor = self.anchor()
        queue = audit.EvidenceIntegrityGate().load(anchor)
        ids = [row["audit_case_id"].encode() for row in queue["queue_items"]]
        self.assertEqual(len(set(ids)), 188)
        for preset in ui.PRESETS:
            dirs = [self.directory / f"{preset}-{suffix}" for suffix in ("run1", "run2")]
            for target in dirs:
                self.cli("export-bundle", "--preset", preset, "--output-dir", target)
            first, second = map(tree_files, dirs)
            self.assertEqual(first, second)
            for artifact in first.values():
                message = artifact.decode("utf-8", errors="strict")
                self.assertNotRegex(message, r"[\ufffd]|Ã[¡¢©ª³º]|á»[©“±]")
                self.assertFalse(any(case in artifact for case in ids))
        for filename in NEW_FILES:
            with self.subTest(filename=filename):
                contents = (ROOT / filename).read_bytes()
                self.assertFalse(any(case in contents for case in ids))
        forbidden_file = ROOT / "ct3-m2-must-not-exist.html"
        denied = self.cli("export-bundle", "--output", forbidden_file, exit_code=2)
        self.assertEqual(json.loads(denied.stderr)["code"], "OUTPUT_PATH_FORBIDDEN")
        self.assertFalse(forbidden_file.exists())

    def test_c3_m2_08_existing_m1_cli_bytes(self):
        anchor = self.anchor()
        target = self.directory / "m1"
        self.cli("render-report", "--queue", anchor, "--output-dir", target,
                 module="scripts.run_ct3_queue_audit")
        self.cli("verify", "--queue", anchor, "--output", target / "verify.json",
                 module="scripts.run_ct3_queue_audit")
        self.assertEqual({path.name: file_sha(path) for path in target.iterdir()}, M1_OUTPUTS)


if __name__ == "__main__":
    unittest.main()
