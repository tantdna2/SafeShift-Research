"""CT3-M1 CPU evidence audit and synthetic review log.

RoleAccessGate is a single-host application view filter. It provides no user
authentication, OS mandatory access control, or multi-user security boundary.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from types import MappingProxyType

from safeshift.evaluation import ct2_m1
from safeshift.evaluation.qwen_composite import digest
from safeshift.evaluation.triage import HNLO_STATES, STATUSES, SourceIdentity

V1 = "safeshift-ct3-review-queue-v1"
V11 = V1 + ".1"
ANCHOR_FILE_SHA256 = "aa2e72f9d900be90b55b629f2512759a2502df2f27b4d835ab8e2fa14d87e267"
METADATA_ONLY = "AUDIT_READY_METADATA_ONLY"
IMAGE_AUTHORIZED = "IMAGE_AUDIT_AUTHORIZED"
NO_IMAGE = "UNAVAILABLE_NO_IMAGE_RIGHTS"
SYNTHETIC = "SYNTHETIC_ONLY"
EVIDENCE_STATE_FLAGS = ("verified", "model-generated", "unavailable", "conflict")
VALID_ROLES = ("blind_reviewer", "audit_inspector", "post_lock_evaluator")
ACCESS_CONTROL_SCOPE = "LOCAL_APPLICATION_VIEW_FILTER_NOT_IDENTITY_AUTH"
UNANCHORED = "UNANCHORED_INTERNAL_CHAIN_ONLY"
ANCHORED = "EXTERNAL_HEAD_RECEIPT_MATCHED"
TAIL_WARNING = ("An internal hash chain cannot detect whole-event tail deletion. "
                "Compare against a head receipt held independently of the review log.")
REASONS = ("PURCHASED_ABSTENTION", "PURCHASED_HAZARD", "HNLO_ACQUISITION", "HASH_FILL")
QUEUE_HNLO_STATES = (
    "USED_FOR_ACQUISITION_WITHIN_SERIES", "USED_FOR_TIEBREAK_WITHIN_SERIES",
    "MISSING_OR_INELIGIBLE", "NOT_USED_BY_POLICY",
)
_UPSTREAM_HNLO_STATE = MappingProxyType(dict(zip(
    QUEUE_HNLO_STATES, (HNLO_STATES[0], HNLO_STATES[0], HNLO_STATES[1], None),
)))
_MODELS = ("qwen3", ct2_m1.IVL, ct2_m1.MINI)
_LABELS = (*ct2_m1.HAZARD_LEVELS, ct2_m1.NORMAL)
_BINDINGS = ("export_sha256", "cohort_sha256", "ledger_sha256", "queue_sha256")
_ORIGINAL = ("status", "label", "model_id", "revision", "config_sha256", "run_id",
             "attempt_id", "series_id", "artifact_sha256", "original_strict_c1_label")
_DERIVED = ("derivation_id", "decision_ref", "source_seal_sha256", "derived_label")
_PAYLOAD = frozenset({"audit_case_id", "reviewer_code", "timestamp_utc",
                      "policy_or_rubric_version", "evidence_snapshot_sha256",
                      "reviewer_decision", "reason_code"})
_PRIVATE = frozenset({"true_level", "ground_truth", "gt_label", "sample_id", "raw_sample_id",
                      "filename", "image_path", "path", "raw_text", "rationale", "polygon",
                      "op_case_key"})
_IMAGE = re.compile(r"\.(?:jpe?g|png|gif|webp|bmp|tiff?)(?:$|[^\w])", re.I)
_HEX = re.compile(r"[0-9a-f]{64}")
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")


class AuditError(ValueError):
    """Stable error code without echoing user data or local paths."""

    def __init__(self, code, *, status="INTEGRITY_HALT"):
        super().__init__(code)
        self.code = code
        self.status = status


def _require(condition, code):
    if not condition:
        raise AuditError(code)


def _hex(value):
    return isinstance(value, str) and _HEX.fullmatch(value) is not None


def _count(value):
    return type(value) is int and value >= 0


def _unsigned(record, key):
    return {name: value for name, value in record.items() if name != key}


@dataclass(frozen=True)
class QueueSeal:
    export_sha256: str
    cohort_sha256: str
    ledger_sha256: str
    queue_sha256: str
    provenance_sha256: str
    products_sha256: str
    result_status: str = SYNTHETIC
    upstream_result_status: str = SYNTHETIC
    readiness_state: str = METADATA_ONLY
    audit_id_custody: str = "INTERNAL_CUSTODY_ONLY"


# Each registry key binds the exact file bytes. export_sha256 binds canonical JSON.
_PINNED_QUEUE_SEALS = MappingProxyType({
    ANCHOR_FILE_SHA256: QueueSeal(
        "3c0379635619cb9c7bee551c1c6d48d8bf7b35d69bf1567f6560ca3061637175",
        "b778ad38b120528c69d1210d092fbb3486a7cbab2b5f33074ca0c282e723335a",
        "d614774e6d9dbce79ef07ab6d60c039835e11f1d47bc62fae4fab8b3c4fa7599",
        "c11b992fe0099f6be84ed549cffe3b6dca8688a3510b9a67506b3624b921a397",
        "004453da0237e0b911bd12bc3a32e44a354de6dca9bb6d0d74ec8ce89efbbcee",
        "b993fb77f8eb10989f12428078b10488c269987712deaf6c19d59deb36cd7210",
        "EXPLORATORY_EXPOSED_TRAIN", "PROVISIONAL_PRE_FINAL_ADMISSION",
    ),
    # Exact bytes of the three deterministic fixtures in tests/test_ct3_m1.py.
    "546edbd804d09fbaf4e6732dd9e7c5ed0f2d9b067088103309d01480e6950dbf": QueueSeal(
        "1f2d0b9606723386c01b238ac26858f0d44d03265e017c43d4a4deeed47bef97",
        "41cb525adafc8e711e021b766bf07290187efee01d76beb58adb5826d275b1eb",
        "ce13688a66d83b9a99745f6d5851a1f68f79b2d30884138bd356de03d75218fc",
        "b3c2007946a007d9506383beb3e99fe3b0641d0cc76f21f8f810804999d3056b",
        "08eca366bacc83ce229bc311e319127bc4076e7cc86c94d27bf9692e837f3dfe",
        "c669f3768c5dc14e5e92dffec478816e9555d2d0f857e9bfc45f15e9a95d1204",
    ),
    "b58ea954338b4ed3634998e576491599cf9baebde917cbb5328a448dac58259e": QueueSeal(
        "f4e47dcf9aa73102fdc630cf60b329072244a2bf288d738c5e654e2de56b9700",
        "1633164db57b44b1f103e14b0689818464584331dc74a5799426eeb722492ccc",
        "ca4d035e224fe31709c82f2425e96b2f2982f62f473d844ef1e59cdf2d4fef67",
        "d8b7381a76953c1565f29de6e4b7605d609fd17cbee47eebfae055c2691fd965",
        "08eca366bacc83ce229bc311e319127bc4076e7cc86c94d27bf9692e837f3dfe",
        "c669f3768c5dc14e5e92dffec478816e9555d2d0f857e9bfc45f15e9a95d1204",
        audit_id_custody="OP_CASE_KEY_DERIVED",
    ),
    "4ba90fe26b0c59141fc59881453735e76b4309309078950c28a74082d8552041": QueueSeal(
        "1f8d8b8029a80925c79693e39f382a0e093ba6f2b3e0e85639f42ceb7f8601d2",
        "65b3bfb2dcca9923a04d508ca1d77362e072bafcb26a1dbad12443a681a99d94",
        "f31bd83a6786419d60a22357fbdb6b961c1e45a5ac29b723be9097ffd3e34402",
        "36a9cf1f3b77d8fa29582d4beda74d4b7830339126fb43de3ed138c8290b73f3",
        "08eca366bacc83ce229bc311e319127bc4076e7cc86c94d27bf9692e837f3dfe",
        "c669f3768c5dc14e5e92dffec478816e9555d2d0f857e9bfc45f15e9a95d1204",
    ),
})
_CANONICAL_SEALS = MappingProxyType({
    seal.export_sha256: (file_sha, seal) for file_sha, seal in _PINNED_QUEUE_SEALS.items()
})


def canonical_bytes(value):
    """Use the JSON representation of qwen_composite.digest."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _unique_object(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate JSON key")
    return record


def _reject_constant(_value):
    raise ValueError("non-finite JSON constant")


def _parse(raw, code):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                          parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise AuditError(code) from None


def _metadata_bytes(path, suffix):
    path = Path(path)
    target = path.resolve()
    _require(path.suffix.casefold() == target.suffix.casefold() == suffix
             and target.is_file(), "METADATA_INPUT_REQUIRED")
    return target.read_bytes()


def read_json(path, code="INVALID_JSON_INPUT"):
    return _parse(_metadata_bytes(path, ".json"), code)


def build_ct3_v11_export(
    *ct2_args, base_export=None, result_status=SYNTHETIC, upstream_result_status=SYNTHETIC,
    readiness_state=METADATA_ONLY, hnlo_by_case=None, lineage_by_case=None, op_case_keys=None,
    **ct2_kwargs,
):
    """Extend a CT2 export or a v1 projection. Trust still requires a source pin.

    Optional mappings are keyed by v1 audit ID. Custodian keys are hashed
    in a separate namespace and omitted from the returned projection.
    """
    _require(readiness_state == METADATA_ONLY, "IMAGE_AUDIT_FORBIDDEN_IN_CT3_M1")
    if base_export is None:
        base_export = ct2_m1.ct3_export(*ct2_args, **ct2_kwargs)
    else:
        _require(not ct2_args and not ct2_kwargs, "INVALID_CASE_PROJECTION")
    _require(base_export.get("schema") == V1 and "readiness_state" not in base_export,
             "INVALID_QUEUE_SCHEMA")
    projection = deepcopy(base_export)
    ids = {row["audit_case_id"] for row in projection["queue_items"]}
    hnlo_by_case, lineage_by_case, op_case_keys = (
        mapping if mapping is not None else {}
        for mapping in (hnlo_by_case, lineage_by_case, op_case_keys)
    )
    _require(all(mapping.keys() <= ids for mapping in (hnlo_by_case, lineage_by_case, op_case_keys)),
             "INVALID_CASE_PROJECTION")
    _require(not op_case_keys or op_case_keys.keys() == ids, "INCOMPLETE_OP_CASE_KEYS")
    _require(all(isinstance(key, str) and re.fullmatch(r"[0-9a-f]{32,64}", key)
                 for key in op_case_keys.values()), "INVALID_OP_CASE_KEYS")
    _require(len(set(op_case_keys.values())) == len(op_case_keys), "DUPLICATE_OP_CASE_KEY")
    projection.update(schema=V11, result_status=result_status,
                      upstream_result_status=upstream_result_status, readiness_state=readiness_state,
                      hnlo_cross_series_pooled=False,
                      audit_id_custody="OP_CASE_KEY_DERIVED" if op_case_keys else "INTERNAL_CUSTODY_ONLY")
    for row in projection["queue_items"]:
        case_id = row["audit_case_id"]
        row["hnlo_state"] = hnlo_by_case.get(case_id, row["hnlo_state"])
        _require(row["hnlo_state"] in QUEUE_HNLO_STATES, "INVALID_HNLO_STATE")
        if case_id in lineage_by_case:
            row["case_lineage"] = deepcopy(lineage_by_case[case_id])
        if op_case_keys:
            row["audit_case_id"] = digest(["ct3-v1.1-op-case", projection["cohort_sha256"],
                                           op_case_keys[case_id]])
    projection["export_sha256"] = digest(_unsigned(projection, "export_sha256"))
    return projection


def _check_private(value, *, products=False):
    if isinstance(value, dict):
        for key, child in value.items():
            _require(isinstance(key, str) and key.casefold() not in _PRIVATE
                     and not _IMAGE.search(key), "PRIVATE_EVIDENCE_FIELD")
            # CT2's product records include pinned archive references. The
            # public projection omits them and retains only product metadata.
            if products and key == "archive":
                _require(isinstance(child, str) and re.fullmatch(
                    r"custody/[0-9]+/[A-Za-z0-9_.-]+\.zip", child), "PRIVATE_EVIDENCE_FIELD")
            else:
                _check_private(child, products=products or key == "products")
    elif isinstance(value, list):
        for child in value:
            _check_private(child, products=products)
    elif isinstance(value, str):
        _require(not _IMAGE.search(value) and "\\" not in value and ":" not in value
                 and ("/" not in value or re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", value)),
                 "PRIVATE_EVIDENCE_FIELD")


def _budget(export):
    calls, work = export["model_calls"], export["workload"]
    m_cap, m_used = calls["cap"], calls["total_used"]
    k_cap, k_used = work["review_cap"], work["unique_reviews_n"]
    mandatory, selected = work["mandatory_n"], work["mandatory_selected_n"]
    backlog, unused = work["mandatory_backlog_n"], work["unused_review_slots_n"]
    capacity = "OVERLOAD" if mandatory > k_cap else "WITHIN_CAPACITY"
    _require(all(_count(n) for n in (m_cap, m_used, k_cap, k_used, mandatory, selected,
                                     backlog, unused, *(calls[key] for key in _MODELS)))
             and sum(calls[key] for key in _MODELS) == m_used <= m_cap
             and k_used == len(export["queue_items"]) <= k_cap
             and unused == k_cap - k_used and work["capacity_status"] == capacity
             and selected == min(mandatory, k_used) and backlog == mandatory - selected,
             "INCONSISTENT_BUDGET")
    return {"M_cap": m_cap, "M_used": m_used, "K_cap": k_cap, "K_used": k_used,
            "capacity_status": capacity, "mandatory_backlog_n": backlog}


def _original_lineage(lineage):
    original = dict(lineage.get("original_execution", {}))
    for key in ("run_id", "attempt_id", "series_id"):
        if key in lineage:
            _require(key not in original or original[key] == lineage[key], "INVALID_CASE_LINEAGE")
            original[key] = lineage[key]
    return original


def _check_case(row, rank, schema):
    _require(type(row["rank"]) is int and row["rank"] == rank and _hex(row["audit_case_id"]),
             "INVALID_QUEUE_RANK_OR_ID")
    _require(row["reason"] in REASONS and row["visual_evidence_status"] == NO_IMAGE,
             "INVALID_CASE_METADATA")
    states = ("NOT_USED_BY_POLICY",) if schema == V1 else QUEUE_HNLO_STATES
    _require(row["hnlo_state"] in states, "INVALID_HNLO_STATE")
    _require(set(row["focal"]) == {"label", "source_kind"}
             and row["focal"]["label"] in (*_LABELS, *STATUSES[1:], None)
             and set(row["peers"]) == {ct2_m1.IVL, ct2_m1.MINI}, "INVALID_CASE_METADATA")
    for peer in row["peers"].values():
        state, label, phase = (peer[key] for key in ("state", "label", "phase"))
        labels = {"PEER_NORMAL": (ct2_m1.NORMAL,), "PEER_HAZARD": ct2_m1.HAZARD_LEVELS}
        phases = (None,) if state == ct2_m1.UNQUERIED else ("STAGE1", "STAGE2")
        valid = state in labels or state in (ct2_m1.MANDATORY | {ct2_m1.UNQUERIED})
        _require(set(peer) == {"state", "label", "phase"} and valid
                 and label in labels.get(state, (None,)) and phase in phases,
                 "INVALID_PEER_OBSERVATION")
    if "case_lineage" in row:
        lineage = row["case_lineage"]
        _require(schema == V11 and set(lineage) <= {
            "original_execution", "cpu_derived", "run_id", "attempt_id", "series_id",
        }, "INVALID_CASE_LINEAGE")
        original = _original_lineage(lineage)
        derived = lineage.get("cpu_derived", {})
        _require(set(original) <= set(_ORIGINAL) and set(derived) <= set(_DERIVED)
                 and original.get("status") in (*STATUSES, None)
                 and original.get("label") in (*_LABELS, *STATUSES[1:], None)
                 and original.get("original_strict_c1_label") in (*_LABELS, "INVALID", None)
                 and derived.get("derived_label") in (*_LABELS, "INVALID", None), "INVALID_CASE_LINEAGE")
        for checksum in (original.get("config_sha256"), original.get("artifact_sha256"),
                         derived.get("source_seal_sha256")):
            _require(checksum is None or _hex(checksum), "INVALID_CASE_LINEAGE")


class EvidenceIntegrityGate:
    """Verify the code-pinned source before deriving any display material."""

    def __init__(self, seal_registry=None):
        self._allowed = frozenset(_PINNED_QUEUE_SEALS)
        if seal_registry is not None:
            _require(isinstance(seal_registry, dict) and all(
                key in _PINNED_QUEUE_SEALS and value == asdict(_PINNED_QUEUE_SEALS[key])
                for key, value in seal_registry.items()), "UNTRUSTED_OR_UNPINNED_SEAL")
            self._allowed = frozenset(seal_registry)

    def load(self, path):
        raw = _metadata_bytes(path, ".json")
        export = _parse(raw, "INVALID_QUEUE_JSON")
        self.verify(export, file_sha256=sha256(raw).hexdigest())
        return export

    def verify(self, export, *, file_sha256=None):
        """Validate without mutating the sealed JSON object."""
        try:
            return self._verify(export, file_sha256)
        except AuditError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
            raise AuditError("INVALID_QUEUE_SCHEMA") from None

    def _verify(self, export, file_sha256):
        _require(isinstance(export, dict) and export.get("schema") in (V1, V11),
                 "INVALID_QUEUE_SCHEMA")
        _require(export.get("readiness_state") != IMAGE_AUTHORIZED, "IMAGE_AUDIT_FORBIDDEN_IN_CT3_M1")
        signature = export["export_sha256"]
        _require(_hex(signature) and signature == digest(_unsigned(export, "export_sha256")),
                 "EXPORT_SHA256_MISMATCH")
        pinned_file, seal = _CANONICAL_SEALS.get(signature, (None, None))
        _require(pinned_file in self._allowed and (file_sha256 is None or file_sha256 == pinned_file),
                 "UNTRUSTED_OR_UNPINNED_SEAL")
        for key in _BINDINGS:
            _require(_hex(export[key]) and export[key] == getattr(seal, key),
                     "UNTRUSTED_OR_UNPINNED_SEAL")
        provenance = export["provenance"]
        _require(digest(provenance) == seal.provenance_sha256
                 and digest(provenance["products"]) == seal.products_sha256, "UNTRUSTED_OR_UNPINNED_SEAL")
        if export["schema"] == V11:
            _require(all(export[key] == getattr(seal, key) for key in (
                "result_status", "upstream_result_status", "readiness_state"))
                and export.get("audit_id_custody", seal.audit_id_custody) == seal.audit_id_custody
                and export["hnlo_cross_series_pooled"] is False, "INVALID_V11_METADATA")
        _check_private(export)
        rows = export["queue_items"]
        _require(isinstance(rows, list), "INVALID_QUEUE_SCHEMA")
        budget = _budget(export)
        for rank, row in enumerate(rows, 1):
            _check_case(row, rank, export["schema"])
        _require(len({row["audit_case_id"] for row in rows}) == len(rows), "DUPLICATE_AUDIT_CASE_ID")
        _require(sum(row["reason"] == "PURCHASED_ABSTENTION" for row in rows)
                 == export["workload"]["mandatory_selected_n"], "INCONSISTENT_BUDGET")
        return seal, budget



@dataclass(frozen=True)
class CaseAuditView:
    audit_case_id: str
    rank: int
    reason: str
    readiness_state: str
    visual_evidence_status: str
    hnlo_state: str
    budget: dict
    original_execution: dict
    cpu_derived: dict
    human_reviewer_decisions: tuple
    evidence_snapshot_sha256: str
    field_status: dict


def _snapshots(export, seal, budget):
    snapshots = {}
    for row in export["queue_items"]:
        lineage = row.get("case_lineage", {})
        original = _original_lineage(lineage)
        derived = lineage.get("cpu_derived", {})
        snapshots[row["audit_case_id"]] = {
            **{key: export[key] for key in _BINDINGS},
            **{key: row[key] for key in ("audit_case_id", "rank", "reason",
                                         "visual_evidence_status", "hnlo_state")},
            "readiness_state": seal.readiness_state,
            "budget": budget,
            "original_execution": {key: original.get(key) for key in _ORIGINAL},
            "cpu_derived": {**{key: derived.get(key) for key in _DERIVED},
                            "focal": row["focal"], "peers": row["peers"]},
        }
    return snapshots


def _digests(snapshots):
    return {case_id: digest(snapshot) for case_id, snapshot in snapshots.items()}


def _mark(value, flag="verified"):
    return "unavailable" if value is None else flag


def _flags(case, events):
    names = ("audit_case_id", "rank", "reason", "readiness_state", "evidence_snapshot_sha256")
    flags = {name: "verified" for name in names}
    flags["visual_evidence_status"] = "unavailable"
    hnlo = _UPSTREAM_HNLO_STATE[case["hnlo_state"]]
    flags["hnlo_state"] = "model-generated" if hnlo == "VALID" else "unavailable"
    flags["budget"] = dict.fromkeys(case["budget"], "verified")
    original, derived = case["original_execution"], case["cpu_derived"]
    flags["original_execution"] = {
        key: _mark(value, "model-generated" if key in {"label", "original_strict_c1_label"}
                   else "verified") for key, value in original.items()
    }
    flags["cpu_derived"] = {
        key: _mark(derived[key], "model-generated" if key == "derived_label" else "verified")
        for key in _DERIVED
    }
    original_label_key = "original_strict_c1_label" if original["original_strict_c1_label"] else "label"
    original_label, derived_label = original[original_label_key], derived["derived_label"]
    lineage_conflict = None not in (original_label, derived_label) and original_label != derived_label
    focal = derived["focal"]
    peer_flags = {}
    peer_conflict = False
    for name, peer in derived["peers"].items():
        state = peer["state"]
        conflict = focal["label"] == ct2_m1.NORMAL and state == "PEER_HAZARD"
        unavailable = state in {ct2_m1.UNQUERIED, "PURCHASED_OUTPUT_MISSING"}
        peer_flags[name] = {
            "state": "conflict" if conflict else "unavailable" if unavailable else "verified",
            "label": _mark(peer["label"], "conflict" if conflict else "model-generated"),
            "phase": _mark(peer["phase"]),
        }
        peer_conflict |= conflict
    flags["cpu_derived"]["peers"] = peer_flags
    flags["cpu_derived"]["focal"] = {
        "label": _mark(focal["label"], "conflict" if peer_conflict else "model-generated"),
        "source_kind": _mark(focal["source_kind"]),
    }
    if lineage_conflict:
        flags["cpu_derived"]["derived_label"] = "conflict"
        flags["original_execution"][original_label_key] = "conflict"
    decision_conflict = len({event["reviewer_decision"] for event in events}) > 1
    flags["human_reviewer_decisions"] = (
        "conflict" if decision_conflict else "verified" if events else "unavailable"
    )
    flags["review_event_fields"] = [
        {key: ("conflict" if key == "reviewer_decision" and decision_conflict else "verified")
         for key in event} for event in events
    ]
    flags["case"] = "conflict" if lineage_conflict or peer_conflict or decision_conflict else "verified"
    return flags


@dataclass(frozen=True)
class TrustedLogHead:
    queue_export_sha256: str
    event_count: int
    head_event_sha256: str | None
    receipt_sha256: str

    @classmethod
    def _create(cls, export, events):
        fields = {"queue_export_sha256": export["export_sha256"], "event_count": len(events),
                  "head_event_sha256": events[-1]["event_sha256"] if events else None}
        return cls(**fields, receipt_sha256=digest(fields))


def _check_payload(payload):
    _require(set(payload) == _PAYLOAD, "INVALID_REVIEW_PAYLOAD")
    for key in ("reviewer_code", "policy_or_rubric_version", "reason_code"):
        value = payload[key]
        _require(isinstance(value, str) and _TOKEN.fullmatch(value) and not _IMAGE.search(value),
                 "INVALID_REVIEW_PAYLOAD")
    timestamp = payload["timestamp_utc"]
    try:
        _require(isinstance(timestamp, str) and "T" in timestamp
                 and datetime.fromisoformat(timestamp).utcoffset() == timedelta(0),
                 "INVALID_REVIEW_PAYLOAD")
    except ValueError:
        raise AuditError("INVALID_REVIEW_PAYLOAD") from None


def _verify_head(receipt, events, export):
    code = "LOG_TAIL_DELETED_OR_HEAD_MISMATCH"
    if isinstance(receipt, TrustedLogHead):
        receipt = asdict(receipt)
    try:
        _require(isinstance(receipt, dict) and set(receipt) == set(TrustedLogHead.__annotations__)
                 and digest(_unsigned(receipt, "receipt_sha256")) == receipt["receipt_sha256"], code)
        current_head = events[-1]["event_sha256"] if events else None
        _require(_count(receipt["event_count"]) and receipt["event_count"] == len(events)
                 and receipt["queue_export_sha256"] == export["export_sha256"]
                 and receipt["head_event_sha256"] == current_head, code)
    except (KeyError, TypeError, ValueError):
        raise AuditError(code) from None


def _replay(events, export, digests, trusted_head):
    if trusted_head is not None:
        _verify_head(trusted_head, events, export)
    verified_prefix = ()
    for sequence, entry in enumerate(events, 1):
        _require(isinstance(entry, dict) and type(entry.get("sequence")) is int
                 and entry["sequence"] == sequence, "LOG_TRUNCATED_OR_CORRUPT")
        payload = {key: value for key, value in entry.items() if key in _PAYLOAD}
        try:
            _check_payload(payload)
            recreated = ct2_m1.append_review_event(export, verified_prefix, payload)
        except (TypeError, ValueError):
            raise AuditError("CHAIN_TAMPERED") from None
        _require(entry.get("event_sha256") == recreated["event_sha256"], "LOG_TRUNCATED_OR_CORRUPT")
        _require(entry == recreated, "CHAIN_TAMPERED")
        _require(payload["evidence_snapshot_sha256"] == digests.get(payload["audit_case_id"]),
                 "EVIDENCE_SNAPSHOT_MISMATCH")
        verified_prefix += (recreated,)
    return verified_prefix


def verify_review_event_chain(events, queue_export, *, trusted_head=None):
    """Replay a sealed chain without I/O or mutation and return the verified prefix.

    Whole-event tail deletion requires an independently held head receipt.
    """
    seal, budget = EvidenceIntegrityGate().verify(queue_export)
    return _replay(tuple(events), queue_export, _digests(_snapshots(queue_export, seal, budget)),
                   trusted_head)


def read_review_log(path):
    raw = _metadata_bytes(path, ".jsonl")
    _require(not raw or raw.endswith(b"\n"), "LOG_TRUNCATED_OR_CORRUPT")
    return tuple(_parse(line, "LOG_TRUNCATED_OR_CORRUPT") for line in raw.split(b"\n")[:-1])



def output_path(path):
    """Confine fresh outputs to this session's local data/processed tree."""
    path = Path(path).absolute()
    base = Path.cwd()
    folder = base / "data" / "processed"
    _require(path.is_relative_to(folder) and path != folder
             and not path.drive.startswith("\\\\")
             and all(part not in (".", "..") and ":" not in part
                     and not part.endswith((".", " ")) and not Path(part).is_reserved()
                     for part in path.relative_to(base).parts), "OUTPUT_PATH_FORBIDDEN")
    # Refuse links and Windows junctions even if their target stays inside.
    for component in (*reversed(path.parents), path):
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue
        _require(not component.is_symlink() and
                 not getattr(info, "st_file_attributes", 0) & 0x400, "OUTPUT_PATH_FORBIDDEN")
    _require(path.resolve() == path, "OUTPUT_PATH_FORBIDDEN")
    return path


def write_fresh(path, contents):
    path = output_path(path)
    try:
        with path.open("xb") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        raise AuditError("OUTPUT_ALREADY_EXISTS") from None


class AppendOnlyReviewLog:
    """Serialize synthetic decisions and preserve every existing JSONL byte."""

    def __init__(self, path, queue_export):
        seal, budget = EvidenceIntegrityGate().verify(queue_export)
        _require(seal.result_status == SYNTHETIC and
                 seal != _PINNED_QUEUE_SEALS[ANCHOR_FILE_SHA256],
                 "REAL_DATA_REVIEW_LOG_FORBIDDEN_IN_CT3_M1")
        self._export = deepcopy(queue_export)
        self._digests = _digests(_snapshots(self._export, seal, budget))
        self.path = output_path(path)
        _require(self.path.suffix.casefold() == ".jsonl", "OUTPUT_PATH_FORBIDDEN")
        self.lock_path = self.path.with_name(self.path.name + ".lock")

    def append(self, payload, *, trusted_head=None, head_receipt_out=None):
        output_path(self.path)
        receipt = output_path(head_receipt_out) if head_receipt_out is not None else None
        _require(receipt not in (self.path, self.lock_path), "OUTPUT_ALREADY_EXISTS")
        _require(receipt is None or receipt.suffix.casefold() == ".json", "OUTPUT_PATH_FORBIDDEN")
        try:
            lock = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise AuditError("LOCK_CONTENTION") from None
        try:
            return self._append_locked(payload, trusted_head, receipt)
        finally:
            os.close(lock)
            self.lock_path.unlink()

    def _append_locked(self, payload, trusted_head, receipt_path):
        if receipt_path is not None:
            _require(not receipt_path.exists() and not receipt_path.is_symlink(), "OUTPUT_ALREADY_EXISTS")
            _require(receipt_path.parent.is_dir(), "OUTPUT_PATH_FORBIDDEN")
        _require(output_path(self.path) == self.path and not self.path.is_symlink(),
                 "OUTPUT_PATH_FORBIDDEN")
        exists = self.path.exists()
        if exists:
            _require(self.path.is_file() and self.path.stat().st_nlink == 1, "OUTPUT_PATH_FORBIDDEN")
        events = read_review_log(self.path) if exists else ()
        verified = _replay(events, self._export, self._digests, trusted_head)
        _require(isinstance(payload, dict) and "evidence_snapshot_sha256" not in payload,
                 "INVALID_REVIEW_PAYLOAD")
        case_id = payload.get("audit_case_id")
        _require(_hex(case_id) and case_id in self._digests, "UNKNOWN_AUDIT_CASE_ID")
        fields = {**payload, "evidence_snapshot_sha256": self._digests[case_id]}
        _check_payload(fields)
        try:
            event = ct2_m1.append_review_event(self._export, verified, fields)
        except (TypeError, ValueError):
            raise AuditError("INVALID_REVIEW_PAYLOAD") from None
        with self.path.open("ab" if exists else "xb") as stream:
            stream.write(canonical_bytes(event) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        if receipt_path is not None:
            head = TrustedLogHead._create(self._export, (*verified, event))
            try:
                write_fresh(receipt_path, canonical_bytes(asdict(head)) + b"\n")
            except (OSError, AuditError):
                raise AuditError("REVIEW_APPENDED_HEAD_RECEIPT_WRITE_FAILED") from None
        return event


@dataclass(frozen=True)
class AccessGrant:
    role: str
    cohort_sha256: str
    scope: str
    grant_sha256: str


_PINNED_ACCESS_GRANTS = MappingProxyType({
    "e41a5ac52a708786456235747ea7d0cc5a3d0a478436c0fe9b6344b67f03cce7": AccessGrant(
        "audit_inspector", "1633164db57b44b1f103e14b0689818464584331dc74a5799426eeb722492ccc",
        "SYNTHETIC_TRACE_SUMMARY", "e41a5ac52a708786456235747ea7d0cc5a3d0a478436c0fe9b6344b67f03cce7",
    ),
    "0af773c2cb1d2fd9faff7262ba31748487034bc0210438474cf75bcc3b3a480f": AccessGrant(
        "post_lock_evaluator", "1633164db57b44b1f103e14b0689818464584331dc74a5799426eeb722492ccc",
        "POST_LOCK_READINESS_SUMMARY", "0af773c2cb1d2fd9faff7262ba31748487034bc0210438474cf75bcc3b3a480f",
    ),
})


class RoleAccessGate:
    """Local scope and view filter without identity authentication or OS isolation."""

    def authorize(self, role, queue_export, *, grant=None, events=(), trusted_head=None,
                  readiness_state=METADATA_ONLY):
        seal, budget = EvidenceIntegrityGate().verify(queue_export)
        if readiness_state != METADATA_ONLY:
            raise AuditError("IMAGE_AUDIT_FORBIDDEN_IN_CT3_M1", status="ACCESS_DENIED")
        if role not in VALID_ROLES:
            raise AuditError("UNKNOWN_AUDIT_ROLE", status="ACCESS_DENIED")
        scope = {"audit_inspector": "SYNTHETIC_TRACE_SUMMARY",
                 "post_lock_evaluator": "POST_LOCK_READINESS_SUMMARY"}.get(role)
        if scope is None and grant is None:
            return
        record = asdict(grant) if isinstance(grant, AccessGrant) else grant
        try:
            acceptable = (scope is not None and isinstance(record, dict)
                          and set(record) == set(AccessGrant.__annotations__)
                          and digest(_unsigned(record, "grant_sha256")) == record["grant_sha256"]
                          and record == asdict(_PINNED_ACCESS_GRANTS[record["grant_sha256"]])
                          and record["role"] == role and record["scope"] == scope
                          and record["cohort_sha256"] == queue_export["cohort_sha256"]
                          and seal.result_status == SYNTHETIC)
        except (TypeError, ValueError, KeyError):
            acceptable = False
        if not acceptable:
            raise AuditError("UNTRUSTED_OR_UNPINNED_SEAL", status="ACCESS_DENIED")
        if role == "post_lock_evaluator":
            if trusted_head is None:
                raise AuditError("TRUSTED_HEAD_REQUIRED", status="ACCESS_DENIED")
            _replay(tuple(events), queue_export, _digests(_snapshots(queue_export, seal, budget)),
                    trusted_head)



def _public_provenance(export, seal):
    fields = ("model_id", "revision", "config_sha256", "artifact_sha256")
    products = {
        model: {series: {key: identity[key] for key in fields if key in identity}
                for series, identity in records.items()}
        for model, records in export["provenance"]["products"].items()
    }
    return {"products": products, "products_sha256": seal.products_sha256,
            "field_status": {"products": "verified", "products_sha256": "verified"}}


def audit_report(queue_export, *, events=None, trusted_head=None, role="blind_reviewer",
                 grant=None, case_id=None, filter_by=None, include_cases=True):
    """Validate before building views. A supplied review log may be empty."""
    seal, budget = EvidenceIntegrityGate().verify(queue_export)
    snapshots = _snapshots(queue_export, seal, budget)
    digests = _digests(snapshots)
    _require(trusted_head is None or events is not None, "TRUSTED_HEAD_REQUIRES_REVIEW_LOG")
    verified = _replay(tuple(events) if events is not None else (), queue_export, digests, trusted_head)
    RoleAccessGate().authorize(role, queue_export, grant=grant, events=verified, trusted_head=trusted_head)
    if case_id is not None:
        _require(_hex(case_id) and case_id in snapshots, "UNKNOWN_AUDIT_CASE_ID")
    _require(filter_by in (None, "reason", "conflict", "overload", *REASONS), "INVALID_CASE_FILTER")
    history = {key: [] for key in snapshots}
    for event in verified:
        history[event["audit_case_id"]].append(event)
    cases, reason_counts, case_flags = [], Counter(), Counter()
    for key, snapshot in snapshots.items():
        fields = {name: value for name, value in snapshot.items() if name not in _BINDINGS}
        fields["evidence_snapshot_sha256"] = digests[key]
        decisions = tuple(history[key])
        flags = _flags(fields, decisions)
        reason_counts[fields["reason"]] += 1
        case_flags[flags["case"]] += 1
        if (include_cases and (case_id is None or key == case_id)
                and (filter_by != "conflict" or flags["case"] == "conflict")
                and (filter_by != "overload" or budget["capacity_status"] == "OVERLOAD")
                and (filter_by not in REASONS or fields["reason"] == filter_by)):
            cases.append(asdict(CaseAuditView(**fields, human_reviewer_decisions=decisions,
                                             field_status=flags)))
    anchoring = "NO_REVIEW_LOG"
    if events is not None:
        anchoring = ANCHORED if trusted_head is not None else UNANCHORED
    report = {
        "status": "VERIFIED", "schema": queue_export["schema"], "policy": queue_export["policy"],
        **{key: queue_export[key] for key in _BINDINGS},
        "result_status": seal.result_status, "upstream_result_status": seal.upstream_result_status,
        "readiness_state": seal.readiness_state, "audit_id_custody": seal.audit_id_custody,
        "hnlo_cross_series_pooled": False, "visual_evidence_status": NO_IMAGE,
        "provenance": _public_provenance(queue_export, seal), "budget": budget,
        "verified_cases_n": len(snapshots), "reason_counts": dict(reason_counts),
        "case_evidence_state_counts": dict(case_flags), "review_events_n": len(verified),
        "chain_head_anchoring": anchoring, "warnings": [TAIL_WARNING] if anchoring == UNANCHORED else [],
        "role": role, "access_control_scope": ACCESS_CONTROL_SCOPE,
    }
    if include_cases:
        report["cases"] = cases
    if role == "audit_inspector":
        report["synthetic_trace_summary"] = {
            "cases_with_original_execution_n": sum(
                row["original_execution"]["status"] is not None for row in snapshots.values()),
            "cases_with_derivation_n": sum(
                row["cpu_derived"]["derivation_id"] is not None for row in snapshots.values()),
        }
    if role == "post_lock_evaluator":
        report["post_lock_readiness_summary"] = {
            "queue_seal_verified": True, "log_head_verified": True,
            "head_event_sha256": verified[-1]["event_sha256"] if verified else None,
            "L1_L3_receipts": "unavailable", "readiness_state": METADATA_ONLY,
        }
    return report



def execution_lineage(identity: SourceIdentity, *, status, label, artifact_sha256,
                      original_strict_c1_label=None):
    """Project explicit synthetic execution lineage from one source identity.

    The configuration identifier must be the SHA-256 of the configuration.
    """
    _require(_hex(identity.configuration_id) and _hex(artifact_sha256), "INVALID_CASE_LINEAGE")
    return {
        "model_id": identity.model_id, "revision": identity.model_revision,
        "config_sha256": identity.configuration_id, "artifact_sha256": artifact_sha256,
        "run_id": identity.run_id, "attempt_id": identity.attempt_id, "series_id": identity.series_id,
        "status": status, "label": label, "original_strict_c1_label": original_strict_c1_label,
    }
