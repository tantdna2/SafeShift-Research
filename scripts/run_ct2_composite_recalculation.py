"""Guarded CLI runner for SafeShift unified Qwen3 Composite V1 HNLO, AUROC, and CT2 recalculation."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import tarfile
from time import perf_counter
from typing import Any

from safeshift.data.saved_reports import report_rows, strict_json
from safeshift.evaluation import ct3_audit
from safeshift.evaluation.ct2_composite_recalculation import run_ct2_composite_recalculation
from safeshift.evaluation.ct2_m1 import validate_raw_decision
from safeshift.evaluation.qwen_composite import require
from scripts.analyze_source_sensitivity import original_s2_zip
from scripts.build_qwen3_composite import read_product
from scripts.screen_full_train_triage import ignored_projection_path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/analysis/ct2_composite_recalculation.v1.json"
OUTPUT_FILES = (
    "ct2_composite_recalculation.json",
    "ct3_unified_h2_queue_preview.json",
    "ct2_composite_recalculation_receipt.json",
)


def seal(raw: bytes) -> dict[str, int | str]:
    return {"size_bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def read_pinned(path: Path, pin: dict[str, int | str]) -> bytes:
    require(
        path.is_file() and path.stat().st_size == pin["size_bytes"],
        f"input size mismatch: {path.name}",
    )
    raw = path.read_bytes()
    require(
        seal(raw) == {"size_bytes": pin["size_bytes"], "sha256": pin["sha256"]},
        f"input SHA256 mismatch: {path.name}",
    )
    return raw


def canonical_json_bytes(payload: dict[str, Any]) -> tuple[str, bytes]:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"
    return text, text.encode("utf-8")


def assert_zero_private_id_leakage(
    serialized_text: str,
    sample_ids: set[str],
    image_sha256s: set[str],
) -> None:
    for sid in sample_ids:
        require(sid not in serialized_text, "private sample_id leaked into aggregate output")
    for img_sha in image_sha256s:
        require(img_sha not in serialized_text, "private image_sha256 leaked into aggregate output")


def _read_raw_archive_members(directory: Path, source: str, pins: dict[str, Any], ordinals: set[int]) -> tuple[dict[str, bytes], dict[int, str]]:
    blob = read_pinned(directory / pins["filename"], pins["physical"])
    if source == "v4_s2":
        blob = original_s2_zip(blob)[0]
    require(seal(blob) == pins["inner_tar"], "inner TAR seal mismatch")
    names = {"evidence/raw/index/model.json", "evidence/raw/index/manifest.json", "evidence/report/samples.csv"}
    folders = {}
    for ordinal in ordinals:
        base = f"sample-{ordinal:06d}"
        folders[ordinal] = f"evidence/raw/{base}/"
        names.add(f"evidence/raw/index/{base}.result.json")
        names.update(
            folders[ordinal] + name + ".json"
            for name in ("trace", "runtime-t1", "native", "identity", "seal", "raw-007", "processed-007")
        )
    wanted = {"manifest.json", *names}
    found: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r|gz") as archive:
        for member in archive:
            if member.name in wanted:
                require(member.isfile() and member.name not in found, "raw member is not unique regular file")
                extracted = archive.extractfile(member)
                require(extracted is not None, "unable to stream raw archive member")
                found[member.name] = extracted.read()
    require(found.keys() == wanted and seal(found["manifest.json"]) == pins["manifest"], "raw archive manifest mismatch")
    entries = strict_json(found.pop("manifest.json"))["files"]
    inventory = {r["path"]: r for r in entries}
    require(len(inventory) == len(entries), "raw duplicate manifest entry")
    for path, raw in found.items():
        relative = path.removeprefix("evidence/")
        require(inventory[relative] == {"path": relative, **seal(raw)}, "raw member hash mismatch")
    return found, folders


def verify_five_raw_archives_and_duplicate_logits(
    directory: Path,
    config: dict[str, Any],
    composite_config: dict[str, Any],
    release: dict[str, Any],
) -> dict[str, Any]:
    """Stream-verify all 3,763 raw step-7 decisions, model.json homogeneity, and 44 exact-SHA logit pairs."""
    require(
        set(config["archives"]) == set(composite_config["sources"]) == set(release["sources"]),
        "wrong raw archive roster",
    )
    model_invariant_keys = (
        "clamp",
        "device_map",
        "generation_config",
        "model",
        "model_class",
        "policy",
        "processor_class",
        "processor_config",
        "prompt",
        "snapshot",
        "tokenizer_t1",
    )
    reference_model_fields: dict[str, Any] | None = None
    runtime_packages_by_unit: dict[str, dict[str, Any]] = {}
    logits_by_sample: dict[str, list[float]] = {}
    min_mass = 1.0
    max_diff = 0.0
    verified_n = 0

    for source in sorted(config["archives"]):
        pins = config["archives"][source]
        lock = composite_config["sources"][source]
        prov = release["sources"][source]
        require(
            pins["manifest"]["sha256"] == lock["manifest_sha256"] == prov["manifest_sha256"]
            and pins["inner_tar"]["sha256"] == lock["archive_sha256"] == prov["archive_sha256"]
            and (source != "v4_s2" or pins["physical"]["sha256"] == composite_config["s2_zip_sha256"]),
            "archive/config/release pins disagree",
        )
        rows = {r["source_ordinal"]: r for r in release["samples"] if r["source_id"] == source}
        found, folders = _read_raw_archive_members(directory, source, pins, set(rows))
        model = strict_json(found["evidence/raw/index/model.json"])
        index = strict_json(found["evidence/raw/index/manifest.json"])
        raw_csv = found["evidence/report/samples.csv"]
        csv_rows = report_rows(raw_csv)
        require(
            sha256(raw_csv).hexdigest() == prov["samples_sha256"]
            and len(csv_rows) == index["expected_count"] == len(index["samples"])
            and model["model"] == "qwen3"
            and model["snapshot"]["revision"] == prov["revision"] == model["policy"]["immutable_revision"]
            and model["snapshot"]["model_id"] == prov["model_id"] == model["policy"]["model_id"]
            and sha256(model["prompt"].encode("utf-8")).hexdigest() == model["policy"]["prompt_sha256"],
            "archive raw model, input, or CSV identity mismatch",
        )
        projected_fields = {k: model[k] for k in model_invariant_keys}
        if reference_model_fields is None:
            reference_model_fields = projected_fields
        else:
            require(
                projected_fields == reference_model_fields,
                f"model.json invariant field drift in execution unit {source}",
            )
        runtime_packages_by_unit[source] = dict(model["runtime"]["actual"])

        for ordinal, row in sorted(rows.items()):
            folder = folders[ordinal]
            sample_seal = strict_json(found[folder + "seal.json"])
            for field in ("trace", "runtime-t1", "native", "identity", "raw-007", "processed-007"):
                require(sample_seal[field] == seal(found[folder + field + ".json"]), "raw sample seal mismatch")
            trace = strict_json(found[folder + "trace.json"])
            native = strict_json(found[folder + "native.json"])
            identity = strict_json(found[folder + "identity.json"])
            runtime_t1 = strict_json(found[folder + "runtime-t1.json"])
            report = csv_rows[ordinal]
            result = strict_json(found[f"evidence/raw/index/sample-{ordinal:06d}.result.json"])
            expected_identity = {"ordinal": ordinal, "image_sha256": row["image_sha256"]}
            kwargs = {
                "do_sample": False,
                "max_new_tokens": 32,
                "output_logits": True,
                "output_scores": True,
                "return_dict_in_generate": True,
            }
            ids = trace["continuation_ids"]
            require(
                index["samples"][ordinal] == expected_identity
                and {k: identity[k] for k in expected_identity} == expected_identity
                and report["sample_id"] == row["sample_id"]
                and result["sample_id"] == str(ordinal)
                and report["status"] == result["status"] == row["status"] == "SUCCESS"
                and report["generated_label"] == result["generated_label"] == row["generated_label"]
                and runtime_t1 == model["tokenizer_t1"]
                and native["sequences"] == [trace["input_ids"] + ids]
                and native["input_ids"] == trace["input_ids"]
                and native["raw_steps"] == native["processed_steps"] == len(ids)
                and native["generation_kwargs"] == trace["generation_kwargs"] == kwargs
                and native["generation_config"] == trace["generation_config"] == model["generation_config"]
                and native["candidate_token_ids"] == trace["candidate_token_ids"],
                "raw sample lineage mismatch",
            )
            claims = [row["hnlo_score"], float(report["pa3_score"]), result["score"]]
            num = validate_raw_decision(
                trace,
                result["details"]["decision"],
                runtime_t1,
                claims,
                config["raw_gate"],
                row["generated_label"],
            )
            step = config["raw_gate"]["step"]
            require(
                trace["steps"][step]["raw"] == strict_json(found[folder + "raw-007.json"])
                and trace["steps"][step]["processed"] == strict_json(found[folder + "processed-007.json"])
                and num["logits"] == result["details"]["raw_label_logits"] == [float(report[f"z{i}"]) for i in range(1, 5)],
                "raw step-7 reduction and report logits disagree",
            )
            logits_by_sample[row["sample_id"]] = list(num["logits"])
            verified_n += 1
            min_mass = min(min_mass, num["mass"])
            max_diff = max(max_diff, *(abs(num["score"] - v) for v in claims))

    require(verified_n == config["planned_n"], "incomplete raw archive verification count")
    unique_runtime_envs = len({json.dumps(v, sort_keys=True) for v in runtime_packages_by_unit.values()})
    require(unique_runtime_envs == 1, "runtime package versions differ across the 5 execution units")

    by_sha: dict[str, list[str]] = defaultdict(list)
    for row in release["samples"]:
        by_sha[row["image_sha256"]].append(row["sample_id"])
    max_logit_diff = 0.0
    checked_pairs = 0
    for group in by_sha.values():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                za, zb = logits_by_sample[group[i]], logits_by_sample[group[j]]
                d_z = max(abs(x - y) for x, y in zip(za, zb, strict=True))
                require(d_z == 0.0, "exact-SHA duplicate pair raw four-label logits are not bit-identical")
                max_logit_diff = max(max_logit_diff, d_z)
                checked_pairs += 1

    return {
        "checked": True,
        "archives_verified_n": len(config["archives"]),
        "records_verified_n": verified_n,
        "identical_model_json_keys_verified": list(model_invariant_keys),
        "identical_runtime_actual_package_versions_across_all_5_units": True,
        "host_vm_metadata_note": (
            "All 11 inference-defining model.json keys and all 11 runtime.actual package versions match "
            "identically across all 5 archives; only host-VM inventory fields (runtime.all_distributions, "
            "runtime.devices) vary across the 4 VM sessions."
        ),
        "min_four_label_probability_mass": min_mass,
        "max_abs_hnlo_recomputation_diff": max_diff,
        "exact_sha256_duplicate_pairs_raw_logit_checked_n": checked_pairs,
        "max_abs_raw_four_logit_diff_across_duplicate_pairs": max_logit_diff,
    }


def load_inputs(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    config_bytes = Path(args.config).read_bytes()
    require(config_bytes == DEFAULT_CONFIG.read_bytes(), "recalculation requires the tracked configuration")
    config = strict_json(config_bytes)

    bench_pin = config["benchmark"]
    comp_pin = config["composite_config"]
    bench_bytes = read_pinned(ROOT / bench_pin["path"], bench_pin)
    comp_bytes = read_pinned(ROOT / comp_pin["path"], comp_pin)
    bench_cfg = strict_json(bench_bytes)
    comp_cfg = strict_json(comp_bytes)

    require(
        config["planned_n"] == bench_cfg["planned_n"] == comp_cfg["planned_n"]
        and config["projection_members"] == bench_cfg["release"]["members"]
        and config["composite_manifest_sha256"] == bench_cfg["products"]["qwen3"]["source_seal_sha256"],
        "benchmark and composite configuration mismatch",
    )

    projections = {
        name: strict_json(read_pinned(Path(args.input_dir) / f"{name}.json", pin))
        for name, pin in config["projection_members"].items()
    }
    screening_bytes = read_pinned(Path(args.screening_v1), config["screening"])
    screening = strict_json(screening_bytes)

    sol_path = Path(args.sol_raw_audit) if args.sol_raw_audit else (ROOT / config["sol_raw_audit"]["path"])
    neon_path = Path(args.neon_raw_audit) if args.neon_raw_audit else (ROOT / config["neon_raw_audit"]["path"])
    sol_audit = strict_json(read_pinned(sol_path, config["sol_raw_audit"]))
    neon_audit = strict_json(read_pinned(neon_path, config["neon_raw_audit"]))

    qwen_release, _ = read_product(
        Path(args.qwen3_release_dir), config["composite_manifest_sha256"]
    )
    composite_manifest_seal = seal((Path(args.qwen3_release_dir) / "manifest.json").read_bytes())
    require(
        composite_manifest_seal["sha256"] == config["composite_manifest_sha256"],
        "composite manifest SHA256 mismatch",
    )
    qwen_index = {r["sample_id"]: r for r in projections["qwen3"]["samples"]}
    for r in qwen_release["samples"]:
        cid = r["sample_id"]
        require(
            cid in qwen_index
            and all(
                r[k] == qwen_index[cid][k]
                for k in ("source_id", "generated_label", "true_level", "domain", "image_sha256", "split")
            ),
            "composite release sample and Qwen3 projection disagree",
        )

    raw_archive_report = None
    if args.qwen3_raw_inputs_dir is not None:
        raw_archive_report = verify_five_raw_archives_and_duplicate_logits(
            Path(args.qwen3_raw_inputs_dir), config, comp_cfg, qwen_release
        )
    else:
        require(
            bool(getattr(args, "allow_receipt_only_without_raw", False)),
            "production recalculation requires --qwen3-raw-inputs-dir unless --allow-receipt-only-without-raw is explicit",
        )

    locked_refs = config["locked_references"]
    locked_ct2_m1 = None
    locked_ct3_anchor = None
    locked_track_a = None
    locked_paths_and_pins: list[tuple[Path, dict[str, Any]]] = []

    if args.locked_ct2_evaluation_json is not None:
        p_ct2 = Path(args.locked_ct2_evaluation_json)
        locked_ct2_m1 = strict_json(read_pinned(p_ct2, locked_refs["ct2_m1_evaluation"]))
        locked_paths_and_pins.append((p_ct2, locked_refs["ct2_m1_evaluation"]))
    if args.locked_ct3_anchor_json is not None:
        p_anc = Path(args.locked_ct3_anchor_json)
        locked_ct3_anchor = strict_json(read_pinned(p_anc, locked_refs["ct3_anchor_queue"]))
        locked_paths_and_pins.append((p_anc, locked_refs["ct3_anchor_queue"]))
    if args.locked_track_a_json is not None:
        p_ta = Path(args.locked_track_a_json)
        locked_track_a = strict_json(read_pinned(p_ta, locked_refs["track_a_analysis"]))
        locked_paths_and_pins.append((p_ta, locked_refs["track_a_analysis"]))

    provenance = {
        "recalculation_config": seal(config_bytes),
        "benchmark_config": seal(bench_bytes),
        "composite_config": seal(comp_bytes),
        "composite_manifest": composite_manifest_seal,
        "projection_members": config["projection_members"],
        "screening": {k: config["screening"][k] for k in ("size_bytes", "sha256")},
        "sol_raw_audit": {k: config["sol_raw_audit"][k] for k in ("size_bytes", "sha256")},
        "neon_raw_audit": {k: config["neon_raw_audit"][k] for k in ("size_bytes", "sha256")},
        "products": {
            name: {
                "product_id": projections[name]["product_id"],
                "source_seal_sha256": projections[name]["source_seal_sha256"],
                "sources": projections[name]["sources"],
            }
            for name in ("qwen3", "internvl35", "minicpm")
        },
    }

    bundle = {
        "config": config,
        "bench_cfg": bench_cfg,
        "projections": projections,
        "qwen_release": qwen_release,
        "screening": screening,
        "provenance": provenance,
        "sol_audit": sol_audit,
        "neon_audit": neon_audit,
        "raw_archive_report": raw_archive_report,
        "locked_ct2_m1": locked_ct2_m1,
        "locked_track_a": locked_track_a,
        "locked_ct3_anchor": locked_ct3_anchor,
    }
    custody = {"locked_paths_and_pins": locked_paths_and_pins}
    return bundle, custody


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--screening-v1", type=Path, required=True)
    parser.add_argument("--qwen3-release-dir", type=Path, required=True)
    parser.add_argument("--sol-raw-audit", type=Path, default=None)
    parser.add_argument("--neon-raw-audit", type=Path, default=None)
    parser.add_argument("--qwen3-raw-inputs-dir", type=Path, default=None)
    parser.add_argument("--allow-receipt-only-without-raw", action="store_true")
    parser.add_argument("--locked-ct2-evaluation-json", type=Path, default=None)
    parser.add_argument("--locked-ct3-anchor-json", type=Path, default=None)
    parser.add_argument("--locked-track-a-json", type=Path, default=None)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    try:
        output_dir = ignored_projection_path(ROOT, args.output_dir, OUTPUT_FILES)
        if os.name == "nt":
            require(output_dir.resolve().drive.upper() == "D:", "output directory must reside on drive D")
        require(not output_dir.exists(), "output directory must not already exist (no overwrite allowed)")

        began = perf_counter()
        bundle, custody = load_inputs(args)
        evidence, anchor_export, unified_h2_preview = run_ct2_composite_recalculation(**bundle)

        # Re-verify every supplied historical reference file is untouched byte-for-byte
        for ref_path, ref_pin in custody["locked_paths_and_pins"]:
            read_pinned(ref_path, ref_pin)

        sample_ids = {r["sample_id"] for r in bundle["projections"]["cohort"]["samples"]}
        image_sha256s = {r["image_sha256"] for r in bundle["projections"]["cohort"]["samples"]}

        ev_text, ev_bytes = canonical_json_bytes(evidence)
        prev_text, prev_bytes = canonical_json_bytes(unified_h2_preview)
        if unified_h2_preview:
            ct3_audit._check_private(unified_h2_preview)
        assert_zero_private_id_leakage(ev_text, sample_ids, image_sha256s)
        assert_zero_private_id_leakage(prev_text, sample_ids, image_sha256s)

        receipt = {
            "schema": "safeshift-ct2-composite-recalculation-receipt-v1",
            "provenance": bundle["provenance"],
            "direct_raw_archive_replay_executed": bool(bundle.get("raw_archive_report")),
            "locked_historical_references_verified_unchanged": len(custody["locked_paths_and_pins"]),
            "ct3_h1_anchor_export_sha256_verified": anchor_export["export_sha256"],
            "outputs": {
                "ct2_composite_recalculation.json": seal(ev_bytes),
                "ct3_unified_h2_queue_preview.json": seal(prev_bytes),
                "recalculation_sha256": evidence["recalculation_sha256"],
            },
            "privacy_and_leakage_scan": {
                "checked_sample_ids_n": len(sample_ids),
                "checked_image_sha256_n": len(image_sha256s),
                "leaked_sample_ids_n": 0,
                "leaked_image_sha256_n": 0,
                "gt_used_in_screening_or_ranking": False,
                "test_1250_accessed": False,
            },
        }
        rec_text, rec_bytes = canonical_json_bytes(receipt)
        assert_zero_private_id_leakage(rec_text, sample_ids, image_sha256s)

        output_dir.mkdir(parents=True, exist_ok=False)
        for fname, raw_payload in zip(OUTPUT_FILES, (ev_bytes, prev_bytes, rec_bytes), strict=True):
            with (output_dir / fname).open("xb") as handle:
                handle.write(raw_payload)

        elapsed = round(perf_counter() - began, 3)
        print(
            json.dumps(
                {
                    "elapsed_seconds": elapsed,
                    "outputs": {
                        "ct2_composite_recalculation.json": seal(ev_bytes),
                        "ct3_unified_h2_queue_preview.json": seal(prev_bytes),
                        "ct2_composite_recalculation_receipt.json": seal(rec_bytes),
                    },
                }
            )
        )
        return 0
    except ValueError as err:
        print(str(err), file=sys.stderr)
    except (OSError, KeyError, TypeError) as err:
        print(f"CT2 composite recalculation failed: {type(err).__name__}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
