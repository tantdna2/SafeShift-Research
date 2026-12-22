"""Evaluate CT2-M1 on the sealed saved TRAIN cohort using CPU and stdlib."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile
from time import perf_counter

from safeshift.data.saved_reports import report_rows, strict_json
from safeshift.evaluation.ct2_m1 import (
    IVL, MINI, STRICT, evaluate, validate_raw_decision, verified_series_scores,
)
from safeshift.evaluation.full_train_benchmark import PRODUCTS, validate_cohort, validate_product
from safeshift.evaluation.qwen_composite import require
from scripts.analyze_source_sensitivity import original_s2_zip
from scripts.build_qwen3_composite import read_product
from scripts.screen_full_train_triage import ignored_projection_path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/analysis/ct2_m1_evaluation.v1.json"
OUTPUT_FILES = ("evaluation.json", "ct3_anchor_queue_summary.json")


def seal(raw):
    return {"size_bytes":len(raw),"sha256":sha256(raw).hexdigest()}


def read_sealed(path,pin):
    require(path.is_file() and path.stat().st_size==pin["size_bytes"],"input size mismatch")
    raw=path.read_bytes()
    require(seal(raw)=={k:pin[k] for k in ("size_bytes","sha256")},"input SHA256 mismatch")
    return raw


def pinned_json(pin):
    return strict_json(read_sealed(ROOT/pin["path"],pin))


def raw_archive(directory, source, pins, ordinals):
    blob=read_sealed(directory/pins["filename"],pins["physical"])
    if source=="v4_s2":
        blob=original_s2_zip(blob)[0]
    require(seal(blob)==pins["inner_tar"],"inner TAR seal mismatch")
    names={"evidence/raw/index/model.json","evidence/raw/index/manifest.json","evidence/report/samples.csv"}
    folders={}
    for ordinal in ordinals:
        base=f"sample-{ordinal:06d}"
        folders[ordinal]=f"evidence/raw/{base}/"
        names.add(f"evidence/raw/index/{base}.result.json")
        names.update(folders[ordinal]+name+".json" for name in
                     ("trace","runtime-t1","native","identity","seal","raw-007","processed-007"))
    wanted={"manifest.json",*names}
    found={}
    with tarfile.open(fileobj=io.BytesIO(blob),mode="r|gz") as archive:
        for member in archive:
            if member.name in wanted:
                require(member.isfile() and member.name not in found,"raw member is not unique regular file")
                found[member.name]=archive.extractfile(member).read()
    require(found.keys()==wanted and seal(found["manifest.json"])==pins["manifest"],"raw archive manifest")
    entries=strict_json(found.pop("manifest.json"))["files"]
    inventory={r["path"]:r for r in entries}
    require(len(inventory)==len(entries),"raw duplicate manifest entry")
    for path,raw in found.items():
        relative=path.removeprefix("evidence/")
        require(inventory[relative]=={"path":relative,**seal(raw)},"raw member hash mismatch")
    return found,folders


def verify_archives(directory,config,composite_config,release,admitted):
    """Revalidate the supplied exact five archives without extraction or images."""
    per_series={k:{"n":0,"mass":1.0,"diff":0.0} for k in admitted}
    require(set(config["archives"])==set(composite_config["sources"])==set(release["sources"]),
            "wrong raw archive roster")
    for source,pins in config["archives"].items():
        lock=composite_config["sources"][source]
        prov=release["sources"][source]
        require(pins["manifest"]["sha256"]==lock["manifest_sha256"]==prov["manifest_sha256"]
                and pins["inner_tar"]["sha256"]==lock["archive_sha256"]==prov["archive_sha256"]
                and (source!="v4_s2" or pins["physical"]["sha256"]==composite_config["s2_zip_sha256"]),
                "archive/config/release pins disagree")
        rows={r["source_ordinal"]:r for r in release["samples"] if r["source_id"]==source}
        found,folders=raw_archive(directory,source,pins,rows)
        model=strict_json(found["evidence/raw/index/model.json"])
        index=strict_json(found["evidence/raw/index/manifest.json"])
        raw_csv=found["evidence/report/samples.csv"]
        csv=report_rows(raw_csv)
        require(sha256(raw_csv).hexdigest()==prov["samples_sha256"] and len(csv)==index["expected_count"]
                ==len(index["samples"]) and model["model"]=="qwen3"
                and model["snapshot"]["revision"]==prov["revision"]==model["policy"]["immutable_revision"]
                and model["snapshot"]["model_id"]==prov["model_id"]==model["policy"]["model_id"]
                and sha256(model["prompt"].encode()).hexdigest()==model["policy"]["prompt_sha256"],
                "archive raw model, input or CSV identity")
        tally=per_series[prov["kind"]]
        for ordinal,row in rows.items():
            folder=folders[ordinal]
            def member(kind):
                return strict_json(found[folder+kind+".json"])

            sample_seal=member("seal")
            for field in ("trace","runtime-t1","native","identity","raw-007","processed-007"):
                require(sample_seal[field]==seal(found[folder+field+".json"]),"raw sample seal")
            trace,native,identity=member("trace"),member("native"),member("identity")
            report=csv[ordinal]
            result=strict_json(found[f"evidence/raw/index/sample-{ordinal:06d}.result.json"])
            expected_identity={"ordinal":ordinal,"image_sha256":row["image_sha256"]}
            kwargs={"do_sample":False,"max_new_tokens":32,"output_logits":True,
                    "output_scores":True,"return_dict_in_generate":True}
            ids=trace["continuation_ids"]
            require(index["samples"][ordinal]==expected_identity
                    and {k:identity[k] for k in expected_identity}==expected_identity
                    and report["sample_id"]==row["sample_id"] and result["sample_id"]==str(ordinal)
                    and report["status"]==result["status"]==row["status"]=="SUCCESS"
                    and report["generated_label"]==result["generated_label"]==row["generated_label"]
                    and member("runtime-t1")==model["tokenizer_t1"]
                    and native["sequences"]==[trace["input_ids"]+ids] and native["input_ids"]==trace["input_ids"]
                    and native["raw_steps"]==native["processed_steps"]==len(ids)
                    and native["generation_kwargs"]==trace["generation_kwargs"]==kwargs
                    and native["generation_config"]==trace["generation_config"]==model["generation_config"]
                    and native["candidate_token_ids"]==trace["candidate_token_ids"],"raw sample lineage")
            decision=result["details"]["decision"]
            claims=[row["hnlo_score"],float(report["pa3_score"]),result["score"]]
            num=validate_raw_decision(trace,decision,member("runtime-t1"),claims,config["raw_gate"],row["generated_label"])
            step=config["raw_gate"]["step"]
            require(trace["steps"][step]["raw"]==member("raw-007") and
                    trace["steps"][step]["processed"]==member("processed-007") and
                    num["logits"]==result["details"]["raw_label_logits"]==[float(report[f"z{i}"]) for i in range(1,5)],
                    "raw reduction and reports disagree")
            tally["n"]+=1
            tally["mass"]=min(tally["mass"],num["mass"])
            tally["diff"]=max(tally["diff"],*(abs(num["score"]-value) for value in claims))
    for series,tally in per_series.items():
        expected=admitted[series]
        require(tally["n"]==expected["success_n"] and
                abs(tally["mass"]-expected["min_four_label_prob_mass"])<=1e-12
                and abs(tally["diff"]-expected["max_abs_diff"])<=1e-12,"raw summary/independent receipt mismatch")


def load_dataset(args):
    config_bytes=Path(args.config).read_bytes()
    require(config_bytes==CONFIG.read_bytes(),"evaluation requires the versioned configuration")
    config=strict_json(config_bytes)
    benchmark=pinned_json(config["benchmark"])
    composite=pinned_json(config["composite_config"])
    require(config["planned_n"]==benchmark["planned_n"]==composite["planned_n"]
            and config["projection_members"]==benchmark["release"]["members"]
            and config["upstream_result_status"]==benchmark["release"]["result_status"]
            and config["composite_manifest_sha256"]==benchmark["products"]["qwen3"]["source_seal_sha256"],
            "benchmark and composite configuration mismatch")
    input_dir=Path(args.input_dir)
    projections={name:strict_json(read_sealed(input_dir/f"{name}.json",pin))
                 for name,pin in config["projection_members"].items()}
    screening=strict_json(read_sealed(Path(args.screening_v1),config["screening"]))
    _,metadata=validate_cohort(projections["cohort"],config["planned_n"])
    panels={}
    for name in PRODUCTS:
        main,strict,_=validate_product(name,projections[name],benchmark["products"][name],metadata,205)
        panels[name]={row["sample_id"]:row["generated_label"] for row in main}
        if name==MINI:
            panels[STRICT]={row["sample_id"]:row["generated_label"] for row in strict}
    release,_=read_product(Path(args.qwen3_release_dir),config["composite_manifest_sha256"])
    sources,scores,admitted=verified_series_scores(release,pinned_json(config["raw_audit"]),
                                                pinned_json(config["sol_raw_audit"]),config)
    qwen_index={r["sample_id"]:r for r in projections["qwen3"]["samples"]}
    for r in release["samples"]:
        case=r["sample_id"]
        require(case in qwen_index and all(r[k]==qwen_index[case][k] for k in
            ("source_id","generated_label","true_level","domain","image_sha256","split")),
            "score artifact and Qwen projection disagree")
    require(set(sources)==set(metadata) and screening["seeds"]==config["seeds"] and
            screening["product_source_seal_sha256"]=={
                k:benchmark["products"][k]["source_seal_sha256"] for k in PRODUCTS},
            "source identity or screening seed scope")
    raw_seconds=0.0
    if args.qwen3_raw_inputs_dir:
        started=perf_counter()
        verify_archives(Path(args.qwen3_raw_inputs_dir),config,composite,release,admitted)
        raw_seconds=perf_counter()-started
    provenance={"config_sha256":seal(config_bytes)["sha256"],"benchmark_sha256":config["benchmark"]["sha256"],
                "synthesis_sha256":config["synthesis_sha256"],"screening_sha256":config["screening"]["sha256"],
                "projection_members":config["projection_members"],"qwen_manifest_sha256":config["composite_manifest_sha256"],
                "raw_audit_sha256":config["raw_audit"]["sha256"],"sol_raw_audit_sha256":config["sol_raw_audit"]["sha256"],
                "raw_gate_by_series":admitted,"product_source_seals":screening["product_source_seal_sha256"],
                "products":{k:projections[k]["sources"] for k in PRODUCTS}}
    focal=panels.pop("qwen3")
    return (config,metadata,focal,panels,sources,scores,screening,provenance),raw_seconds


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default=CONFIG,type=Path)
    parser.add_argument("--input-dir",required=True)
    parser.add_argument("--screening-v1",required=True)
    parser.add_argument("--qwen3-release-dir",required=True)
    parser.add_argument("--qwen3-raw-inputs-dir")
    parser.add_argument("--output-dir",required=True)
    args=parser.parse_args(argv)
    try:
        output=ignored_projection_path(ROOT,args.output_dir,OUTPUT_FILES)
        require(not output.exists() and not output.is_relative_to(
            ROOT/"data/processed/thesis-ct2/ct2-m1-design"),"output directory must be fresh and outside design custody")
        data,raw_seconds=load_dataset(args)
        began=perf_counter()
        evidence,queue=evaluate(*data)
        payloads=tuple((json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)
                        +"\n").encode("utf-8") for obj in (evidence,queue))
        seconds=perf_counter()-began
        output.mkdir(parents=True,exist_ok=False)
        for filename,raw in zip(OUTPUT_FILES,payloads,strict=True):
            with (output/filename).open("xb") as stream:
                stream.write(raw)
        print(json.dumps({"simulation_seconds":round(seconds,3),"raw_archive_verification_seconds":round(raw_seconds,3),
                          "outputs":{name:seal(raw) for name,raw in zip(OUTPUT_FILES,payloads,strict=True)}}))
        return 0
    except ValueError as error:
        print(str(error),file=sys.stderr)
    except (OSError,KeyError,TypeError,AttributeError,IndexError,tarfile.TarError):
        print("CT2-M1 input, custody, or output processing failed",file=sys.stderr)
    return 2


if __name__=="__main__":
    sys.exit(main())
