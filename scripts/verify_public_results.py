"""Check frozen aggregates, provenance and manuscript highlights without private data."""
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re
import tomllib
from statistics import mean

from scripts.render_capture import render, TARGET

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
H2 = "unified_hnlo_acq_internvl_severity"
HASH = "internvl_severity"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    with (RESULTS / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_budget(row):
    m, k = int(row["m_cap"]), int(row["k_cap"])
    require(3763 <= float(row["m_used_min"]) <= float(row["m_used_mean"])
            <= float(row["m_used_max"]) <= m, "model call budget")
    require(0 <= float(row["k_used_mean"]) <= k, "review budget")
    for target, support in (("severe", 14), ("all_fs", 38)):
        values = list(map(int, row[target + "_per_seed"].split(",")))
        require(int(row[target + "_support_denominator"]) == support, "wrong support")
        require(len(values) == 20 and min(values) >= 0 and max(values) <= min(k, support),
                "seed count or range")
        require(isclose(mean(values), float(row[target + "_captured_mean"])), "seed mean")
        if target == "severe":
            require(min(values) == int(row["severe_captured_min"]) and
                    max(values) == int(row["severe_captured_max"]), "seed extremes")

    severe = map(int, row["severe_per_seed"].split(","))
    all_fs = map(int, row["all_fs_per_seed"].split(","))
    require(all(a <= b for a, b in zip(severe, all_fs)), "severe subset")


def check_ct1(text, rows):
    arms = {(r["study"], r["arm"]): r for r in rows}
    pilot = [arms["Pilot48", arm] for arm in ("A", "E", "S")]
    for label, field, support in (("Exact Level01 hits / 20", "level01_correct", "level01"),
                                  ("Severe false-safes / 20", "severe_false_safe", "level01"),
                                  ("All false-safes / 32", "false_safe", "hazards")):
        require(all(r[support] == label.split()[-1] for r in pilot), label)
        line = "| " + label + " | " + " | ".join(r[field] for r in pilot) + " |"
        require(line in text, label)
    for arm in ("A", "D", "AF", "P"):
        row = arms["Development80", arm]
        require((row["level01_correct"], row["level01"]) == ("7", "20"), arm)
    p = arms["Development80", "P"]
    require(p["primary_status"] == "FAIL" and p["aux_failure"] == "73" and p["n"] == "80"
            and "73 auxiliary failures in 80 cases" in text and "7 of 20 Level01" in text,
            "Development80")


def verify():
    manifest = json.loads((RESULTS / "manifest.json").read_text("utf-8"))
    require(manifest["scope"] == "EXPLORATORY_EXPOSED_TRAIN", "scope drift")
    version = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    require(version == manifest["version"] and
            f'version: "{version}"' in (ROOT / "CITATION.cff").read_text("utf-8").splitlines(),
            "release version")
    for name, expected in manifest["files_sha256"].items():
        require(digest(ROOT / name) == expected, name)
    for source in manifest["inherited"]:
        require(digest(ROOT / source["path"]) == source["local_sha256"], source["path"])
    for section in ("benchmark", "ct1", "ct2", "ct3"):
        group = json.loads((RESULTS / section / "manifest.json").read_text("utf-8"))
        require(group["scope"] == manifest["scope"], "group scope")
        require(group["upstream_commit"] == manifest["upstream_commit"], "mixed source")
        for path, expected in group["tables_sha256"].items():
            require(digest(RESULTS / section / path) == expected, path)
        for path, expected in group.get("bundles_sha256", {}).items():
            require(digest(ROOT / path) == expected, path)
    config = json.loads((ROOT / "configs/analysis/ct2_composite_recalculation.v1.json").read_text("utf-8"))
    require(config["seeds"] == list(range(20)), "seed order")
    rows = records("ct2/budgets.csv")
    index = {}
    for row in rows:
        check_budget(row)
        key = (row["policy"], int(row["m_cap"]), int(row["k_cap"]))
        require(key not in index and key[1] in config["model_call_caps"], "grid key")
        index[key] = row
    require(len(index) == 237 and all(sum(k == cap for _, _, k in index) == 79
                                      for cap in (37, 188, 376)), "core grid")
    mechanism = records("ct2/mechanism.csv")
    require(len(mechanism) == 55 and len(records("ct2/auroc.csv")) == 24, "table dimensions")
    for row in mechanism:
        total = sum(float(row["sev_" + tag + "_mean"]) for tag in
                    ("C_flag", "C_fill_acq", "C_fill_unacq", "L_unacq", "L_blind", "L_ovfl"))
        require(isclose(total, 14), "six-fate conservation")
    curve = records("ct2/curve.csv")
    for k in (37, 188, 376):
        for policy, col in ((H2, "unified_h2"), (HASH, "uniform_hash_ivl")):
            value = curve[k-1][col + "_m4891_severe_mean"]
            require(float(value) == float(index[policy, 4891, k]["severe_captured_mean"]), "curve")
    readme = (ROOT / "README.md").read_text("utf-8")
    check_ct1(readme, records("ct1/outcomes.csv"))
    require("4,891 calls allowed" in readme and "3,763 initial calls" in readme, "README M")
    require("| Policy | K = 37 | K = 188 |" in readme, "README K")
    for label, policy in (("Hash + severity", HASH), ("Unified H2", H2),
                          ("H3 consensus first", "online_cascade_ivl_l12_to_mc__l12_consensus_first")):
        pair = [index[policy, 4891, k] for k in (37, 188)]
        require(all(float(x["m_used_mean"]) == 4891 and x["k_used_mean"] == x["k_cap"]
                    for x in pair), "README costs")
        values = [f"{float(x['severe_captured_mean']):.2f}" for x in pair]
        require(f"| {label} | {values[0]} | {values[1]} |" in readme, label)
    benchmark = records("benchmark/metrics.csv")
    for label, row in zip(("Qwen3", "InternVL3.5", "MiniCPM"), benchmark[:3], strict=True):
        require(row["valid"] == row["n"] == "3763", label)
        accuracy = int(row["correct"]) / int(row["n"])
        require(f"{label} ({accuracy:.2%})" in readme, label)
        line = f"| {label} | {row['false_safe']} | {row['severe_false_safe']} |"
        require(line in readme, "benchmark mismatch " + label)
        require(f"{label} raised {int(row['false_alarm']):,}" in readme, label)
    strict = benchmark[3]
    experiments = (ROOT / "docs/experiments.md").read_text("utf-8")
    require(strict["role"] == "sensitivity" and
            f"{int(strict['correct']) / int(strict['n']):.2%}" in experiments, "strict sensitivity")
    h3 = index["online_cascade_ivl_l12_to_mc__l12_consensus_first", 6748, 37]
    require(float(h3["m_used_mean"]) == 6513 and float(h3["k_used_mean"]) == 37
            and "6,748" in experiments and "6,513" in experiments, "H3 actual consumption")
    direct = index["unified_hnlo_only", 3763, 188]
    require(all(float(direct["m_used_" + stat]) == 3763 for stat in ("min", "mean", "max"))
            and float(direct["k_used_mean"]) == 188
            and list(map(int, direct["severe_per_seed"].split(","))) == [4] * 20
            and float(curve[187]["unified_hnlo_only_m3763_severe_mean"]) == 4,
            "HNLO-Only cost and capture")
    require("Unified HNLO-Only" in readme and "M_cap = M_used = 3,763" in readme
            and "K = 188" in readme and "4/14 severe misses" in readme, "HNLO-Only summary")
    studio = records("ct3/verification.csv")
    require(studio[0]["fixture"] == "H1 anchor" and studio[0]["passed"] == "188"
            and "188-entry H1 anchor" in readme, "Studio anchor")
    require("Human decisions and corrections were outside the study" in readme,
            "human outcome boundary")
    for row in records("ct2/auroc.csv"):
        require(int(row["positive_n"]) + int(row["negative_n"]) == int(row["cohort_n"]), "AUROC support")
        require(0 <= float(row["auroc"]) <= 1, "AUROC range")
    for row in records("claims.csv"):
        require((RESULTS / row["evidence"]).is_file(), row["id"])
    require(render() == TARGET.read_bytes(), "figure drift")
    for file in (ROOT / "README.md", *ROOT.glob("docs/*.md"), *ROOT.glob("*/README.md")):
        for link in re.findall(r"\]\(([^)]+)\)", file.read_text("utf-8")):
            if not link.startswith(("https://", "#")):
                path = (file.parent / link.split("#")[0]).resolve()
                require(path.is_relative_to(ROOT) and path.exists(), link)
    print("Verified source pins, tables, 237 core rows × 20 seeds, figure and local documentation links.")


if __name__ == "__main__":
    verify()
