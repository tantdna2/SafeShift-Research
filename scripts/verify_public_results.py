"""Check frozen aggregates, provenance and manuscript highlights without private data."""
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re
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


def verify():
    manifest = json.loads((RESULTS / "manifest.json").read_text("utf-8"))
    require(manifest["scope"] == "EXPLORATORY_EXPOSED_TRAIN", "scope drift")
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
    for row in records("ct2/mechanism.csv"):
        total = sum(float(row["sev_" + tag + "_mean"]) for tag in
                    ("C_flag", "C_fill_acq", "C_fill_unacq", "L_unacq", "L_blind", "L_ovfl"))
        require(isclose(total, 14), "six-fate conservation")
    curve = records("ct2/curve.csv")
    for k in (37, 188, 376):
        for policy, col in ((H2, "unified_h2"), (HASH, "uniform_hash_ivl")):
            value = curve[k-1][col + "_m4891_severe_mean"]
            require(float(value) == float(index[policy, 4891, k]["severe_captured_mean"]), "curve")
    readme = (ROOT / "README.md").read_text("utf-8")
    for label, policy in (("Hash + severity", HASH), ("Unified H2", H2),
                          ("H3 consensus first", "online_cascade_ivl_l12_to_mc__l12_consensus_first")):
        pair = [index[policy, 4891, k] for k in (37, 188)]
        require(all(float(x["m_used_mean"]) == 4891 and x["k_used_mean"] == x["k_cap"]
                    for x in pair), "README costs")
        values = [f"{float(x['severe_captured_mean']):.2f}" for x in pair]
        require(f"| {label} | 4,891 | {values[0]} | {values[1]} |" in readme, label)
    for row in records("benchmark/metrics.csv"):
        accuracy = int(row["correct"]) / int(row["n"])
        line = f"| {row['product']} | {int(row['valid']):,} | {accuracy:.2%} | {row['false_safe']} | {row['severe_false_safe']} | {int(row['false_alarm']):,} |"
        require(line in readme, "benchmark mismatch " + row["product"])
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
